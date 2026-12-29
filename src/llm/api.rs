use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(crate) use crate::core::{
    CacheControl, ErrorKind, ModelError, ModelUrl, Provider, ThinkingLevel, TokenUsage,
};

pub use super::tool::ToolDefinition;

pub use super::message::{Attachment, Message, MessagePart, Role};

/// Tool call requested by the model.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCall {
    /// Opaque correlation ID that must be echoed back in [`Role::Tool`].
    pub id: String,
    /// Name of the tool to invoke.
    pub name: String,
    /// JSON arguments for the tool call.
    pub args: Value,
    /// Provider-specific continuation data from Gemini thinking models.
    /// Echo this back unchanged on the next turn when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signatures: Option<Vec<String>>,
}

/// Output from a single model call.
pub enum LlmOutput {
    /// An ordinary text answer.
    Text(String),
    /// An answer decoded in a configured JSON output mode.
    Json(Value),
    /// Tool calls requested by the model.
    ToolCalls {
        /// Accompanying text emitted with the tool calls.
        text: Option<String>,
        /// Calls to dispatch, subject to the application tool policy.
        calls: Vec<ToolCall>,
    },
}

/// Provider-normalized result from one model call.
#[non_exhaustive]
pub struct LlmResponse {
    /// Parsed model output.
    pub output: LlmOutput,
    /// Token counts for this call, if reported.
    pub usage: Option<TokenUsage>,
    /// Provider that produced this response.
    pub provider: Provider,
    /// Model identifier echoed by the provider, if available.
    pub provider_model: Option<String>,
    /// Raw provider-specific metadata (e.g. finish reason, safety ratings).
    pub raw_metadata: Option<Value>,
    pub(crate) provider_request_id: Option<String>,
    pub(crate) provider_cost: Option<crate::ProviderCost>,
}

impl LlmResponse {
    /// Borrows the answer if this call returned text. JSON and tool calls return an error.
    pub fn text(&self) -> Result<&str, ModelError> {
        match &self.output {
            LlmOutput::Text(text) => Ok(text),
            _ => Err(ModelError::new(
                ErrorKind::InvalidResponse,
                "expected a text answer",
            )),
        }
    }

    /// Constructs a minimal response with no usage or metadata.
    pub fn new(provider: Provider, output: LlmOutput) -> Self {
        Self {
            output,
            usage: None,
            provider,
            provider_model: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }

    /// Attaches token usage to the response.
    pub fn with_usage(mut self, usage: Option<TokenUsage>) -> Self {
        self.usage = usage;
        self
    }

    /// Sets the provider-echoed model identifier.
    pub fn with_provider_model(mut self, provider_model: Option<String>) -> Self {
        self.provider_model = provider_model;
        self
    }

    /// Attaches raw provider metadata.
    pub fn with_raw_metadata(mut self, raw_metadata: Option<Value>) -> Self {
        self.raw_metadata = raw_metadata;
        self
    }
}

pub(crate) fn required_api_key(url: &ModelUrl, default_env: &str) -> Result<String, ModelError> {
    if let Some(key) = &url.api_key {
        return Ok(key.clone());
    }
    std::env::var(default_env).map_err(|error| {
        ModelError::new(
            ErrorKind::Validation,
            format!("cannot read credential environment variable {default_env}"),
        )
        .with_source(crate::core::error::credential_cause(&error))
    })
}

pub(crate) fn optional_api_key(url: &ModelUrl, default_env: &str) -> Option<String> {
    url.api_key
        .clone()
        .or_else(|| std::env::var(default_env).ok())
}

pub(crate) fn configured_base_url(url: &ModelUrl, default_base_url: &str) -> String {
    url.base_url
        .clone()
        .unwrap_or_else(|| default_base_url.to_string())
}

/// Controls whether the model may call tools.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    /// Let the provider decide.
    #[default]
    Auto,
    /// Require at least one tool call.
    Required,
    /// Disable tool calls.
    Disabled,
}

/// Controls how providers should format assistant output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ResponseFormat {
    /// Return plain text.
    #[default]
    Text,
    /// Return JSON content.
    Json,
    /// Requests JSON conforming to this schema; parsing is not full schema validation.
    JsonSchema {
        /// Schema used by the adapter to request structured output.
        schema: Value,
    },
}

/// Per-call client settings.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct LlmOptions {
    pub(crate) translator: Option<std::sync::Arc<super::LlmTranslator>>,
    /// Provider generation-token cap, including reasoning where applicable.
    /// Zero, unrepresentable values, and provider_config cap aliases are rejected.
    pub max_output_tokens: Option<u32>,
    /// Optional label for tracing.
    pub name: Option<String>,
    /// Preamble sent before history.
    pub preamble: Option<String>,
    /// Tools available to the model.
    pub tools: Vec<ToolDefinition>,
    /// Reasoning depth. `None` leaves the adapter/provider default unspecified.
    pub thinking: Option<ThinkingLevel>,
    /// Tool-call policy.
    pub tool_choice: ToolChoice,
    /// Prompt hint describing user JSON; ModelCogs does not validate input against this schema.
    pub input_schema: Option<Value>,
    /// Preferred assistant output format.
    pub response_format: ResponseFormat,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Provider-specific request configuration for knobs ModelCogs does not model.
    pub provider_config: Option<Value>,
    /// Prompt caching policy. `None` means no explicit cache control.
    /// Currently only used by Anthropic; other providers cache automatically.
    pub cache: Option<CacheControl>,
}

impl LlmOptions {
    /// Returns the selected explicit model policy, if any.
    pub fn translator(&self) -> Option<&super::LlmTranslator> {
        self.translator.as_deref()
    }
    /// Sets the generation budget; validated at construction and request preparation.
    pub fn with_max_output_tokens(mut self, tokens: u32) -> Self {
        self.max_output_tokens = Some(tokens);
        self
    }

    /// Sets the system preamble sent before user history.
    pub fn with_preamble(mut self, preamble: impl Into<String>) -> Self {
        self.preamble = Some(preamble.into());
        self
    }

    /// Registers the tools available to the model for this call.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Requests a reasoning level; `None` leaves the adapter/provider default unspecified.
    /// Use `Some(ThinkingLevel::Off)` to explicitly request disabling reasoning.
    pub fn with_thinking(mut self, thinking: ThinkingLevel) -> Self {
        self.thinking = Some(thinking);
        self
    }

    /// Clears the explicit thinking level.
    pub fn without_thinking(mut self) -> Self {
        self.thinking = None;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_optional_thinking_for_test(
        mut self,
        thinking: Option<ThinkingLevel>,
    ) -> Self {
        self.thinking = thinking;
        self
    }

    /// Sets the tool-call policy for this request.
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    /// Sets a label used in tracing spans.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Sets the input schema.
    pub fn with_input_schema(mut self, schema: Value) -> Self {
        self.input_schema = Some(schema);
        self
    }

    pub(crate) fn effective_preamble(&self) -> Option<String> {
        match (&self.preamble, &self.input_schema) {
            (None, None) => None,
            (Some(preamble), None) => Some(preamble.clone()),
            (None, Some(schema)) => Some(Self::input_schema_hint(schema)),
            (Some(preamble), Some(schema)) => {
                Some(format!("{preamble}\n\n{}", Self::input_schema_hint(schema)))
            }
        }
    }

    fn input_schema_hint(schema: &Value) -> String {
        format!("The user message is JSON. Interpret it using this JSON Schema: {schema}")
    }

    pub(crate) fn wants_json_output(&self) -> bool {
        !matches!(self.response_format, ResponseFormat::Text)
    }

    /// Sets the structured-output schema and enables JSON output mode.
    pub fn with_output_schema(mut self, schema: Value) -> Self {
        self.response_format = ResponseFormat::JsonSchema { schema };
        self
    }

    /// Sets the preferred assistant output format.
    pub fn with_response_format(mut self, response_format: ResponseFormat) -> Self {
        self.response_format = response_format;
        self
    }

    /// Sets the sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Clears the explicit temperature.
    pub fn without_temperature(mut self) -> Self {
        self.temperature = None;
        self
    }

    /// Sets provider-specific request configuration.
    pub fn with_provider_config(mut self, provider_config: Value) -> Self {
        self.provider_config = Some(provider_config);
        self
    }

    /// Clears native request configuration.
    pub fn without_provider_config(mut self) -> Self {
        self.provider_config = None;
        self
    }

    /// Builds a provider client; explicit URL temperature, thinking and cache override these options.
    pub async fn create(self, model_url: &str) -> Result<LlmClient, ModelError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .llm_with(model_url, self)
            .await
    }
}

/// Validates tool names and parameter objects before provider dispatch.
#[allow(dead_code)]
pub(crate) fn validate_tools(
    provider: Provider,
    tools: &[ToolDefinition],
) -> Result<(), ModelError> {
    let mut seen = std::collections::HashSet::new();
    for tool in tools {
        if tool.name.trim().is_empty() {
            return Err(ModelError::new(
                crate::core::ErrorKind::Validation,
                "tool name must not be empty",
            ));
        }
        if !seen.insert(tool.name.as_str()) {
            return Err(ModelError::new(
                crate::core::ErrorKind::Validation,
                format!("duplicate tool name '{}'", tool.name),
            ));
        }
        if !tool.parameters.is_object() {
            return Err(ModelError::unsupported(
                provider,
                format!("tool '{}' has a non-object JSON schema", tool.name),
            ));
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn parse_json_output(text: &str) -> Result<Value, ModelError> {
    serde_json::from_str(text).map_err(|e| ModelError::deserialize(&e, text))
}

pub(crate) fn decode_output_text(
    text: &str,
    wants_json_output: bool,
) -> Result<LlmOutput, ModelError> {
    if wants_json_output {
        parse_json_output(text).map(LlmOutput::Json)
    } else {
        Ok(LlmOutput::Text(text.to_owned()))
    }
}

// ── LlmClient trait ──────────────────────────────────────────────────────────────

/// Provider-agnostic stateless LLM client.
///
/// Options are fixed at construction time and owned by the implementation.
/// Callers push input messages to history before calling `execute`, and
/// push tool-result messages after dispatch.
use super::client::LlmClient;

impl LlmOptions {
    /// Returns the schema from the sole authoritative response format.
    pub(crate) fn output_schema(&self) -> Option<&Value> {
        match &self.response_format {
            ResponseFormat::JsonSchema { schema } => Some(schema),
            _ => None,
        }
    }
}

impl ToolCall {
    /// Constructs required values; optional controls start unset.
    pub fn new(id: String, name: String, args: Value) -> Self {
        Self {
            id,
            name,
            args,
            thought_signatures: None,
        }
    }
    /// Sets `thought_signatures` for this value.
    pub fn with_thought_signatures(mut self, value: Vec<String>) -> Self {
        self.thought_signatures = Some(value);
        self
    }
}

impl LlmOptions {
    /// Sets `cache` for this value.
    pub fn with_cache(mut self, value: CacheControl) -> Self {
        self.cache = Some(value);
        self
    }
}

/// Merges native defaults underneath explicitly constructed wire fields; callers validate first.
pub(crate) fn native_defaults(payload: Value, native: Option<&Value>) -> Value {
    let mut merged = native
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Value::Object(fields) = payload {
        merged.extend(fields);
    }
    Value::Object(merged)
}

crate::core::debug::private_debug!(
    Attachment,
    Message,
    ToolCall,
    LlmOutput,
    LlmResponse,
    LlmOptions
);
