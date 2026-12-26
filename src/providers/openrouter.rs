use crate::core::error::http;
use crate::llm::LlmBackend;
mod measurement;
mod media;
mod streaming;
mod usage;
mod video;
pub(crate) use media::{new_image_client, new_sound_client, new_stt_client, new_tts_client};
pub(crate) use video::{new_video_client, verify_openrouter_video_webhook};

use reqwest::Client as HttpClient;
use serde_json::{Value, json};

use crate::llm::{
    Attachment, LlmClient, LlmOptions, LlmOutput, LlmResponse, Message, ModelError, ModelUrl,
    Provider, Role, ThinkingLevel, TokenUsage, ToolCall, ToolChoice, ToolDefinition,
    configured_base_url, decode_output_text, required_api_key, validate_tools,
};

const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
const DEFAULT_API_KEY_ENV: &str = "OPENROUTER_API_KEY";
const WAVESPEED_LLM_BASE_URL: &str = "https://llm.wavespeed.ai/v1";
const WAVESPEED_API_KEY_ENV: &str = "WAVESPEED_API_KEY";

struct ChatCompletionsClient {
    http: HttpClient,
    api_key: String,
    base_url: String,
    model: String,
    options: LlmOptions,
    url: ModelUrl,
}

/// Creates an OpenRouter or WaveSpeed chat client with the selected service's credentials and host.
pub(super) fn new_client(url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, ModelError> {
    let (base_url, key_env) = match url.provider() {
        Provider::OpenRouter => (DEFAULT_BASE_URL, DEFAULT_API_KEY_ENV),
        Provider::WaveSpeed => (WAVESPEED_LLM_BASE_URL, WAVESPEED_API_KEY_ENV),
        provider => {
            return Err(ModelError::unsupported(
                provider.clone(),
                "chat completions",
            ));
        }
    };
    crate::llm::counting::validate_options(url.provider().clone(), &options)?;
    let api_key = required_api_key(url, key_env)?;
    Ok(LlmClient::from_backend(ChatCompletionsClient {
        http: HttpClient::new(),
        api_key,
        base_url: configured_base_url(url, base_url),
        model: url.model.clone(),
        options,
        url: url.clone(),
    }))
}

impl LlmBackend for ChatCompletionsClient {
    fn supports_stream_headers(&self) -> bool {
        true
    }

    async fn stream<'a>(
        &'a self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::LlmStream<'a>, ModelError> {
        streaming::start(self, messages, headers)
            .await
            .map_err(|error| {
                error
                    .with_context(self.url.provider().clone(), "streaming generation")
                    .sanitized(&[&self.api_key])
            })
    }
    fn model_url(&self) -> &ModelUrl {
        &self.url
    }

    fn options(&self) -> &LlmOptions {
        &self.options
    }

    fn estimate_tokens(&self, messages: &[Message]) -> Result<crate::llm::TokenCount, ModelError> {
        self.estimate_request(&self.options, messages)
            .map_err(|error| {
                error
                    .with_context(self.url.provider().clone(), "token estimation")
                    .sanitized(&[&self.api_key])
            })
    }

    fn estimate_content_tokens(&self, content: &str) -> Result<crate::llm::TokenCount, ModelError> {
        self.estimate_request(&LlmOptions::default(), &[Message::user(content)])
            .map_err(|error| {
                error
                    .with_context(self.url.provider().clone(), "token estimation")
                    .sanitized(&[&self.api_key])
            })
    }

    fn supports_execute_headers(&self) -> bool {
        true
    }

    async fn execute(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<LlmResponse, ModelError> {
        let provider = self.url.provider();
        let payload = self.generation_payload(messages).map_err(|error| {
            error
                .with_context(provider.clone(), "generation")
                .sanitized(&[&self.api_key])
        })?;
        let wants_json_output = self.options.wants_json_output();

        let mut response = http::mapped_generation_raw(
            self.request(&payload, headers)?,
            provider.clone(),
            "generation",
            &[&self.api_key],
            |response, wire| {
                let mut result = map_response(provider, response, wants_json_output)?;
                if *provider == Provider::OpenRouter {
                    result.provider_cost = usage::cost(wire)?;
                }
                Ok(result)
            },
        )
        .await?;
        if *provider == Provider::WaveSpeed {
            preserve_wavespeed_correlation(&mut response);
        }
        Ok(response)
    }
}

impl ChatCompletionsClient {
    fn generation_payload(&self, messages: &[Message]) -> Result<Value, ModelError> {
        let provider = self.url.provider();
        crate::llm::counting::validate_options(provider.clone(), &self.options)?;
        validate_history(messages)?;
        validate_tools(provider.clone(), &self.options.tools)?;
        if *provider == Provider::WaveSpeed {
            validate_wavespeed_attachments(messages)?;
        }
        let enabled =
            !self.options.tools.is_empty() && self.options.tool_choice != ToolChoice::Disabled;
        Ok(build_payload(
            provider,
            &self.model,
            &self.options,
            messages,
            enabled,
        ))
    }

    fn request(
        &self,
        payload: &Value,
        headers: &::http::HeaderMap,
    ) -> Result<reqwest::RequestBuilder, ModelError> {
        crate::provider_call::without_redirects(
            self.http
                .post(chat_completions_endpoint(&self.base_url))
                .bearer_auth(&self.api_key)
                .json(payload),
            headers,
        )
    }
}

/// Prevents unsupported WaveSpeed attachments from being dropped by the shared serializer.
fn validate_wavespeed_attachments(messages: &[Message]) -> Result<(), ModelError> {
    for message in messages {
        for attachment in &message.attachments {
            let supported_role = matches!(message.role, Role::User | Role::Tool { .. });
            let supported_image = matches!(
                attachment,
                Attachment::Inline { mime_type, .. } | Attachment::Url { mime_type, .. }
                    if mime_type.starts_with("image/")
            );
            if !(supported_role && supported_image) {
                return Err(ModelError::unsupported(
                    Provider::WaveSpeed,
                    "this attachment; chat accepts inline or hosted images on user and tool messages",
                ));
            }
        }
    }
    Ok(())
}

fn chat_completions_endpoint(base_url: &str) -> String {
    format!("{}/chat/completions", base_url.trim_end_matches('/'))
}

/// A WaveSpeed chat correlation ID cannot be used to look up a media prediction charge.
pub(super) fn preserve_wavespeed_correlation(response: &mut LlmResponse) {
    if let Some(id) = response.provider_request_id.take() {
        response.raw_metadata.get_or_insert_with(|| json!({}))["request_id"] = Value::String(id);
    }
}

/// Rejects empty history and a final assistant tool call without subsequent results.
fn validate_history(messages: &[Message]) -> Result<(), ModelError> {
    if messages.is_empty() {
        return Err(ModelError::new(
            crate::core::ErrorKind::Validation,
            "messages must not be empty",
        ));
    }
    if matches!(
        messages.last().map(|m| &m.role),
        Some(Role::AssistantToolCalls { .. })
    ) {
        return Err(ModelError::new(
            crate::core::ErrorKind::Validation,
            "history ends with assistant tool calls without tool results",
        ));
    }
    Ok(())
}

/// Constructs provider wire input, including enabled tools, schemas and generation settings.
fn build_payload(
    provider: &Provider,
    model: &str,
    options: &LlmOptions,
    messages: &[Message],
    tools_enabled: bool,
) -> Value {
    let mut payload = json!({
        "model": model,
        "messages": build_messages(messages, options.effective_preamble().as_deref()),
        "stream": false,
    });

    payload = crate::llm::native_defaults(payload, options.provider_config.as_ref());
    if let Some(cap) = options.max_output_tokens {
        payload["max_tokens"] = json!(cap);
    }
    if let Some(t) = options.temperature {
        payload["temperature"] = json!(t);
    }
    if let Some(level) = &options.thinking {
        let effort = reasoning_effort(level);
        if *provider == Provider::WaveSpeed {
            payload["reasoning_effort"] = json!(effort);
        } else {
            payload["reasoning"] = json!({ "effort": effort });
        }
    }

    if tools_enabled {
        payload["tools"] = Value::Array(build_tools(&options.tools));
        payload["tool_choice"] = match options.tool_choice {
            ToolChoice::Required => Value::String("required".into()),
            ToolChoice::Auto => Value::String("auto".into()),
            ToolChoice::Disabled => Value::String("none".into()),
        };
    }

    if options.wants_json_output() {
        payload["response_format"] = match options.output_schema() {
            Some(schema) => json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_output",
                    "strict": true,
                    "schema": schema,
                }
            }),
            None => json!({ "type": "json_object" }),
        };
    }

    payload
}

/// Maps the explicit levels to the service's effort values.
fn reasoning_effort(level: &ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off => "none",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High => "high",
        ThinkingLevel::XHigh => "xhigh",
    }
}

/// Serializes retained history and adapter instructions into provider messages.
fn build_messages(history: &[Message], preamble: Option<&str>) -> Vec<Value> {
    let mut out = Vec::with_capacity(history.len() + usize::from(preamble.is_some()));
    if let Some(system) = preamble {
        out.push(json!({ "role": "system", "content": system }));
    }

    for msg in history {
        match &msg.role {
            Role::System => out.push(json!({ "role": "system", "content": msg.content })),
            Role::User => out.push(build_user_message(msg)),
            Role::Assistant => out.push(json!({ "role": "assistant", "content": msg.content })),
            Role::AssistantToolCalls { calls } => {
                let tool_calls: Vec<Value> = calls
                    .iter()
                    .map(|call| {
                        json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.args.to_string(),
                            }
                        })
                    })
                    .collect();
                out.push(json!({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": tool_calls,
                }));
            }
            Role::Tool { call_id } => {
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": msg.content,
                }));
                push_tool_attachment_messages(&mut out, &msg.attachments);
            }
        }
    }
    out
}

/// Serializes user text and supported attachments in provider content format.
fn build_user_message(message: &Message) -> Value {
    if message.attachments.is_empty() {
        return json!({ "role": "user", "content": message.content });
    }

    let mut parts = Vec::with_capacity(
        message.attachments.len() + if message.content.is_empty() { 0 } else { 1 },
    );
    parts.extend(message.attachments.iter().filter_map(image_part));
    if !message.content.is_empty() {
        parts.push(json!({ "type": "text", "text": message.content }));
    }
    json!({ "role": "user", "content": parts })
}

fn push_tool_attachment_messages(out: &mut Vec<Value>, attachments: &[Attachment]) {
    for part in attachments.iter().filter_map(image_part) {
        out.push(json!({
            "role": "user",
            "content": [part]
        }));
    }
}

/// Serializes supported image attachments and omits unsupported attachment forms.
fn image_part(att: &Attachment) -> Option<Value> {
    let url = match att {
        Attachment::Inline { mime_type, data } if mime_type.starts_with("image/") => {
            Some(format!("data:{mime_type};base64,{data}"))
        }
        Attachment::Url { mime_type, url } if mime_type.starts_with("image/") => Some(url.clone()),
        Attachment::Inline { mime_type, .. } | Attachment::Url { mime_type, .. } => {
            tracing::warn!(mime_type = %mime_type, "Chat Completions attachment support is image-only; dropping attachment");
            None
        }
        Attachment::File { path, .. } => {
            tracing::warn!(path = %path, "file attachment was not materialized before Chat Completions serialization; dropping");
            None
        }
    }?;
    Some(json!({
        "type": "image_url",
        "image_url": {
            "url": url,
        }
    }))
}

/// Serializes enabled tool definitions and their parameter schemas for this provider.
fn build_tools(tools: &[ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            })
        })
        .collect()
}

/// Rejects token-limited output before normalizing content, calls and usage.
fn map_response(
    provider: &Provider,
    response: Value,
    wants_json_output: bool,
) -> Result<LlmResponse, ModelError> {
    crate::llm::counting::check_output_limit(provider.clone(), &response)?;
    check_response_failure(provider, &response, "generation")?;
    let usage = reported_tokens(&response)?;
    let provider_model = response
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);
    let metadata = Some(json!({
        "id": response.get("id").cloned().unwrap_or(Value::Null),
        "object": response.get("object").cloned().unwrap_or(Value::Null),
    }));
    let message = response
        .pointer("/choices/0/message")
        .ok_or_else(|| ModelError::invalid("missing choices[0].message", &response))?;

    let calls = collect_tool_calls(message)?;
    let output = if calls.is_empty() {
        let text = message
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ModelError::new(
                    crate::ErrorKind::InvalidResponse,
                    "missing choices[0].message.content or tool_calls",
                )
            })?;
        decode_response_text(text, wants_json_output)?
    } else {
        LlmOutput::ToolCalls {
            text: message
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_owned),
            calls,
        }
    };
    Ok(LlmResponse::new(provider.clone(), output)
        .with_usage(usage)
        .with_provider_model(provider_model)
        .with_raw_metadata(metadata))
}

/// Distinguishes generated JSON decoding failures from malformed HTTP/SSE envelopes.
fn decode_response_text(text: &str, wants_json_output: bool) -> Result<LlmOutput, ModelError> {
    decode_output_text(text, wants_json_output).map_err(|cause| {
        ModelError::new(
            crate::ErrorKind::Deserialize,
            "Chat Completions returned invalid JSON output",
        )
        .with_source(cause)
    })
}

/// Preserves choice-level failures and refusals before interpreting any generated output.
pub(super) fn check_response_failure(
    provider: &Provider,
    response: &Value,
    operation: &'static str,
) -> Result<(), ModelError> {
    let Some(choice) = response.pointer("/choices/0") else {
        return Ok(());
    };
    if let Some(error) = choice.get("error").filter(|error| !error.is_null()) {
        return Err(crate::core::error::provider_failure(
            provider.clone(),
            operation,
            error,
            &[],
        ));
    }
    let reason = choice.get("finish_reason").and_then(Value::as_str);
    let refused = choice
        .get("message")
        .or_else(|| choice.get("delta"))
        .and_then(|message| message.get("refusal"))
        .is_some_and(|refusal| !refusal.is_null() && refusal != "");
    let message = match reason {
        Some("error") => "generation failed",
        Some("content_filter") => "generation was blocked by a content filter",
        _ if refused => "provider refused to generate an answer",
        _ => return Ok(()),
    };
    Err(crate::core::error::provider_failure_message(
        provider.clone(),
        operation,
        response,
        &[],
        message,
    ))
}

/// Parses provider function calls and rejects malformed arguments or missing identifiers.
fn collect_tool_calls(message: &Value) -> Result<Vec<ToolCall>, ModelError> {
    let mut calls = Vec::new();
    let Some(native_calls) = message.get("tool_calls").filter(|calls| !calls.is_null()) else {
        return Ok(calls);
    };
    let native_calls = native_calls
        .as_array()
        .ok_or_else(|| ModelError::invalid("message.tool_calls must be an array", message))?;
    for call in native_calls {
        calls.push(parse_tool_call(call)?);
    }
    Ok(calls)
}

/// Parses one native function call while retaining argument-decoder details.
fn parse_tool_call(call: &Value) -> Result<ToolCall, ModelError> {
    let id = call.get("id").and_then(Value::as_str).ok_or_else(|| {
        ModelError::new(
            crate::core::ErrorKind::InvalidResponse,
            "tool call missing id",
        )
    })?;
    let function = call.get("function").ok_or_else(|| {
        ModelError::new(
            crate::core::ErrorKind::InvalidResponse,
            "tool call missing function",
        )
    })?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ModelError::new(
                crate::core::ErrorKind::InvalidResponse,
                "tool call missing function name",
            )
        })?;
    let raw_args = function
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ModelError::new(
                crate::core::ErrorKind::InvalidResponse,
                "function call missing string arguments",
            )
        })?;
    let args = serde_json::from_str(raw_args).map_err(|e| {
        ModelError::new(
            crate::ErrorKind::Deserialize,
            "Chat Completions returned invalid JSON tool arguments",
        )
        .with_source(ModelError::deserialize(&e, raw_args))
    })?;
    Ok(ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        args,
        thought_signatures: None,
    })
}

/// Reads the provider's optional counts from the decoded usage object.
fn reported_tokens(raw: &Value) -> Result<Option<TokenUsage>, ModelError> {
    let Some(usage) = raw.get("usage").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if !usage.is_object() {
        return Err(ModelError::invalid("invalid usage object", raw));
    }
    let count = |key: &str| {
        usage
            .get(key)
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| ModelError::invalid(format!("invalid usage.{key}"), raw))
            })
            .transpose()
    };
    let tokens = TokenUsage {
        input: count("prompt_tokens")?,
        output: count("completion_tokens")?,
    };
    Ok((tokens.input.is_some() || tokens.output.is_some()).then_some(tokens))
}

#[cfg(test)]
#[path = "openrouter/tests/mod.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/openrouter_thinking.rs"]
mod thinking_tests;

#[cfg(test)]
#[path = "tests/openrouter_parsing.rs"]
mod parsing_tests;
