use super::*;
use crate::llm::{TokenCount, counting};

const PROMPT_FIELDS: &[&str] = &["messages", "tools", "tool_choice", "response_format"];

impl ChatCompletionsClient {
    /// Estimates the prompt projection of the same request builder used for generation.
    pub(super) fn estimate_request(
        &self,
        options: &LlmOptions,
        messages: &[Message],
    ) -> Result<TokenCount, ModelError> {
        let payload = measurement_payload(self.url.provider(), &self.model, options, messages)?;
        counting::estimate(
            &counting::project(&payload, PROMPT_FIELDS),
            payload["messages"].as_array().map_or(0, Vec::len),
            payload["tools"].as_array().map_or(0, Vec::len),
        )
    }
}

/// Validates measurement support and builds the same payload used for generation.
fn measurement_payload(
    provider: &Provider,
    model: &str,
    options: &LlmOptions,
    messages: &[Message],
) -> Result<Value, ModelError> {
    counting::validate_measurement(provider.clone(), options, messages, false)?;
    let enabled = !options.tools.is_empty() && options.tool_choice != ToolChoice::Disabled;
    Ok(build_payload(provider, model, options, messages, enabled))
}
