//! Streaming from OpenRouter and WaveSpeed Chat Completions endpoints.

use super::*;
use crate::llm::{LlmEvent, LlmStream};
use crate::providers::streaming::{self as wire, compatible};

/// Sends one validated generation, preserving prompt construction and immutable options.
pub(super) async fn start<'a>(
    client: &'a ChatCompletionsClient,
    messages: &[Message],
    headers: &::http::HeaderMap,
) -> Result<LlmStream<'a>, ModelError> {
    let provider = client.url.provider();
    let mut payload = client.generation_payload(messages)?;
    wire::validate(&client.options)?;
    payload["stream"] = json!(true);
    if *provider == Provider::OpenRouter {
        payload["stream_options"] = json!({"include_usage":true});
    }
    let mut cost = None;
    wire::open(
        client.request(&payload, headers)?,
        &client.url,
        &client.options,
        Some(&client.api_key),
        compatible::initial(),
        move |event, data, assembled, options| {
            decode(provider, event, data, assembled, options, &mut cost)
        },
    )
    .await
}

/// Collects final usage before the terminal marker and existing completed-response mapping.
fn decode(
    provider: &Provider,
    event: &str,
    data: &str,
    assembled: &mut Value,
    options: &LlmOptions,
    cost: &mut Option<crate::ProviderCost>,
) -> Result<Vec<LlmEvent>, ModelError> {
    if event == "ping" {
        return Ok(vec![]);
    }
    if let Some(events) = compatible::chunk(data, provider.clone(), assembled)? {
        if *provider == Provider::OpenRouter && !assembled["usage"].is_null() {
            super::usage::update_cost(data.as_bytes(), cost)?;
        }
        return Ok(events);
    }
    let mut events = compatible::final_tools(assembled)?;
    let mut response = map_response(
        provider,
        std::mem::take(assembled),
        options.wants_json_output(),
    )?;
    response.provider_cost = cost.take();
    events.push(LlmEvent::Completed { response });
    Ok(events)
}

#[cfg(test)]
#[path = "tests/streaming.rs"]
mod tests;
