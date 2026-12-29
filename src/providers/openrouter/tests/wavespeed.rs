use super::super::*;
use crate::catalog::{ModelCatalog, ModelEntry};
use crate::llm::{LlmCapabilities, LlmEvent, LlmTranslator, TokenCountSource};
use crate::providers::tests::http::{serve, serve_content, serve_stream};
use crate::registry::ProviderRegistry;
use crate::{ErrorKind, GenerationMetadata};
use futures_util::StreamExt;
use std::time::Duration;

const MODEL: &str = "deepseek/deepseek-v4-flash";

fn route(base: &str) -> String {
    format!("wavespeed:///{MODEL}?base_url={base}/v1&api_key_env=CARGO_PKG_VERSION")
}

fn payload(request: &str) -> Value {
    let (headers, body) = request.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("POST /v1/chat/completions "));
    let auth = format!("authorization: Bearer {}", env!("CARGO_PKG_VERSION"));
    assert!(headers.lines().any(|line| line == auth));
    let body: Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["model"], MODEL);
    body
}

#[tokio::test]
async fn executes_json_chat_with_vision_and_typed_controls() {
    let body = format!(
        " \n {}",
        json!({
            "id":"chatcmpl-123", "request_id":"chat-request-123", "model":MODEL,
            "object":"chat.completion",
            "choices":[{"message":{"content":"{\"label\":\"lamp\"}"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":8,"completion_tokens":4}
        })
    );
    let (base, requests) = serve_content(200, "application/json", body);
    let schema = json!({
        "type":"object", "properties":{"label":{"type":"string"}},
        "required":["label"], "additionalProperties":false
    });
    let client = LlmOptions::default()
        .with_output_schema(schema.clone())
        .with_temperature(0.5)
        .with_max_output_tokens(64)
        .with_thinking(ThinkingLevel::Medium)
        .with_provider_config(json!({"top_p":0.9}))
        .create(&route(&base))
        .await
        .unwrap();
    let input = Message::user("Label this image").with_attachment(Attachment::Url {
        mime_type: "image/png".into(),
        url: "https://example.com/lamp.png".into(),
    });
    let result = client.execute(&[input]).await.unwrap();

    assert!(matches!(&result.output, LlmOutput::Json(value) if value == &json!({"label":"lamp"})));
    assert_eq!(result.provider(), Some(&Provider::WaveSpeed));
    assert_eq!(result.provider_model(), Some(MODEL));
    let usage = result.usage.unwrap();
    assert_eq!(usage.input, Some(8));
    assert_eq!(usage.output, Some(4));
    assert_eq!(result.provider_request_id(), None);
    assert_eq!(result.provider_cost(), None);
    let metadata = result.raw_metadata.as_ref().unwrap();
    assert_eq!(metadata["id"], "chatcmpl-123");
    assert_eq!(metadata["request_id"], "chat-request-123");
    assert_eq!(
        ProviderRegistry::new()
            .fetch_provider_cost(&result)
            .await
            .unwrap(),
        None
    );

    let request = payload(&requests.recv().unwrap());
    assert_eq!(request["stream"], false);
    assert_eq!(request["max_tokens"], 64);
    assert_eq!(request["temperature"], 0.5);
    assert_eq!(request["top_p"], 0.9);
    assert_eq!(request["reasoning_effort"], "medium");
    assert!(request.get("reasoning").is_none());
    assert_eq!(request["response_format"]["json_schema"]["schema"], schema);
    assert_eq!(
        request["messages"][0]["content"][1]["image_url"]["url"],
        "https://example.com/lamp.png"
    );
    assert_eq!(
        request["messages"][0]["content"][0]["text"],
        "Label this image"
    );
}

#[tokio::test]
async fn streams_tool_calls_and_final_usage_after_keepalive() {
    let tool = json!({"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{\"id\":1}"}});
    let body = format!(
        ": WAVESPEED PROCESSING\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({
            "id":"chatcmpl-123", "model":MODEL, "choices":[{
                "index":0, "delta":{"tool_calls":[tool]}, "finish_reason":"tool_calls"
            }]
        }),
        json!({"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5}})
    );
    let (base, requests) = serve_stream(vec![(body, Duration::ZERO)], 0);
    let client = LlmOptions::default()
        .with_tools(vec![ToolDefinition::new(
            "lookup",
            "Look up an item",
            json!({"type":"object"}),
        )])
        .with_tool_choice(ToolChoice::Required)
        .create(&route(&base))
        .await
        .unwrap();
    let mut events = client
        .stream(&[Message::user("Look up item 1")])
        .await
        .unwrap();
    assert!(matches!(
        events.next().await.unwrap().unwrap(),
        LlmEvent::ToolCallDelta { index: 0, .. }
    ));
    let LlmEvent::Completed { response } = events.next().await.unwrap().unwrap() else {
        panic!("expected completion");
    };
    let LlmOutput::ToolCalls { calls, .. } = response.output else {
        panic!("expected tool calls");
    };
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call-1");
    assert_eq!(calls[0].name, "lookup");
    assert_eq!(calls[0].args, json!({"id":1}));
    assert_eq!(response.provider, Provider::WaveSpeed);
    let usage = response.usage.unwrap();
    assert_eq!(usage.input, Some(12));
    assert_eq!(usage.output, Some(5));
    assert!(response.provider_request_id.is_none());
    assert_eq!(response.raw_metadata.unwrap()["request_id"], "mock-stream");
    assert!(events.next().await.is_none());

    let request = payload(&requests.recv().unwrap());
    assert_eq!(request["stream"], true);
    assert!(request.get("stream_options").is_none());
    assert_eq!(request["tool_choice"], "required");
    assert_eq!(request["tools"][0]["function"]["name"], "lookup");
}

#[tokio::test]
async fn preserves_errors_inside_successful_http_responses() {
    for (body, kind) in [
        (
            json!({"error":{"code":"overloaded","message":"retry later"},"request_id":"err-1"}),
            ErrorKind::Provider,
        ),
        (
            json!({"choices":[{"message":{"content":"partial"},"finish_reason":"length"}]}),
            ErrorKind::OutputLimitReached,
        ),
    ] {
        let (base, _requests) = serve(200, body);
        let client = LlmOptions::default().create(&route(&base)).await.unwrap();
        let error = client
            .execute(&[Message::user("Hello")])
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), kind);
        assert_eq!(error.provider(), Some(&Provider::WaveSpeed));
        if kind == ErrorKind::Provider {
            assert_eq!(error.provider_code(), Some("overloaded"));
            assert_eq!(error.request_id(), Some("err-1"));
        }
    }
}

#[tokio::test]
async fn stream_reports_late_failure_or_missing_completion() {
    for (tail, kind) in [
        (
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\",\"error\":{\"code\":\"overloaded\"}}]}\n\ndata: [DONE]\n\n",
            ErrorKind::Provider,
        ),
        ("data: [DONE]\n\n", ErrorKind::InvalidResponse),
    ] {
        let progress = json!({"choices":[{"index":0,"delta":{"content":"partial"}}]});
        let (base, _requests) = serve_content(
            200,
            "text/event-stream",
            format!("data: {progress}\n\n{tail}"),
        );
        let client = LlmOptions::default().create(&route(&base)).await.unwrap();
        let mut events = client.stream(&[Message::user("Hello")]).await.unwrap();
        assert!(
            matches!(events.next().await.unwrap().unwrap(), LlmEvent::TextDelta { text } if text == "partial")
        );
        let error = events.next().await.unwrap().err().unwrap();
        assert_eq!(error.kind(), kind);
        assert_eq!(error.provider(), Some(&Provider::WaveSpeed));
        if kind == ErrorKind::Provider {
            assert_eq!(error.provider_code(), Some("overloaded"));
        }
        assert!(events.next().await.is_none());
    }
}

#[tokio::test]
async fn applies_registry_policies_and_estimates_without_an_http_request() {
    let locator = "wavespeed:///deepseek/deepseek-v4-flash";
    let policy = LlmTranslator::default().with_capabilities(LlmCapabilities {
        max_output_tokens: Some(64),
        ..LlmCapabilities::default()
    });
    let catalog = ModelCatalog::new()
        .with_translator("wave-chat", policy.clone())
        .unwrap()
        .with_model(ModelEntry::new(locator).with_translator("wave-chat"))
        .unwrap();
    let from_catalog = ProviderRegistry::with_builtin_transports()
        .with_catalog(&catalog)
        .unwrap();
    let explicit = ProviderRegistry::with_builtin_transports()
        .with_llm_translator(locator, policy)
        .unwrap();
    let url = route("http://127.0.0.1:1");
    let messages = [Message::user("Hello")];
    for registry in [from_catalog, explicit] {
        let error = registry
            .llm_with(&url, LlmOptions::default().with_max_output_tokens(65))
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        let client = registry.llm(&url).await.unwrap();
        assert_eq!(
            client.estimate_tokens(&messages).unwrap().source,
            TokenCountSource::Estimated
        );
        let error = client.count_tokens(&messages).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        assert_eq!(error.provider(), Some(&Provider::WaveSpeed));
    }
}

#[tokio::test]
async fn rejects_unsupported_attachments_before_dispatch() {
    let client = LlmOptions::default()
        .create(&route("http://127.0.0.1:1"))
        .await
        .unwrap();
    let input = Message::user("Summarize this recording").with_attachment(Attachment::Url {
        mime_type: "audio/wav".into(),
        url: "https://example.com/recording.wav".into(),
    });
    let error = client.execute(&[input]).await.err().unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(error.provider(), Some(&Provider::WaveSpeed));
}
