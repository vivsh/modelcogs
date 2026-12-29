//! Black-box provider construction, request and response fixtures through the public API.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use futures_util::StreamExt;
use modelcogs::{
    Provider,
    llm::{LlmEvent, LlmOptions, LlmOutput, Message, MessagePart, Role, TokenCountSource},
};
use serde_json::{Value, json};

/// Opens every supported remote pair with synthetic credentials without submitting or loading models.
/// The FastEmbed backend is covered by its feature-off test and local ONNX fixtures.
#[cfg(feature = "builtin-catalog")]
#[tokio::test]
async fn builtins_construct_all_remote_pairs() {
    let registry = crate::catalog_fixture::registry();
    macro_rules! open {
        ($method:ident, $($route:literal),+ $(,)?) => {
            $(
                let url=concat!($route,"?api_key_env=CARGO_PKG_VERSION");
                registry.$method(url).await
                    .unwrap_or_else(|e|panic!("{} {}: {e}",stringify!($method),$route));
            )+
        };
    }
    open!(
        llm,
        "openai:///gpt-4o",
        "gemini:///gemini-3.8-flash",
        "anthropic:///claude-test",
        "claude:///claude-test",
        "openrouter:///vendor/model",
        "wavespeed:///deepseek/deepseek-v4-flash",
        "ollama:///model"
    );
    open!(
        embeddings,
        "openai:///text-embedding-3-small",
        "gemini:///embed",
        "ollama:///embed"
    );
    open!(
        image,
        "fal:///openai/gpt-image-2",
        "gemini:///gemini-3.1-flash-image",
        "openrouter:///qwen/qwen-image-3-pro",
        "wavespeed:///wavespeed-ai/z-image/turbo",
        "krea:///image/krea/krea-3",
        "replicate:///black-forest-labs/flux-schnell"
    );
    open!(
        video,
        "fal:///fal-ai/wan/v2.2-5b/image-to-video",
        "gemini:///veo-3.1-generate-preview",
        "openrouter:///google/veo-3.1",
        "wavespeed:///wavespeed-ai/wan-2.2/image-to-video",
        "krea:///video/minimax/hailuo-02",
        "replicate:///minimax/video-01"
    );
    open!(
        speech,
        "fal:///fal-ai/kokoro/american-english",
        "gemini:///gemini-3.8-flash-tts",
        "openai:///tts-1",
        "openrouter:///hexgrad/kokoro-82m",
        "elevenlabs:///eleven_v3"
    );
    open!(
        transcription,
        "fal:///fal-ai/wizper",
        "gemini:///gemini-3.8-flash",
        "openai:///whisper-1"
    );
    open!(
        sound,
        "fal:///elevenlabs/sound-effects/v3",
        "openrouter:///bytedance-seed/seed-audio-1-5"
    );
    open!(music, "fal:///elevenlabs/music/v2");
    open!(
        voice_design,
        "fal:///fal-ai/qwen-3-tts/voice-design/1.7b",
        "elevenlabs:///eleven_ttv_v3"
    );
    open!(
        voice_clone,
        "fal:///fal-ai/qwen-3-tts/clone-voice/1.7b",
        "elevenlabs:///ivc"
    );
}

/// A client opened through the Claude alias retains model identity across counting and streaming.
#[tokio::test]
async fn alias_preserves_counting_and_streaming_after_registry_drop() {
    let events = [
        json!({"type":"message_start","message":{"id":"msg","type":"message","role":"assistant","model":"echo","content":[],"stop_reason":null,"usage":{"input_tokens":9,"output_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}),
        json!({"type":"message_stop"}),
    ];
    let body = events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect();
    let (base, calls) = http::serve(vec![
        http::json(json!({"input_tokens":9})),
        (200, "text/event-stream", body),
    ]);
    let registry = crate::catalog_fixture::registry();
    let url = format!("claude:///test-model?base_url={base}&api_key_env=CARGO_PKG_VERSION");
    let client = registry
        .llm_with(&url, LlmOptions::default().with_max_output_tokens(128))
        .await
        .unwrap();
    drop(registry);
    let messages = [Message::user("Hi")];
    let estimate = client.estimate_tokens(&messages).unwrap();
    assert_eq!(estimate.source, TokenCountSource::Estimated);
    assert!(calls.try_recv().is_err());
    let count = client.count_tokens(&messages).await.unwrap();
    assert_eq!(count.source, TokenCountSource::ProviderReported);
    assert_eq!(count.input_tokens, 9);
    let mut stream = client.stream(&messages).await.unwrap();
    assert!(
        matches!(stream.next().await.unwrap().unwrap(), LlmEvent::TextDelta{text} if text=="Hello")
    );
    let LlmEvent::Completed { response } = stream.next().await.unwrap().unwrap() else {
        panic!("missing completion")
    };
    assert_eq!(response.provider, Provider::Anthropic);
    assert!(matches!(response.output, LlmOutput::Text(text) if text=="Hello"));
    assert!(stream.next().await.is_none());
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 2);
    assert!(wires[0].starts_with("POST /messages/count_tokens "));
    assert!(wires[1].starts_with("POST /messages "));
    let payload = |wire: &str| -> Value {
        serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    let count = payload(&wires[0]);
    let stream = payload(&wires[1]);
    assert_eq!(count["model"], "test-model");
    assert_eq!(count["model"], stream["model"]);
    assert_eq!(count["messages"], stream["messages"]);
    assert!(count.get("max_tokens").is_none());
    assert_eq!(stream["max_tokens"], 128);
    assert_eq!(stream["stream"], true);
}

#[path = "support/catalog.rs"]
mod catalog_fixture;

/// Round-trips a complete answer and compares the ordered dispatch payload on both entry points.
#[tokio::test]
async fn multipart_user_order_reaches_direct_http_adapters() {
    let input = [Message::from_parts(
        Role::User,
        [
            MessagePart::text("Approved"),
            MessagePart::inline("image/png", b"a"),
            MessagePart::text("Current"),
            MessagePart::inline("image/png", b"b"),
            MessagePart::text("Compare"),
        ],
    )];
    let chat = json!({"choices":[{"message":{"content":"Compared"},"finish_reason":"stop"}]});
    let chat_parts = json!([
        {"type":"text", "text":"Approved"},
        {"type":"image_url", "image_url":{"url":"data:image/png;base64,YQ=="}},
        {"type":"text", "text":"Current"},
        {"type":"image_url", "image_url":{"url":"data:image/png;base64,Yg=="}},
        {"type":"text", "text":"Compare"}
    ]);
    for (model, pointer, expected, answer) in [
        (
            "openrouter:///vendor/model",
            "/messages/0/content",
            chat_parts.clone(),
            chat.clone(),
        ),
        (
            "wavespeed:///vendor/model",
            "/messages/0/content",
            chat_parts.clone(),
            chat.clone(),
        ),
        ("ollama:///model", "/messages/0/content", chat_parts, chat),
        (
            "openai:///model",
            "/input/0/content",
            json!([
                {"type":"input_text","text":"Approved"},
                {"type":"input_image","image_url":"data:image/png;base64,YQ=="},
                {"type":"input_text","text":"Current"},
                {"type":"input_image","image_url":"data:image/png;base64,Yg=="},
                {"type":"input_text","text":"Compare"}
            ]),
            json!({"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Compared"}]}]}),
        ),
        (
            "anthropic:///model",
            "/messages/0/content",
            json!([
                {"type":"text","text":"Approved"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"YQ=="}},
                {"type":"text","text":"Current"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"Yg=="}},
                {"type":"text","text":"Compare"}
            ]),
            json!({"content":[{"type":"text","text":"Compared"}],"stop_reason":"end_turn"}),
        ),
    ] {
        let (base, calls) = http::serve(vec![
            http::json(answer),
            (
                400,
                "application/json",
                r#"{"error":{"message":"fixture stops after stream startup"}}"#.into(),
            ),
        ]);
        let url = format!("{model}?base_url={base}&api_key_env=CARGO_PKG_VERSION");
        let client = LlmOptions::default().create(&url).await.unwrap();
        let response = client
            .execute(&input)
            .await
            .unwrap_or_else(|error| panic!("{model}: {error:?}"));
        assert_eq!(response.text().unwrap(), "Compared", "{model}");
        let error = client.stream(&input).await.err().unwrap();
        assert_eq!(error.http_status(), Some(400), "{model}");
        let requests: Vec<_> = calls.try_iter().collect();
        assert_eq!(requests.len(), 2, "{model}");
        for wire in requests {
            let body: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert_eq!(body.pointer(pointer), Some(&expected), "{model}");
        }
    }
}

/// An unmaterialized file fails at the indexed message part on both entry points.
#[tokio::test]
async fn multipart_invalid_parts_fail_before_dispatch() {
    let messages = [Message::user("Read").with_file("image/png", "/caller-owned.png")];
    for route in [
        "anthropic:///model",
        "openai:///model",
        "openrouter:///vendor/model",
        "wavespeed:///vendor/model",
        "ollama:///model",
    ] {
        let url = format!("{route}?base_url=http://127.0.0.1:1&api_key_env=CARGO_PKG_VERSION");
        let client = LlmOptions::default().create(&url).await.unwrap();
        for error in [
            client.execute(&messages).await.err().unwrap(),
            client.stream(&messages).await.err().unwrap(),
        ] {
            assert_eq!(
                error.kind(),
                modelcogs::ErrorKind::UnsupportedCapability,
                "{route}"
            );
            assert!(
                error.to_string().contains("message 0 part 1"),
                "{route}: {error}"
            );
        }
    }
}
