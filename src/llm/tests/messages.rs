use crate::llm::{Attachment, Message, MessagePart, Role, TokenUsage};
use serde_json::{Value, json};

/// Constructors omit the optional key, preserving the previous storage representation.
#[test]
fn constructors_default_to_no_key() {
    let messages = [
        Message::user("hello"),
        Message::assistant("hello"),
        Message::tool_output("call-1".into(), "result"),
        Message::from_json(Role::User, &json!({"hello":true})).unwrap(),
    ];
    for message in messages {
        assert!(message.key.is_none());
        assert!(serde_json::to_value(&message).unwrap().get("key").is_none());
    }
}

/// Old records and explicit null keys deserialize without a migration.
#[test]
fn legacy_and_null_keys_remain_readable() {
    let mut record = serde_json::to_value(Message::user("hello")).unwrap();
    assert!(
        serde_json::from_value::<Message>(record.clone())
            .unwrap()
            .key
            .is_none()
    );
    record["key"] = Value::Null;
    assert!(
        serde_json::from_value::<Message>(record)
            .unwrap()
            .key
            .is_none()
    );
}

/// Keys round-trip unchanged and survive cloning and subsequent builder calls.
#[test]
fn key_survives_storage_and_builders() {
    let message = Message::user("hello")
        .with_key("message:42/नमस्ते")
        .with_usage(TokenUsage {
            input: Some(3),
            output: None,
        })
        .with_url("image/png", "https://example.com/image.png");
    let encoded = serde_json::to_value(message.clone()).unwrap();
    assert_eq!(encoded["key"], "message:42/नमस्ते");
    let decoded: Message = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded.key, message.key);
    assert!(matches!(decoded.parts(),
        [MessagePart::Text(text), MessagePart::Attachment(Attachment::Url { url, .. })]
        if text == "hello" && url == "https://example.com/image.png"
    ));
    assert_eq!(decoded.usage.unwrap().input, Some(3));
    assert_eq!(
        message.with_key(String::from("replacement")).key.as_deref(),
        Some("replacement")
    );
}

/// Stored user media preceded text on the wire. Retain that order and the old serialized shape.
#[test]
fn legacy_user_turn_keeps_inline_images_before_text() {
    let record = json!({
        "key": "scene-7",
        "role": {"role": "user"},
        "content": "Inspect",
        "attachments": [
            {"type":"inline","mime_type":"image/png","data":"YQ=="},
            {"type":"inline","mime_type":"image/png","data":"Yg=="}
        ],
        "usage": {"input": 7, "output": null}
    });
    let message: Message = serde_json::from_value(record.clone()).unwrap();
    assert!(matches!(message.parts(), [
        MessagePart::Attachment(Attachment::Inline { data: a, .. }),
        MessagePart::Attachment(Attachment::Inline { data: b, .. }),
        MessagePart::Text(text),
    ] if a == "YQ==" && b == "Yg==" && text == "Inspect"));
    assert_eq!(serde_json::to_value(message).unwrap(), record);
}

/// Tool result text remains the correlated result, with media recorded as supporting content.
#[test]
fn legacy_tool_result_preserves_id_and_attachment() {
    let record = json!({
        "role": {"role":"tool","call_id":"call-1"},
        "content": "{\"ready\":true}",
        "attachments": [{"type":"url","mime_type":"image/png","url":"https://example.com/a.png"}]
    });
    let message: Message = serde_json::from_value(record.clone()).unwrap();
    assert!(matches!(message.role, Role::Tool { ref call_id } if call_id == "call-1"));
    assert!(matches!(message.parts(), [
        MessagePart::Text(text),
        MessagePart::Attachment(Attachment::Url { url, .. }),
    ] if text == "{\"ready\":true}" && url.ends_with("a.png")));
    assert_eq!(serde_json::to_value(message).unwrap(), record);
}

#[test]
fn ordered_parts_round_trip_and_reject_ambiguous_saved_input() {
    let message = Message::from_parts(
        Role::User,
        [
            MessagePart::text("Approved"),
            MessagePart::inline("image/png", b"a"),
            MessagePart::text("Current"),
            MessagePart::url("image/png", "https://example.com/b.png"),
            MessagePart::text("Compare"),
        ],
    );
    let record = serde_json::to_value(message).unwrap();
    assert_eq!(record["parts"].as_array().unwrap().len(), 5);
    let decoded: Message = serde_json::from_value(record.clone()).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), record);
    for (field, value) in [("content", json!("other text")), ("attachments", json!([]))] {
        let mut ambiguous = record.clone();
        ambiguous[field] = value;
        assert!(serde_json::from_value::<Message>(ambiguous).is_err());
    }
}

#[test]
fn text_projection_concatenates_without_adding_whitespace() {
    let message = Message::from_parts(
        Role::System,
        [MessagePart::text("First"), MessagePart::text("\nSecond")],
    );
    assert_eq!(message.text_content(), "First\nSecond");
}
