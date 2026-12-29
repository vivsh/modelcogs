use crate::llm::{Attachment, Message, MessagePart, Role};
use crate::{ErrorKind, ModelError, Provider};
use serde_json::{Value, json};
use std::borrow::Cow;

/// Checks built-in input contracts before any adapter projects the parts into its wire format.
pub(super) fn validate_parts(provider: &Provider, messages: &[Message]) -> Result<(), ModelError> {
    for (message_index, message) in messages.iter().enumerate() {
        let mut seen_attachment = false;
        for (part_index, part) in message.parts().iter().enumerate() {
            let problem = match part {
                MessagePart::Text(_)
                    if matches!(message.role, Role::Tool { .. }) && seen_attachment =>
                {
                    return Err(ModelError::new(
                        ErrorKind::Validation,
                        format!(
                            "message {message_index} part {part_index}: tool result text must precede attachments"
                        ),
                    ));
                }
                MessagePart::Text(_) => continue,
                MessagePart::Attachment(attachment) => {
                    seen_attachment = true;
                    attachment_problem(provider, &message.role, attachment)
                }
            };
            if let Some(problem) = problem {
                return Err(ModelError::unsupported(
                    provider.clone(),
                    format!("message {message_index} part {part_index}: {problem}"),
                ));
            }
        }
    }
    Ok(())
}

fn attachment_problem(
    provider: &Provider,
    role: &Role,
    attachment: &Attachment,
) -> Option<&'static str> {
    if !matches!(role, Role::User | Role::Tool { .. }) {
        return Some("attachments require a user or tool message");
    }
    let mime_type = match attachment {
        Attachment::Inline { mime_type, .. } | Attachment::Url { mime_type, .. } => mime_type,
        Attachment::File { .. } => {
            return Some("resolve the file to inline data or a supported URL");
        }
    };
    if provider != &Provider::Gemini && !mime_type.starts_with("image/") {
        return Some("this adapter accepts image attachments");
    }
    if provider == &Provider::Ollama
        && matches!(attachment, Attachment::Url { url, .. } if !url.starts_with("data:"))
    {
        return Some("Ollama requires inline image data");
    }
    None
}

/// Encodes ordered user content for a JSON adapter, with plain text on its scalar path.
pub(super) fn json_user_message(
    message: &Message,
    text_type: &str,
    image_part: impl Fn(&Attachment) -> Option<Value>,
) -> Value {
    let content = match message.parts() {
        [] => json!(""),
        [MessagePart::Text(text)] => json!(text),
        parts => Value::Array(
            parts
                .iter()
                .filter_map(|part| match part {
                    MessagePart::Text(text) if !text.is_empty() => {
                        Some(json!({"type":text_type,"text":text}))
                    }
                    MessagePart::Text(_) => None,
                    MessagePart::Attachment(image) => image_part(image),
                })
                .collect(),
        ),
    };
    json!({"role":"user","content":content})
}

/// Uses Chat Completions' text and image block types for a user message.
pub(super) fn chat_user_message(message: &Message) -> Value {
    json_user_message(message, "text", chat_image_part)
}

/// Replays tool-produced images after the correlated text result in Chat Completions.
pub(super) fn push_chat_tool_images(out: &mut Vec<Value>, message: &Message) {
    out.extend(
        message
            .attachments()
            .filter_map(chat_image_part)
            .map(|part| json!({"role":"user","content":[part]})),
    );
}

fn chat_image_part(image: &Attachment) -> Option<Value> {
    image_location(image).map(|url| json!({"type":"image_url","image_url":{"url":url}}))
}

/// Projects an already validated image to a hosted or inline data URL.
pub(super) fn image_location(image: &Attachment) -> Option<Cow<'_, str>> {
    match image {
        Attachment::Inline { mime_type, data } => {
            Some(Cow::Owned(format!("data:{mime_type};base64,{data}")))
        }
        Attachment::Url { url, .. } => Some(Cow::Borrowed(url)),
        Attachment::File { .. } => None,
    }
}
