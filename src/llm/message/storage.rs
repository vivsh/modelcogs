use super::*;
use serde::ser::SerializeStruct;
use serde::{Deserializer, Serializer};

#[derive(Deserialize)]
struct StoredMessage {
    key: Option<String>,
    role: Role,
    usage: Option<TokenUsage>,
    #[serde(default, deserialize_with = "present")]
    parts: Option<Vec<MessagePart>>,
    #[serde(default, deserialize_with = "present")]
    content: Option<String>,
    #[serde(default, deserialize_with = "present")]
    attachments: Option<Vec<Attachment>>,
}

/// Distinguishes an omitted storage field from one explicitly set to null.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl<'de> Deserialize<'de> for Message {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let stored = StoredMessage::deserialize(deserializer)?;
        let parts = match (stored.parts, stored.content, stored.attachments) {
            (Some(parts), None, None) => parts,
            (None, Some(content), attachments) => {
                let attachments = attachments.unwrap_or_default();
                let mut parts = Vec::with_capacity(1 + attachments.len());
                if matches!(stored.role, Role::User) {
                    parts.extend(attachments.into_iter().map(MessagePart::Attachment));
                    parts.push(MessagePart::Text(content));
                } else {
                    parts.push(MessagePart::Text(content));
                    parts.extend(attachments.into_iter().map(MessagePart::Attachment));
                }
                parts
            }
            _ => {
                return Err(serde::de::Error::custom(
                    "message requires either parts or legacy content with optional attachments",
                ));
            }
        };
        Ok(Self {
            key: stored.key,
            role: stored.role,
            parts,
            usage: stored.usage,
        })
    }
}

impl Serialize for Message {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let legacy = legacy_body(self);
        let mut state = serializer.serialize_struct(
            "Message",
            2 + usize::from(self.key.is_some())
                + usize::from(self.usage.is_some())
                + usize::from(legacy.is_some_and(|(_, attachments)| !attachments.is_empty())),
        )?;
        if let Some(key) = &self.key {
            state.serialize_field("key", key)?;
        }
        state.serialize_field("role", &self.role)?;
        if let Some((text, attachments)) = legacy {
            state.serialize_field("content", text)?;
            if !attachments.is_empty() {
                state.serialize_field("attachments", &LegacyAttachments(attachments))?;
            }
        } else {
            state.serialize_field("parts", &self.parts)?;
        }
        if let Some(usage) = &self.usage {
            state.serialize_field("usage", usage)?;
        }
        state.end()
    }
}

/// Keeps the old wire shape whenever reading it back yields the exact same parts.
fn legacy_body(message: &Message) -> Option<(&str, &[MessagePart])> {
    let (text, attachments) = if matches!(message.role, Role::User) {
        message.parts.split_last()?
    } else {
        message.parts.split_first()?
    };
    let MessagePart::Text(text) = text else {
        return None;
    };
    attachments
        .iter()
        .all(|part| matches!(part, MessagePart::Attachment(_)))
        .then_some((text, attachments))
}

struct LegacyAttachments<'a>(&'a [MessagePart]);

impl Serialize for LegacyAttachments<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().filter_map(|part| match part {
            MessagePart::Attachment(attachment) => Some(attachment),
            MessagePart::Text(_) => None,
        }))
    }
}
