use super::api::{ModelError, TokenUsage, ToolCall};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

mod storage;

/// A binary or URL attachment that can accompany a message.
/// Attachments are carried through the history layer and translated into
/// provider-specific wire formats by each LLM adapter.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Attachment {
    /// Inline binary data (e.g. a screenshot).
    /// `data` must be base64-encoded.
    Inline {
        /// Media MIME type.
        mime_type: String,
        /// Standard base64-encoded bytes.
        data: String,
    },
    /// File path that should be materialized by the caller before dispatch.
    File {
        /// Media MIME type.
        mime_type: String,
        /// Caller-owned path, requiring materialization before provider dispatch.
        path: String,
    },
    /// Reference to a publicly accessible URL.
    Url {
        /// Media MIME type.
        mime_type: String,
        /// Provider-accessible URL.
        url: String,
    },
}

/// Role of a message in provider-facing history.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Role {
    /// System-level instructions prepended before user history.
    System,
    /// Human turn.
    User,
    /// Model turn.
    Assistant,
    /// Assistant turn that carries tool calls.
    /// The enclosing [`Message`] keeps any accompanying text in its message parts.
    AssistantToolCalls {
        /// Calls emitted in this assistant turn.
        calls: Vec<ToolCall>,
    },
    /// Tool result fed back to the model.
    /// `call_id` must match the originating [`ToolCall`].
    Tool {
        /// Identifier of the originating tool call.
        call_id: String,
    },
}

/// An item in a message's ordered prompt. Attachment support depends on the provider and role.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
#[non_exhaustive]
pub enum MessagePart {
    /// Text at this position in the message.
    Text(String),
    /// Inline media or a reference to media at this position.
    Attachment(Attachment),
}

impl MessagePart {
    /// Creates a text part.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Creates a media part from bytes, encoded as base64 for transport.
    pub fn inline(mime_type: impl Into<String>, bytes: impl AsRef<[u8]>) -> Self {
        Self::Attachment(Attachment::Inline {
            mime_type: mime_type.into(),
            data: base64::engine::general_purpose::STANDARD.encode(bytes),
        })
    }

    /// Creates a media part with a URL supported by the selected provider.
    pub fn url(mime_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Attachment(Attachment::Url {
            mime_type: mime_type.into(),
            url: url.into(),
        })
    }
}

/// One history message with an ordered sequence of text and attachments.
/// File paths must be resolved by the caller before provider dispatch.
#[derive(Clone)]
#[non_exhaustive]
pub struct Message {
    /// Opaque caller-owned identity preserved in storage and excluded from provider requests.
    pub key: Option<String>,
    /// Role that produced this message.
    pub role: Role,
    parts: Vec<MessagePart>,
    /// Provider-reported token usage.
    pub usage: Option<TokenUsage>,
}

impl Message {
    /// Constructs a text message for the given role.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self::from_parts(role, [MessagePart::text(content)])
    }

    /// Takes ownership of the parts in caller-supplied order.
    /// Built-in providers validate the role, ordering and attachments before dispatch.
    pub fn from_parts(role: Role, parts: impl IntoIterator<Item = MessagePart>) -> Self {
        Self {
            key: None,
            role,
            parts: parts.into_iter().collect(),
            usage: None,
        }
    }

    /// Borrows the parts in prompt order.
    pub fn parts(&self) -> &[MessagePart] {
        &self.parts
    }

    /// Sets or replaces the application key without changing provider-visible content.
    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.key = Some(key.into());
        self
    }

    /// Creates a user-role message with the given text.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// Creates an assistant-role message with the given text.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    /// Creates a tool result whose call ID matches the originating tool call.
    pub fn tool_output(call_id: String, content: impl Into<String>) -> Self {
        Self::new(Role::Tool { call_id }, content)
    }

    /// Creates a text message by encoding the value as JSON, or returns the encoding error.
    pub fn from_json(role: Role, value: &impl Serialize) -> Result<Self, ModelError> {
        let text = serde_json::to_string(value)
            .map_err(|cause| ModelError::from_native_error(crate::ErrorKind::Serialize, &cause))?;
        Ok(Self::new(role, text))
    }

    /// Attaches provider-reported token usage.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Appends an attachment after the existing parts.
    pub fn with_attachment(mut self, attachment: Attachment) -> Self {
        self.parts.push(MessagePart::Attachment(attachment));
        self
    }

    /// Appends inline media after the existing parts.
    pub fn with_inline(mut self, mime_type: impl Into<String>, bytes: impl AsRef<[u8]>) -> Self {
        self.parts.push(MessagePart::inline(mime_type, bytes));
        self
    }

    /// Appends a caller-owned path for storage. Resolve it before sending the message.
    pub fn with_file(self, mime_type: impl Into<String>, path: impl Into<String>) -> Self {
        self.with_attachment(Attachment::File {
            mime_type: mime_type.into(),
            path: path.into(),
        })
    }

    /// Appends a media URL after the existing parts.
    pub fn with_url(mut self, mime_type: impl Into<String>, url: impl Into<String>) -> Self {
        self.parts.push(MessagePart::url(mime_type, url));
        self
    }

    /// Projects text for wire roles that carry a string and encode attachments separately.
    pub(crate) fn text_content(&self) -> Cow<'_, str> {
        let mut text = self.parts.iter().filter_map(|part| match part {
            MessagePart::Text(text) => Some(text.as_str()),
            MessagePart::Attachment(_) => None,
        });
        let first = text.next().unwrap_or_default();
        let Some(second) = text.next() else {
            return Cow::Borrowed(first);
        };
        let mut combined = String::from(first);
        combined.push_str(second);
        for chunk in text {
            combined.push_str(chunk);
        }
        Cow::Owned(combined)
    }

    /// Borrows attachments in order for roles whose wire shape separates them from text.
    pub(crate) fn attachments(&self) -> impl Iterator<Item = &Attachment> {
        self.parts.iter().filter_map(|part| match part {
            MessagePart::Attachment(attachment) => Some(attachment),
            MessagePart::Text(_) => None,
        })
    }
}
