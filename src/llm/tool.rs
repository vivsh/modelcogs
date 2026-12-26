use serde_json::Value;

/// Tool metadata exposed to an LLM.
#[derive(Clone)]
#[non_exhaustive]
pub struct ToolDefinition {
    /// Registered tool name as seen by the model.
    pub name: String,
    /// Human-readable description of what the tool does.
    pub description: String,
    /// JSON Schema describing the tool input.
    pub parameters: Value,
}

impl ToolDefinition {
    /// Constructs required values; optional controls start unset.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

crate::core::debug::private_debug!(ToolDefinition);
