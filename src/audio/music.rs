//! Model-bound music generation.

use super::generation::{AudioData, AudioFormat, AudioInput};
pub use super::translator::MusicTranslator;
use crate::ModelError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Immutable native defaults for a music client.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct MusicOptions {
    pub(crate) translator: crate::registry::translation::Selection<MusicRequest>,
    /// Object-shaped provider defaults.
    pub provider_config: Option<Value>,
}
impl MusicOptions {
    /// Moves the native defaults and selected input mapping into a custom music backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<dyn crate::registry::Translator<MusicRequest>>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Constructs a model-bound client without submitting generation.
    pub async fn create(self, model_url: &str) -> Result<MusicClient, ModelError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .music_with(model_url, self)
            .await
    }
    /// Sets native provider defaults.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}
/// Specifies how the bound music model must interpret a duration in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MusicDuration {
    /// Uses the timing semantics declared by the selected model.
    ModelDefaultSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
    /// Request a track length using a native generation control.
    TargetSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
    /// Set a native upper bound. The generated track can end earlier.
    MaxSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
    /// Express timing as a direction in the prompt, with no enforced length.
    PromptHintSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
}

impl MusicDuration {
    /// Returns the requested seconds, independent of the timing contract.
    pub fn seconds(self) -> f64 {
        match self {
            Self::ModelDefaultSeconds(s)
            | Self::TargetSeconds(s)
            | Self::MaxSeconds(s)
            | Self::PromptHintSeconds(s) => s,
        }
    }
}

fn serialize_seconds<S: serde::Serializer>(
    seconds: &f64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if !seconds.is_finite() {
        return Err(serde::ser::Error::custom("music duration must be finite"));
    }
    serializer.serialize_f64(*seconds)
}

/// Per-request music controls. Omitted controls defer to native options or model defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MusicSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration: Option<MusicDuration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    instrumental: Option<Instrumental>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<AudioFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    count: Option<u32>,
}

/// Distinguishes a guaranteed control from direction passed through the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "value", rename_all = "snake_case")]
enum Instrumental {
    Required(bool),
    Hint(bool),
}

impl MusicSettings {
    /// Replaces the timing requirement. Seconds must be positive, finite and supported by the model.
    pub fn with_duration(mut self, duration: MusicDuration) -> Self {
        self.duration = Some(duration);
        self
    }
    /// Returns the requested timing contract.
    pub fn duration(&self) -> Option<MusicDuration> {
        self.duration
    }
    /// Requires instrumental generation when true. False permits vocals.
    pub fn with_instrumental(mut self, instrumental: bool) -> Self {
        self.instrumental = Some(Instrumental::Required(instrumental));
        self
    }
    /// Returns the instrumental requirement, including an explicit permission to use vocals.
    pub fn instrumental(self) -> Option<bool> {
        self.instrumental.map(|value| match value {
            Instrumental::Required(value) | Instrumental::Hint(value) => value,
        })
    }

    pub(crate) fn instrumental_requirement(&self) -> Option<bool> {
        match self.instrumental {
            Some(Instrumental::Required(value)) => Some(value),
            _ => None,
        }
    }

    /// Expresses a preference that a provider may pass through its prompt.
    pub fn with_instrumental_hint(mut self, instrumental: bool) -> Self {
        self.instrumental = Some(Instrumental::Hint(instrumental));
        self
    }
    /// Requests a supported output audio encoding.
    pub fn with_format(mut self, format: AudioFormat) -> Self {
        self.format = Some(format);
        self
    }
    /// Returns the requested output encoding.
    pub fn format(&self) -> Option<AudioFormat> {
        self.format
    }
    /// Requests a positive count of generated tracks.
    pub fn with_count(mut self, count: u32) -> Self {
        self.count = Some(count);
        self
    }
    /// Returns the requested track count.
    pub fn count(&self) -> Option<u32> {
        self.count
    }
    /// Returns whether this preset leaves all controls unset.
    pub fn is_empty(&self) -> bool {
        self.duration.is_none()
            && self.instrumental.is_none()
            && self.format.is_none()
            && self.count.is_none()
    }
}

/// Caller-owned musical brief, portable controls and native overrides.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MusicRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    /// Nonblank description.
    pub prompt: String,
    #[serde(default, skip_serializing_if = "AudioInput::is_text")]
    input: AudioInput,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    references: Vec<AudioData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lyrics: Option<String>,
    /// Object-shaped native request overrides.
    pub provider_config: Option<Value>,
    #[serde(default, skip_serializing_if = "MusicSettings::is_empty")]
    settings: MusicSettings,
}
impl MusicRequest {
    /// Creates a request with all optional controls unset.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            webhook_url: None,
            input: AudioInput::default(),
            references: Vec::new(),
            lyrics: None,
            provider_config: None,
            settings: MusicSettings::default(),
        }
    }
    /// Selects the primary recording or prompt-driven generation.
    pub fn with_input(mut self, input: AudioInput) -> Self {
        self.input = input;
        self
    }
    /// Borrows the primary input.
    pub fn input(&self) -> &AudioInput {
        &self.input
    }
    /// Appends supplemental audio guidance in caller order.
    pub fn with_reference(mut self, audio: AudioData) -> Self {
        self.references.push(audio);
        self
    }
    /// Borrows the ordered guidance recordings.
    pub fn references(&self) -> &[AudioData] {
        &self.references
    }
    /// Supplies exact lyrics, including line breaks and section markers.
    pub fn with_lyrics(mut self, lyrics: impl Into<String>) -> Self {
        self.lyrics = Some(lyrics.into());
        self
    }
    /// Borrows the exact supplied lyrics.
    pub fn lyrics(&self) -> Option<&str> {
        self.lyrics.as_deref()
    }
    /// Replaces this request’s portable controls.
    pub fn with_settings(mut self, settings: MusicSettings) -> Self {
        self.settings = settings;
        self
    }
    /// Borrows the portable controls.
    pub fn settings(&self) -> &MusicSettings {
        &self.settings
    }

    /// Rejects malformed portable controls before backend dispatch.
    pub(crate) fn validate_settings(&self) -> Result<(), ModelError> {
        if self.settings.count() == Some(0) {
            return Err(ModelError::new(
                crate::ErrorKind::Validation,
                "music output count must be positive",
            ));
        }
        if let Some(lyrics) = self.lyrics()
            && (lyrics.trim().is_empty() || self.settings.instrumental() == Some(true))
        {
            return Err(ModelError::new(
                crate::ErrorKind::Validation,
                "lyrics must be nonblank and cannot accompany instrumental-only generation",
            ));
        }
        if self
            .settings
            .duration
            .is_some_and(|d| !d.seconds().is_finite() || d.seconds() <= 0.0)
        {
            return Err(ModelError::new(
                crate::ErrorKind::Validation,
                "music duration must be positive and finite",
            ));
        }
        Ok(())
    }
    /// Sets duration in seconds.
    pub fn with_duration_seconds(self, value: f64) -> Self {
        self.with_duration(MusicDuration::ModelDefaultSeconds(value))
    }

    /// Sets the requested duration and its semantics.
    pub fn with_duration(mut self, duration: MusicDuration) -> Self {
        self.settings = self.settings.with_duration(duration);
        self
    }

    /// Requests a specific number of tracks.
    pub fn with_count(mut self, count: u32) -> Self {
        self.settings = self.settings.with_count(count);
        self
    }

    /// Requests an audio encoding.
    pub fn with_format(mut self, format: AudioFormat) -> Self {
        self.settings = self.settings.with_format(format);
        self
    }

    /// Requests instrumental or vocal output.
    pub fn with_instrumental(mut self, value: bool) -> Self {
        self.settings = self.settings.with_instrumental(value);
        self
    }
    /// Expresses an instrumental preference even on a prompt-only route.
    pub fn with_instrumental_hint(mut self, value: bool) -> Self {
        self.settings = self.settings.with_instrumental_hint(value);
        self
    }

    /// Borrows the music prompt.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }
    /// Borrows native request overrides.
    pub fn provider_config(&self) -> Option<&Value> {
        self.provider_config.as_ref()
    }
    /// Sets native request overrides.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
    /// Requests a completion callback. Submission validates the URL and backend support.
    pub fn with_webhook_url(mut self, value: impl Into<String>) -> Self {
        self.webhook_url = Some(value.into());
        self
    }
}
#[path = "music_client.rs"]
mod client;
pub use client::{MusicBackend, MusicClient};

#[cfg(test)]
#[path = "tests/music.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/music_contract.rs"]
mod contract_tests;

crate::core::debug::private_debug!(MusicRequest, MusicOptions);
