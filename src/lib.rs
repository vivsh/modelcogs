//! Provider-agnostic AI APIs for Rust.
//!
//! ModelCogs exposes capability-focused modules for LLM calls, embeddings, images,
//! video, and audio. Provider-specific adapters are selected through model URLs and
//! kept behind stable capability traits.

//! Compile-time examples of the intended pre-SemVer extension boundary.
//!
//! Extensible requests must use constructors rather than external literals:
//! ```compile_fail
//! let request = modelcogs::embeddings::EmbedRequest {
//!     input: vec!["hello".into()], ..Default::default()
//! };
//! ```
//! Extensible identities require a fallback match arm:
//! ```compile_fail
//! fn classify(provider: modelcogs::Provider) {
//!     match provider {
//!         modelcogs::Provider::Gemini | modelcogs::Provider::Ollama | modelcogs::Provider::OpenAi |
//!         modelcogs::Provider::OpenRouter | modelcogs::Provider::Fal | modelcogs::Provider::Anthropic |
//!         modelcogs::Provider::WaveSpeed | modelcogs::Provider::Krea | modelcogs::Provider::Replicate |
//!         modelcogs::Provider::ElevenLabs | modelcogs::Provider::FastEmbed | modelcogs::Provider::Onnx | modelcogs::Provider::External(_) => ()
//!     }
//! }
//! ```
//! Closed token provenance remains exhaustively matchable:
//! ```
//! fn estimated(source: modelcogs::llm::TokenCountSource) -> bool {
//!     match source {
//!         modelcogs::llm::TokenCountSource::Estimated => true,
//!         modelcogs::llm::TokenCountSource::ProviderReported => false,
//!     }
//! }
//! let count = modelcogs::llm::TokenCount { input_tokens: 1, source: modelcogs::llm::TokenCountSource::Estimated };
//! assert!(estimated(count.source));
//! ```

/// Speech synthesis, transcription and caller-owned voices.
pub mod audio;
pub mod catalog;
/// Shared errors, locators, provider identity and token usage.
pub mod core;
/// Explicit provisioning for checksum-pinned ModelCogs packages.
#[cfg(feature = "downloads")]
pub mod downloads;
pub mod embeddings;
/// fal-specific APIs for handling provider callbacks.
pub mod fal {
    pub use crate::providers::fal::verify_webhook;
}
/// WaveSpeed-specific media utilities.
pub mod wavespeed {
    pub use crate::providers::queued_media::upload::upload;
}
pub mod images;
pub mod llm;
pub mod local_models;
mod providers;
pub mod registry;
#[cfg(feature = "downloads")]
mod staging;
/// Scripted backends for application orchestration tests.
#[cfg(feature = "testing")]
pub mod testing;
pub mod video;
/// Local face and object detection, pose estimation, and object tracking.
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
pub mod vision;

pub use core::{
    ErrorBody, ErrorKind, GenerationMetadata, ModelError, ModelUrl, Provider, ProviderCost,
    TokenUsage,
};

pub mod jobs;
pub use jobs::{JobOperation, JobReceipt, JobStatus, Submission};

#[cfg(test)]
use crate as modelcogs;
#[cfg(test)]
#[path = "tests/media_jobs.rs"]
mod media_jobs;

mod provider_call;
pub use provider_call::ProviderCall;
