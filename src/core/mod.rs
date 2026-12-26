pub(crate) mod debug;
pub(crate) mod error;
mod generation;
pub(crate) mod media;
pub(crate) use generation::HttpGeneration;
pub use generation::{GenerationMetadata, ProviderCost};
mod provider;
pub(crate) use provider::builtin;
/// Model locators and explicit language-model URL controls.
pub mod url;
mod usage;

pub use error::{ErrorBody, ErrorKind, ModelError};
pub use provider::Provider;
pub use url::{CacheControl, ModelUrl, ThinkingLevel};
pub use usage::TokenUsage;
