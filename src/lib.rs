//! Model requests, recoverable image job receipts and optional local inference.
mod error;
mod generation;
/// Image request and result types.
pub mod images;
/// Saved job correlation and polling outcomes.
pub mod jobs;
mod provider;
mod redact;
mod usage;
#[cfg(feature = "local-face-detection")]
pub mod vision;
pub use error::{ErrorBody, ErrorKind, ModelError};
pub use generation::ProviderCost;
pub use jobs::{JobOperation, JobReceipt, JobStatus, Submission};
pub use provider::Provider;
pub use usage::TokenUsage;

#[cfg(feature = "testing")]
/// Client creation for the scripted image workflow.
pub mod registry;
#[cfg(feature = "testing")]
pub mod testing;
