use crate::{ErrorKind, ModelError};
use std::io;
/// Point of failure during local inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalStage {
    /// Loading or validating model and image data.
    Validation,
    /// Preparing input pixels or tensors.
    Preprocessing,
    /// Running the model or interpreting its output.
    Inference,
}
/// Machine-readable cause of a local failure.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LocalIssue {
    /// Invalid model or request.
    InvalidRequest,
    /// OS error kind and native code.
    Io(io::ErrorKind, Option<i32>),
    /// Inference failed.
    ModelInference,
    /// Input decoding failed.
    InvalidMedia,
    /// Input exceeded resource bounds.
    OutputLimit,
}
/// Evidence retained on the model error.
#[derive(Clone, Debug)]
pub struct VisionDiagnostic {
    /// Operation stage.
    pub stage: LocalStage,
    /// Failure classification.
    pub issue: LocalIssue,
    /// Original input index.
    pub input_index: Option<usize>,
}
impl VisionDiagnostic {
    pub(crate) fn new(stage: LocalStage, issue: LocalIssue) -> Self {
        Self {
            stage,
            issue,
            input_index: None,
        }
    }
    pub(crate) fn error(self, op: &'static str, message: impl Into<String>) -> ModelError {
        let kind = match self.issue {
            LocalIssue::InvalidRequest => ErrorKind::Validation,
            LocalIssue::Io(..) => ErrorKind::Other,
            LocalIssue::OutputLimit => ErrorKind::OutputLimitReached,
            _ => ErrorKind::InvalidResponse,
        };
        ModelError::new(kind, message).with_vision(op, self)
    }
}
pub(crate) fn invalid(op: &'static str, reason: &str) -> ModelError {
    VisionDiagnostic::new(LocalStage::Validation, LocalIssue::InvalidRequest).error(op, reason)
}
pub(crate) fn io_error(op: &'static str, stage: LocalStage, e: io::Error) -> ModelError {
    VisionDiagnostic::new(stage, LocalIssue::Io(e.kind(), e.raw_os_error()))
        .error(op, format!("{stage:?} I/O failed: {e}"))
}

/// Applies the same confidence bound before running any local backend.
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
pub(super) fn validate_score(
    score: Option<f32>,
    operation: &'static str,
) -> Result<(), ModelError> {
    if score.is_some_and(|score| !(0.0..=1.0).contains(&score)) {
        return Err(invalid(
            operation,
            "confidence must be between zero and one",
        ));
    }
    Ok(())
}
