use crate::{ErrorKind, ModelError};
use std::io;
/// Point of failure during local inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalStage {
    /// Loading or validating model and image data.
    Validation,
    /// Preparing input tensors or executing a model.
    Render,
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
    pub(super) fn new(stage: LocalStage, issue: LocalIssue) -> Self {
        Self {
            stage,
            issue,
            input_index: None,
        }
    }
    pub(super) fn error(self, op: &'static str, message: impl Into<String>) -> ModelError {
        let kind = match self.issue {
            LocalIssue::InvalidRequest => ErrorKind::Validation,
            LocalIssue::Io(..) => ErrorKind::Other,
            LocalIssue::OutputLimit => ErrorKind::OutputLimitReached,
            _ => ErrorKind::InvalidResponse,
        };
        ModelError::new(kind, message).with_vision(op, self)
    }
}
pub(super) fn invalid(op: &'static str, reason: &str) -> ModelError {
    VisionDiagnostic::new(LocalStage::Validation, LocalIssue::InvalidRequest).error(op, reason)
}
pub(super) fn io_error(op: &'static str, stage: LocalStage, e: io::Error) -> ModelError {
    VisionDiagnostic::new(stage, LocalIssue::Io(e.kind(), e.raw_os_error()))
        .error(op, format!("{stage:?} I/O failed: {e}"))
}
