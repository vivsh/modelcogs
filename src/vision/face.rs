//! Borrowed inference requests and reusable detector.
use super::{ImageInput, Rect};
use crate::ModelError;
use std::{future::Future, path::PathBuf};
pub(crate) mod private {
    pub trait Sealed {}
}

/// An operation whose result is determined by its request type.
pub trait LocalRequest: private::Sealed + Send {
    /// Value returned after successful validation and execution.
    type Output: Send;
}
/// Typed execution boundary for clients and consumer-owned mocks.
pub trait ExecuteLocal<R: LocalRequest>: Sync {
    /// Runs one operation to completion or returns its diagnostic.
    fn execute(&self, request: R) -> impl Future<Output = Result<R::Output, ModelError>> + Send;
}
/// Detects faces in a still image borrowed through execution.
#[derive(Debug, Clone, Copy)]
pub struct DetectFaces<'a> {
    input: ImageInput<'a>,
    min_score: Option<f32>,
}

impl<'a> DetectFaces<'a> {
    /// Uses a local still-image path or encoded PNG, JPEG, or WebP bytes.
    pub fn new(input: impl Into<ImageInput<'a>>) -> Self {
        Self {
            input: input.into(),
            min_score: None,
        }
    }

    /// Overrides the detector's score threshold. Execution rejects values outside zero through one.
    pub fn with_min_score(mut self, score: f32) -> Self {
        self.min_score = Some(score);
        self
    }

    /// Returns the borrowed image source.
    pub fn input(&self) -> ImageInput<'a> {
        self.input
    }

    /// Returns the explicit score threshold when set.
    pub fn min_score(&self) -> Option<f32> {
        self.min_score
    }
}

/// A face rectangle in original encoded image pixels and its detector confidence.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DetectedFace {
    /// Bounds clipped to the input raster.
    pub bounds: Rect,
    /// Detector-specific confidence from zero through one.
    pub score: f32,
}

impl DetectedFace {
    /// Constructs a detection from source bounds and a confidence score.
    pub fn new(bounds: Rect, score: f32) -> Self {
        Self { bounds, score }
    }
}

impl private::Sealed for DetectFaces<'_> {}
impl LocalRequest for DetectFaces<'_> {
    type Output = Vec<DetectedFace>;
}

/// Reusable detector owning one backend, including its compiled model.
pub struct FaceDetector {
    inner: Box<dyn ErasedFaces>,
}
impl FaceDetector {
    /// Loads and verifies the human face model from a local file.
    pub async fn human(path: impl Into<PathBuf>) -> Result<Self, ModelError> {
        super::onnx::open(path.into(), super::onnx::ModelKind::Human).await
    }
    /// Loads and verifies the anime face model from a local file.
    pub async fn anime(path: impl Into<PathBuf>) -> Result<Self, ModelError> {
        super::onnx::open(path.into(), super::onnx::ModelKind::Anime).await
    }
    /// Injects a backend without opening model files.
    pub fn from_backend<B: for<'a> ExecuteLocal<DetectFaces<'a>> + Send + 'static>(
        backend: B,
    ) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Executes a borrowed image request on this detector.
    pub async fn execute(&self, request: DetectFaces<'_>) -> Result<Vec<DetectedFace>, ModelError> {
        self.inner.detect(request).await
    }
}
impl ExecuteLocal<DetectFaces<'_>> for FaceDetector {
    async fn execute(&self, request: DetectFaces<'_>) -> Result<Vec<DetectedFace>, ModelError> {
        self.execute(request).await
    }
}
type Detection<'a> =
    std::pin::Pin<Box<dyn Future<Output = Result<Vec<DetectedFace>, ModelError>> + Send + 'a>>;
trait ErasedFaces: Send + Sync {
    fn detect<'a>(&'a self, request: DetectFaces<'a>) -> Detection<'a>;
}
impl<B: for<'a> ExecuteLocal<DetectFaces<'a>> + Send> ErasedFaces for B {
    fn detect<'a>(&'a self, request: DetectFaces<'a>) -> Detection<'a> {
        Box::pin(self.execute(request))
    }
}
