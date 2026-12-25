//! CPU face detection in encoded image pixel coordinates.
mod codec;
mod diagnostic;
mod face;
mod geometry;
mod onnx;

pub use diagnostic::{LocalIssue, LocalStage, VisionDiagnostic};
pub use face::{DetectFaces, DetectedFace, ExecuteLocal, FaceDetector, LocalRequest};
pub use geometry::{ImageInput, Rect};
