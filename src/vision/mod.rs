pub(crate) mod codec;
pub(crate) mod diagnostic;
pub(crate) mod geometry;
pub use client::{ExecuteLocal, LocalRequest};
pub use diagnostic::{LocalIssue, LocalStage, VisionDiagnostic};
pub use geometry::{ImageInput, Rect};
#[cfg(feature = "local-pose")]
mod body_pose;
mod client;
#[cfg(feature = "local-face-detection")]
mod face;
#[cfg(feature = "local-pose")]
mod head_pose;
#[cfg(feature = "local-object-detection")]
mod object_assignment;
#[cfg(feature = "local-object-detection")]
mod object_detection;
#[cfg(feature = "local-object-detection")]
mod object_tracking;

#[cfg(feature = "local-pose")]
pub(crate) use body_pose::JOINTS;
#[cfg(feature = "local-pose")]
pub use body_pose::{
    BodyJoint, BodyKeypoint, BodyPose, BodyPoseDetector, BodyPoseOptions, DetectBodyPoses,
};
#[cfg(feature = "local-face-detection")]
pub use face::{DetectFaces, DetectedFace, FaceDetectionOptions, FaceDetector};
#[cfg(feature = "local-pose")]
pub use head_pose::{EstimateHeadPose, HeadPose, HeadPoseEstimator, HeadPoseOptions};
#[cfg(feature = "local-object-detection")]
pub(crate) use object_detection::MAX_DETECTIONS;
#[cfg(feature = "local-object-detection")]
pub use object_detection::{
    DetectObjects, ObjectDetection, ObjectDetectionOptions, ObjectDetector, ObjectImage,
};
#[cfg(feature = "local-object-detection")]
pub use object_tracking::{ObjectTracker, TrackedObject};
