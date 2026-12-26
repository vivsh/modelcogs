//! Typed vision operations for the scripted provider registry.
use super::remote::Bound;
use super::{
    ModelMockBuilder, Reply,
    operation::Operation,
    script::{Input, Key},
};
use crate::{ModelError, vision::*};
/// Borrowed local operations, for predicates that need to inspect requests.
#[non_exhaustive]
pub enum LocalCall<'a> {
    /// Detect faces in a still image.
    #[cfg(feature = "local-face-detection")]
    DetectFaces(&'a crate::vision::DetectFaces<'a>),
    /// Estimate head pose.
    #[cfg(feature = "local-pose")]
    EstimateHeadPose(&'a crate::vision::EstimateHeadPose<'a>),
    /// Detect body poses.
    #[cfg(feature = "local-pose")]
    DetectBodyPoses(&'a crate::vision::DetectBodyPoses<'a>),
    /// Detect objects in an encoded image or decoded frame.
    #[cfg(feature = "local-object-detection")]
    DetectObjects(&'a crate::vision::DetectObjects<'a>),
}

impl<T: Send + 'static> Reply<(), T> {
    /// Checks a borrowed local operation without retaining inputs or destinations.
    pub fn matching_local(
        self,
        description: impl Into<String>,
        check: impl for<'a> Fn(&LocalCall<'a>) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.matching_invocation(description, move |invocation| match &invocation.input {
            Input::Local(request) => check(request),
            _ => false,
        })
    }
}
macro_rules! vision_operation {
    ($selector:ident, $open:ident, $operation:ident, $script:ident, $options:ty, $request:ident, $output:ty) => {
        #[doc = concat!("Model-specific ", stringify!($selector), " expectations.")]
        pub struct $script {
            builder: ModelMockBuilder,
            key: Key,
        }
        impl ModelMockBuilder {
            #[doc = concat!("Selects the model for ", stringify!($selector), ".")]
            pub fn $selector(mut self, model: &str) -> $script {
                let target = match super::script::target(model) {
                    Ok(value) => value,
                    Err(error) => {
                        self.errors.push(error.to_string());
                        String::new()
                    }
                };
                $script {
                    builder: self,
                    key: Key::new(target, Operation::$operation),
                }
            }
        }
        impl $script {
            /// Expects a client construction using the resolved vision options.
            pub fn open(self, reply: impl Into<Reply<$options, ()>>) -> ModelMockBuilder {
                self.builder.expect(
                    Key::new(self.key.target, Operation::$open),
                    |input| {
                        if let Input::Open(options) = input {
                            (*options as &dyn std::any::Any).downcast_ref::<$options>()
                        } else {
                            None
                        }
                    },
                    reply,
                )
            }
            /// Expects one local inference.
            pub fn execute(self, reply: impl Into<Reply<(), $output>>) -> ModelMockBuilder {
                self.builder.expect(self.key, |_| None, reply)
            }
        }
        impl ExecuteLocal<$request<'_>> for Bound {
            async fn execute(&self, request: $request<'_>) -> Result<$output, ModelError> {
                self.scenario
                    .run_async(
                        &Key::new(self.target(), Operation::$operation),
                        &self.invocation(Input::Local(&LocalCall::$request(&request)), None),
                    )
                    .await
            }
        }
    };
}
#[cfg(feature = "local-face-detection")]
vision_operation!(
    face_detection,
    FaceDetectionOpen,
    FaceDetectionExecute,
    FaceScript,
    FaceDetectionOptions,
    DetectFaces,
    Vec<DetectedFace>
);
#[cfg(feature = "local-pose")]
vision_operation!(
    head_pose,
    HeadPoseOpen,
    HeadPoseExecute,
    HeadPoseScript,
    HeadPoseOptions,
    EstimateHeadPose,
    HeadPose
);
#[cfg(feature = "local-pose")]
vision_operation!(
    body_pose,
    BodyPoseOpen,
    BodyPoseExecute,
    BodyPoseScript,
    BodyPoseOptions,
    DetectBodyPoses,
    Vec<BodyPose>
);
#[cfg(feature = "local-object-detection")]
vision_operation!(
    object_detection,
    ObjectDetectionOpen,
    ObjectDetectionExecute,
    ObjectDetectionScript,
    ObjectDetectionOptions,
    DetectObjects,
    Vec<ObjectDetection>
);
