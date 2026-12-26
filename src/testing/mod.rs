//! Feature-gated, deterministic backend scripts for application workflow tests.
mod external;
mod fixture;
mod job;
mod operation;
mod remote;
mod reply;
mod scenario;
mod script;
pub use fixture::Fixture;
pub use job::JobScript;
pub use reply::{Reply, ScriptedStream};
pub use scenario::{MockCall, ModelMock};
pub use script::*;

#[cfg(any(
    feature = "local-pose",
    feature = "local-face-detection",
    feature = "local-object-detection"
))]
mod local;
#[cfg(any(
    feature = "local-pose",
    feature = "local-face-detection",
    feature = "local-object-detection"
))]
pub use local::*;
