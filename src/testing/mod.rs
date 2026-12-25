//! Deterministic application tests with strictly ordered expectations.
mod engine;
pub use engine::{MockCall, ModelMock, ModelMockBuilder};
mod external;
mod image;
pub use external::Reply;
pub use image::{ImageClient, ImageScript, JobScript};
