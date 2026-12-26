//! The only dynamic boundary for borrowed vision requests.

use crate::ModelError;
use std::future::Future;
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
/// A vision client owns exactly one backend and boxes the future only at dispatch.
macro_rules! vision_client {
    ($options:ident, $method:ident, $client:ident, $erased:ident,
     $request:ident, $output:ty, $description:literal $(, $score:ident)?) => {
        #[doc = concat!("Construction settings for ", $description, ". ONNX requires a local model file.")]
        #[derive(Debug, Clone, Default)]
        pub struct $options {
            pub(crate) model_file: Option<std::path::PathBuf>,
        }
        impl $options {
            /// Selects a local model. The builder does no file I/O.
            pub fn with_model_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
                self.model_file = Some(path.into());
                self
            }

            /// Borrows the selected path for an application factory.
            pub fn model_file(&self) -> Option<&std::path::Path> {
                self.model_file.as_deref()
            }

            /// Opens a built-in client. Missing or incompatible weights fail before inference.
            pub async fn create(self, url: &str) -> Result<$client, crate::ModelError> {
                crate::registry::ProviderRegistry::with_builtin_transports().$method(url, self).await
            }
        }

        #[doc = concat!("Reusable ", $description, " client. The backend outlives its registry.")]
        pub struct $client {
            inner: Box<dyn $erased>,
        }
        impl $client {
            /// Takes ownership of a backend or mock without opening a model.
            pub fn from_backend<B>(backend: B) -> Self
            where
                B: for<'a> crate::vision::ExecuteLocal<$request<'a>> + Send + 'static,
            {
                Self { inner: Box::new(backend) }
            }

            /// Executes one borrowed request. Invalid input and inference errors are returned directly.
            pub async fn execute(&self, request: $request<'_>) -> Result<$output, crate::ModelError> {
                $(crate::vision::diagnostic::validate_score(request.$score(), $description)?;)?
                self.inner.execute(request).await
            }
        }

        impl crate::vision::ExecuteLocal<$request<'_>> for $client {
            async fn execute(&self, request: $request<'_>) -> Result<$output, crate::ModelError> {
                self.execute(request).await
            }
        }

        trait $erased: Send + Sync {
            fn execute<'a>(&'a self, request: $request<'a>) -> super::client::VisionFuture<'a, $output>;
        }
        impl<B> $erased for B
        where
            B: for<'a> crate::vision::ExecuteLocal<$request<'a>> + Send,
        {
            fn execute<'a>(&'a self, request: $request<'a>) -> super::client::VisionFuture<'a, $output> {
                Box::pin(crate::vision::ExecuteLocal::execute(self, request))
            }
        }
    };
}

pub(super) use vision_client;
pub(super) type VisionFuture<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<T, crate::ModelError>> + Send + 'a>>;
