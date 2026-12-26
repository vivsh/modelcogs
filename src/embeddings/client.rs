use super::{EmbeddingRequest, EmbeddingResponse};
use crate::ModelError;
use http::HeaderMap;
use std::{future::Future, pin::Pin};

/// Implement dense embeddings without runtime erasure or procedural macros.
pub trait EmbeddingBackend: Send + Sync {
    /// Indicates whether one-use HTTP headers can accompany an embedding request.
    fn supports_embed_headers(&self) -> bool {
        false
    }

    /// Returns one vector per input. An empty map represents an ordinary call.
    fn embed(
        &self,
        request: &EmbeddingRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<EmbeddingResponse, ModelError>> + Send;
}
trait ErasedEmbeddingBackend: Send + Sync {
    fn supports_embed_headers(&self) -> bool;
    fn embed<'a>(
        &'a self,
        request: &'a EmbeddingRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> Pin<Box<dyn Future<Output = Result<EmbeddingResponse, ModelError>> + Send + 'a>>;
}
impl<B: EmbeddingBackend> ErasedEmbeddingBackend for B {
    fn supports_embed_headers(&self) -> bool {
        EmbeddingBackend::supports_embed_headers(self)
    }

    fn embed<'a>(
        &'a self,
        request: &'a EmbeddingRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> Pin<Box<dyn Future<Output = Result<EmbeddingResponse, ModelError>> + Send + 'a>> {
        Box::pin(async move {
            if headers.is_some() && !EmbeddingBackend::supports_embed_headers(self) {
                return Err(crate::provider_call::unsupported());
            }
            super::contract::validate(request)?;
            crate::registry::prepare::native(request.provider_config())?;
            let empty = HeaderMap::new();
            let result = EmbeddingBackend::embed(self, request, headers.unwrap_or(&empty)).await?;
            super::contract::check_response(request, &result)?;
            Ok(result)
        })
    }
}
/// An owned model-bound embedding backend, with private runtime erasure.
pub struct EmbeddingClient {
    inner: Box<dyn ErasedEmbeddingBackend>,
}
impl EmbeddingClient {
    /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
    pub fn with_provider_header(
        &self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<crate::ProviderCall<'_, Self>, ModelError> {
        crate::ProviderCall::new(self).with_provider_header(name, value)
    }

    /// Wraps an initialized backend without I/O or additional state.
    pub fn from_backend<B: EmbeddingBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Embeds a homogeneous ordered batch.
    pub async fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, ModelError> {
        self.inner.embed(request, None).await
    }
}
impl<'a> crate::ProviderCall<'a, EmbeddingClient> {
    /// Consumes this handle and applies its headers only to the selected `embed` request.
    pub async fn embed(self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, ModelError> {
        self.client
            .inner
            .embed(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl EmbeddingBackend for EmbeddingClient {
    fn supports_embed_headers(&self) -> bool {
        self.inner.supports_embed_headers()
    }

    async fn embed(
        &self,
        request: &EmbeddingRequest,
        headers: &HeaderMap,
    ) -> Result<EmbeddingResponse, ModelError> {
        if headers.is_empty() {
            EmbeddingClient::embed(self, request).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .embed(request)
                .await
        }
    }
}
