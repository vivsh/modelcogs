use super::*;
use crate::ModelError;
use crate::{JobOperation, JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VideoBackend: Send + Sync {
    /// Checks the input role and portable settings without I/O. Custom backends opt into portable controls here.
    fn validate(&self, request: &VideoRequest) -> Result<(), ModelError> {
        if !request.settings().is_empty()
            || !request.references().is_empty()
            || matches!(
                request.input(),
                VideoInput::VideoToVideo { .. } | VideoInput::SpeechToVideo { .. }
            )
        {
            return Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this video backend has no portable settings or media role contract",
            ));
        }
        Ok(())
    }

    /// Whether submissions honor the request's completion webhook URL. Opt in only when supported.
    fn supports_webhook_url(&self) -> bool {
        false
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &VideoRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobReceipt, ModelError>> + Send;

    /// Whether submit accepts caller-supplied HTTP headers.
    fn supports_submit_headers(&self) -> bool {
        false
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<VideoResponse>, ModelError>> + Send;

    /// Whether poll accepts caller-supplied HTTP headers.
    fn supports_poll_headers(&self) -> bool {
        false
    }
    /// Authenticates and decodes a provider callback.
    fn parse_webhook(
        &self,
        _headers: &::http::HeaderMap,
        _body: &[u8],
    ) -> impl Future<Output = Result<VideoEvent, ModelError>> + Send {
        async {
            Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "video webhooks are unsupported",
            ))
        }
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVideoBackend: Send + Sync {
    fn validate(&self, request: &VideoRequest) -> Result<(), ModelError>;
    fn supports_webhook_url(&self) -> bool;
    fn submit<'a>(
        &'a self,
        request: &'a VideoRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobReceipt, ModelError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VideoResponse>, ModelError>>;
    fn parse_webhook<'a>(
        &'a self,
        headers: &'a ::http::HeaderMap,
        body: &'a [u8],
    ) -> ErasedFuture<'a, Result<VideoEvent, ModelError>>;
}
impl<B: VideoBackend> ErasedVideoBackend for B {
    fn validate(&self, request: &VideoRequest) -> Result<(), ModelError> {
        if let Some(url) = request.webhook_url() {
            crate::jobs::check_webhook_url(url, VideoBackend::supports_webhook_url(self))?;
        }
        request.validate_settings()?;
        VideoBackend::validate(self, request)
    }

    fn supports_webhook_url(&self) -> bool {
        VideoBackend::supports_webhook_url(self)
    }
    fn submit<'a>(
        &'a self,
        request: &'a VideoRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobReceipt, ModelError>> {
        if let Err(error) = ErasedVideoBackend::validate(self, request) {
            return Box::pin(async move { Err(error) });
        }
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                VideoBackend::supports_submit_headers(self)
            })?;
            VideoBackend::submit(self, request, &headers).await
        })
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VideoResponse>, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                VideoBackend::supports_poll_headers(self)
            })?;
            VideoBackend::poll(self, receipt, &headers).await
        })
    }
    fn parse_webhook<'a>(
        &'a self,
        headers: &'a ::http::HeaderMap,
        body: &'a [u8],
    ) -> ErasedFuture<'a, Result<VideoEvent, ModelError>> {
        Box::pin(VideoBackend::parse_webhook(self, headers, body))
    }
}
/// Owned model-bound capability handle.
pub struct VideoClient {
    inner: Box<dyn ErasedVideoBackend>,
}
impl VideoClient {
    /// Checks portable controls, input roles and callback support locally. Media is encoded at submission.
    pub fn validate(&self, request: &VideoRequest) -> Result<(), ModelError> {
        self.inner.validate(request)
    }

    /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
    pub fn with_provider_header(
        &self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<crate::ProviderCall<'_, Self>, ModelError> {
        crate::ProviderCall::new(self).with_provider_header(name, value)
    }

    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: VideoBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(
        &self,
        request: &VideoRequest,
    ) -> Result<Submission<VideoResponse>, ModelError> {
        self.submit_queued(request, None)
            .await
            .map(Submission::Queued)
    }

    async fn submit_queued(
        &self,
        request: &VideoRequest,
        headers: Option<&::http::HeaderMap>,
    ) -> Result<JobReceipt, ModelError> {
        let receipt = self.inner.submit(request, headers).await?;
        receipt
            .check(&JobOperation::Video)
            .map_err(crate::jobs::submit_error)?;
        Ok(receipt)
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, ModelError> {
        self.poll_video(receipt, None).await
    }

    async fn poll_video(
        &self,
        receipt: &JobReceipt,
        headers: Option<&::http::HeaderMap>,
    ) -> Result<JobStatus<VideoResponse>, ModelError> {
        receipt.check(&JobOperation::Video)?;
        self.inner
            .poll(receipt, headers)
            .await?
            .finish(|output| async move { output.checked() })
            .await
    }
    /// Authenticates and decodes a provider callback.
    pub async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, ModelError> {
        self.inner.parse_webhook(headers, body).await
    }
}
impl<'a> crate::ProviderCall<'a, VideoClient> {
    /// Consumes this handle and applies its headers only to the selected `submit` request.
    pub async fn submit(
        self,
        request: &VideoRequest,
    ) -> Result<Submission<VideoResponse>, ModelError> {
        self.client
            .submit_queued(request, Some(&self.headers))
            .await
            .map(Submission::Queued)
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `poll` request.
    pub async fn poll(self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, ModelError> {
        self.client
            .poll_video(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }
}
impl VideoBackend for VideoClient {
    fn validate(&self, request: &VideoRequest) -> Result<(), ModelError> {
        VideoClient::validate(self, request)
    }
    fn supports_webhook_url(&self) -> bool {
        self.inner.supports_webhook_url()
    }
    fn supports_submit_headers(&self) -> bool {
        true
    }

    async fn submit(
        &self,
        request: &VideoRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, ModelError> {
        if headers.is_empty() {
            self.submit_queued(request, None).await
        } else {
            let call = crate::ProviderCall::from_headers(self, headers)?;
            self.submit_queued(request, Some(&call.headers))
                .await
                .map_err(|error| crate::provider_call::sanitize(error, &call.headers))
        }
    }
    fn supports_poll_headers(&self) -> bool {
        true
    }

    async fn poll(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, ModelError> {
        if headers.is_empty() {
            VideoClient::poll(self, receipt).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .poll(receipt)
                .await
        }
    }

    async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, ModelError> {
        VideoClient::parse_webhook(self, headers, body).await
    }
}
