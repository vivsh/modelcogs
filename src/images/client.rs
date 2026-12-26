use super::api::*;
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus, ModelError, Submission};
use ::http::HeaderMap;
use std::{future::Future, pin::Pin};

/// Adapter contract with borrowing, Send futures.
pub trait ImageBackend: Send + Sync {
    /// Checks request requirements without I/O. The total reference count can include pending
    /// artifacts during planning. Implementations must opt in to each portable control.
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), ModelError> {
        if !request.settings().is_empty() || reference_count != 0 || request.masked_edit().is_some()
        {
            return Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this image backend does not support the requested portable image controls",
            ));
        }
        Ok(())
    }
    /// Submits once. Direct backends return the completed result. Queued backends override
    /// this operation to return a receipt without waiting for completion.
    fn submit(
        &self,
        request: &ImageRequest,
        headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<ImageResponse>, ModelError>> + Send {
        async {
            self.generate_and_wait(request, headers)
                .await
                .map(Submission::Complete)
        }
    }

    /// Whether submit accepts caller-supplied HTTP headers.
    fn supports_submit_headers(&self) -> bool {
        self.supports_generate_and_wait_headers()
    }

    /// Checks one job. Queued backends must validate the binding before performing I/O.
    fn poll(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<ImageResponse>, ModelError>> + Send {
        async {
            Err(ModelError::new(
                ErrorKind::UnsupportedCapability,
                "direct image provider has no queued jobs",
            ))
        }
    }

    /// Whether poll accepts caller-supplied HTTP headers.
    fn supports_poll_headers(&self) -> bool {
        false
    }

    /// Generates once using the model-bound request; errors retain provider diagnostics.
    fn generate_and_wait(
        &self,
        request: &ImageRequest,
        _headers: &::http::HeaderMap,
    ) -> impl std::future::Future<Output = Result<ImageResponse, ModelError>> + Send;

    /// Whether generate_and_wait accepts caller-supplied HTTP headers.
    fn supports_generate_and_wait_headers(&self) -> bool {
        false
    }
}

type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedImageBackend: Send + Sync {
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<ImageResponse>, ModelError>>;
    fn submit<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<ImageResponse>, ModelError>>;
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), ModelError>;
    fn generate_and_wait<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<ImageResponse, ModelError>>;
}
impl<B: ImageBackend> ErasedImageBackend for B {
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<ImageResponse>, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                ImageBackend::supports_poll_headers(self)
            })?;
            ImageBackend::poll(self, receipt, &headers).await
        })
    }
    fn submit<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<ImageResponse>, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                ImageBackend::supports_submit_headers(self)
            })?;
            ImageBackend::submit(self, request, &headers).await
        })
    }
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), ModelError> {
        ImageBackend::validate_plan(self, request, reference_count)
    }
    fn generate_and_wait<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<ImageResponse, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                ImageBackend::supports_generate_and_wait_headers(self)
            })?;
            ImageBackend::generate_and_wait(self, request, &headers).await
        })
    }
}
/// Owned model-bound capability handle; share explicitly using `Arc`.
pub struct ImageClient {
    inner: Box<dyn ErasedImageBackend>,
}
impl ImageClient {
    /// Checks portable controls and reference syntax locally. Generation runs this automatically.
    pub fn validate(&self, request: &ImageRequest) -> Result<(), ModelError> {
        self.validate_plan(request, request.references().len())
    }

    /// Checks known controls and the expected total references before all artifacts exist.
    /// Only supplied reference values can be checked. Provider acceptance still depends on the service.
    pub fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), ModelError> {
        use crate::ErrorKind::Validation;
        if reference_count < request.references().len() {
            return Err(ModelError::new(
                Validation,
                "planned reference count is below supplied count",
            ));
        }
        request.validate_settings()?;
        self.inner.validate_plan(request, reference_count)?;
        if let Some((source, mask)) = request.masked_edit() {
            source.validate_reference()?;
            mask.validate_reference()?;
        }
        for reference in request.references() {
            reference.validate_reference()?;
        }
        Ok(())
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
    pub fn from_backend<B: ImageBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once and returns either an immediate result or a receipt to save before polling.
    /// Reconcile uncertain acceptance before attempting another submission.
    pub async fn submit(
        &self,
        request: &ImageRequest,
    ) -> Result<Submission<ImageResponse>, ModelError> {
        self.submit_image(request, None).await
    }

    /// Validates before dispatch and applies output checks immediately for direct backends.
    async fn submit_image(
        &self,
        request: &ImageRequest,
        headers: Option<&HeaderMap>,
    ) -> Result<Submission<ImageResponse>, ModelError> {
        self.validate(request)?;
        match self.inner.submit(request, headers).await? {
            Submission::Complete(output) => {
                Ok(Submission::Complete(output.checked(request.settings())?))
            }
            Submission::Queued(receipt) => {
                let expected = JobOperation::Image {
                    count: request.settings().count(),
                    format: request.settings().format(),
                };
                receipt
                    .check(&expected)
                    .map_err(crate::jobs::submit_error)?;
                if receipt.operation() != &expected {
                    return Err(ModelError::new(
                        ErrorKind::AcceptanceUnknown,
                        "image acknowledgement does not preserve the requested output controls",
                    )
                    .with_job_receipt(receipt));
                }
                Ok(Submission::Queued(receipt))
            }
        }
    }

    /// Reads one status with the original model, API origin and account. A failed read leaves
    /// the receipt reusable. Direct providers do not support polling.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, ModelError> {
        self.poll_image(receipt, None).await
    }

    /// Rejects invalid output checks before dispatch and verifies completed results after restore.
    async fn poll_image(
        &self,
        receipt: &JobReceipt,
        headers: Option<&HeaderMap>,
    ) -> Result<JobStatus<ImageResponse>, ModelError> {
        let JobOperation::Image { count, format } = receipt.operation else {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "expected an image job receipt",
            ));
        };
        receipt.check(&JobOperation::Image { count, format })?;
        self.inner
            .poll(receipt, headers)
            .await?
            .finish(|output| async move { output.checked_output(count, format) })
            .await
    }

    /// Generates and waits for the result. Use [`Self::submit`] to persist a queued job first.
    pub async fn generate_and_wait(
        &self,
        request: &ImageRequest,
    ) -> Result<ImageResponse, ModelError> {
        self.generate(request, None).await
    }

    /// Checks requested count and any available inline MIME types after a single dispatch.
    async fn generate(
        &self,
        request: &ImageRequest,
        headers: Option<&HeaderMap>,
    ) -> Result<ImageResponse, ModelError> {
        self.validate(request)?;
        let response = self.inner.generate_and_wait(request, headers).await?;
        response.checked(request.settings())
    }
}
impl<'a> crate::ProviderCall<'a, ImageClient> {
    /// Applies these headers only to the submission. Save any returned receipt before polling.
    pub async fn submit(
        self,
        request: &ImageRequest,
    ) -> Result<Submission<ImageResponse>, ModelError> {
        self.client
            .submit_image(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }

    /// Applies these headers only to this status read. Poll failures leave the receipt reusable.
    pub async fn poll(self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, ModelError> {
        self.client
            .poll_image(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }

    /// Consumes this handle and applies its headers only to the selected `generate_and_wait` request.
    pub async fn generate_and_wait(
        self,
        request: &ImageRequest,
    ) -> Result<ImageResponse, ModelError> {
        self.client
            .generate(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl ImageBackend for ImageClient {
    fn supports_poll_headers(&self) -> bool {
        true
    }

    async fn poll(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<ImageResponse>, ModelError> {
        if headers.is_empty() {
            ImageClient::poll(self, receipt).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .poll(receipt)
                .await
        }
    }

    fn supports_submit_headers(&self) -> bool {
        true
    }

    async fn submit(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<ImageResponse>, ModelError> {
        if headers.is_empty() {
            ImageClient::submit(self, request).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .submit(request)
                .await
        }
    }

    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), ModelError> {
        ImageClient::validate_plan(self, request, reference_count)
    }
    fn supports_generate_and_wait_headers(&self) -> bool {
        true
    }

    async fn generate_and_wait(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<ImageResponse, ModelError> {
        if headers.is_empty() {
            ImageClient::generate_and_wait(self, request).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .generate_and_wait(request)
                .await
        }
    }
}
