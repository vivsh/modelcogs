use super::*;
use crate::{JobOperation, JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VoiceDesignBackend: Send + Sync {
    /// Checks provider-specific design constraints without performing I/O.
    fn validate(&self, _request: &VoiceDesignRequest) -> Result<(), ModelError> {
        Ok(())
    }
    /// Whether submissions honor the request's completion webhook URL. Opt in only when supported.
    fn supports_webhook_url(&self) -> bool {
        false
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &VoiceDesignRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<VoiceDesignResponse>, ModelError>> + Send;

    /// Whether submit accepts caller-supplied HTTP headers.
    fn supports_submit_headers(&self) -> bool {
        false
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<VoiceDesignResponse>, ModelError>> + Send {
        async {
            Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "direct provider has no queued jobs",
            ))
        }
    }

    /// Whether poll accepts caller-supplied HTTP headers.
    fn supports_poll_headers(&self) -> bool {
        false
    }
    /// Explicitly registers a preview with providers that support registration.
    fn register_voice(
        &self,
        _preview: &VoicePreview,
        _name: &str,
        _provider_config: Option<&Value>,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Voice, ModelError>> + Send {
        async {
            Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "native voice registration is unsupported",
            ))
        }
    }

    /// Whether register_voice accepts caller-supplied HTTP headers.
    fn supports_register_voice_headers(&self) -> bool {
        false
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVoiceDesignBackend: Send + Sync {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), ModelError>;
    fn supports_webhook_url(&self) -> bool;
    fn submit<'a>(
        &'a self,
        request: &'a VoiceDesignRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<VoiceDesignResponse>, ModelError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VoiceDesignResponse>, ModelError>>;
    fn register_voice<'a>(
        &'a self,
        preview: &'a VoicePreview,
        name: &'a str,
        provider_config: Option<&'a Value>,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Voice, ModelError>>;
}
impl<B: VoiceDesignBackend> ErasedVoiceDesignBackend for B {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), ModelError> {
        if let Some(url) = &request.webhook_url {
            crate::jobs::check_webhook_url(url, VoiceDesignBackend::supports_webhook_url(self))?;
        }
        VoiceDesignBackend::validate(self, request)
    }
    fn supports_webhook_url(&self) -> bool {
        VoiceDesignBackend::supports_webhook_url(self)
    }
    fn submit<'a>(
        &'a self,
        request: &'a VoiceDesignRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<VoiceDesignResponse>, ModelError>> {
        if let Err(error) = ErasedVoiceDesignBackend::validate(self, request) {
            return Box::pin(async move { Err(error) });
        }
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                VoiceDesignBackend::supports_submit_headers(self)
            })?;
            let outcome = VoiceDesignBackend::submit(self, request, &headers).await?;
            if let Submission::Complete(response) = &outcome {
                check_previews(response)?;
            }
            if let Submission::Queued(receipt) = &outcome {
                receipt
                    .check(&JobOperation::VoiceDesign { transcript: None })
                    .map_err(crate::jobs::submit_error)?;
            }
            Ok(outcome)
        })
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VoiceDesignResponse>, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                VoiceDesignBackend::supports_poll_headers(self)
            })?;
            receipt.check(&JobOperation::VoiceDesign { transcript: None })?;
            let status = VoiceDesignBackend::poll(self, receipt, &headers).await?;
            if let JobStatus::Succeeded(response) = &status {
                check_previews(response)?;
            }
            Ok(status)
        })
    }
    fn register_voice<'a>(
        &'a self,
        preview: &'a VoicePreview,
        name: &'a str,
        provider_config: Option<&'a Value>,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Voice, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                VoiceDesignBackend::supports_register_voice_headers(self)
            })?;
            VoiceDesignBackend::register_voice(self, preview, name, provider_config, &headers).await
        })
    }
}
/// Owned model-bound capability handle.
pub struct VoiceDesignClient {
    inner: Box<dyn ErasedVoiceDesignBackend>,
}
impl VoiceDesignClient {
    /// Checks the model's request and callback requirements locally. Submission performs the same checks.
    pub fn validate(&self, request: &VoiceDesignRequest) -> Result<(), ModelError> {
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
    pub fn from_backend<B: VoiceDesignBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, ModelError> {
        self.inner.submit(request, None).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> Result<JobStatus<VoiceDesignResponse>, ModelError> {
        self.inner.poll(receipt, None).await
    }
    /// Explicitly registers a preview with providers that support registration.
    pub async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
    ) -> Result<Voice, ModelError> {
        self.inner
            .register_voice(preview, name, provider_config, None)
            .await
    }
}
impl<'a> crate::ProviderCall<'a, VoiceDesignClient> {
    /// Consumes this handle and applies its headers only to the selected `submit` request.
    pub async fn submit(
        self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, ModelError> {
        self.client
            .inner
            .submit(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `poll` request.
    pub async fn poll(
        self,
        receipt: &JobReceipt,
    ) -> Result<JobStatus<VoiceDesignResponse>, ModelError> {
        self.client
            .inner
            .poll(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `register_voice` request.
    pub async fn register_voice(
        self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
    ) -> Result<Voice, ModelError> {
        self.client
            .inner
            .register_voice(preview, name, provider_config, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl VoiceDesignBackend for VoiceDesignClient {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), ModelError> {
        VoiceDesignClient::validate(self, request)
    }

    fn supports_webhook_url(&self) -> bool {
        self.inner.supports_webhook_url()
    }
    fn supports_submit_headers(&self) -> bool {
        true
    }

    async fn submit(
        &self,
        request: &VoiceDesignRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<VoiceDesignResponse>, ModelError> {
        if headers.is_empty() {
            VoiceDesignClient::submit(self, request).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .submit(request)
                .await
        }
    }
    fn supports_poll_headers(&self) -> bool {
        true
    }

    async fn poll(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VoiceDesignResponse>, ModelError> {
        if headers.is_empty() {
            VoiceDesignClient::poll(self, receipt).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .poll(receipt)
                .await
        }
    }
    fn supports_register_voice_headers(&self) -> bool {
        true
    }

    async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
        headers: &::http::HeaderMap,
    ) -> Result<Voice, ModelError> {
        if headers.is_empty() {
            VoiceDesignClient::register_voice(self, preview, name, provider_config).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .register_voice(preview, name, provider_config)
                .await
        }
    }
}

/// Requires usable previews for both a direct result and a recovered job.
fn check_previews(response: &VoiceDesignResponse) -> Result<(), ModelError> {
    use crate::core::media;
    let checked = if response.previews.is_empty() {
        Err(ModelError::new(
            crate::ErrorKind::InvalidResponse,
            "voice preview result is empty",
        ))
    } else {
        response
            .previews
            .iter()
            .try_for_each(|preview| media::audio(preview.sample.audio(), true).map(drop))
    };
    checked.map_err(|error| {
        media::output_error(
            error,
            response,
            response.raw_metadata.as_ref(),
            "voice design",
        )
    })
}
