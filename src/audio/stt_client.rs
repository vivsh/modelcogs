use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait TranscriptionBackend: Send + Sync {
    /// Checks a model's local transcription contract. Custom backends opt into portable settings here.
    fn validate(&self, request: &TranscriptionRequest) -> Result<(), ModelError> {
        if !request.settings().is_empty() {
            return Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this transcription backend",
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
        request: &TranscriptionRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<TranscriptionResponse>, ModelError>> + Send;

    /// Whether submit accepts caller-supplied HTTP headers.
    fn supports_submit_headers(&self) -> bool {
        false
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<TranscriptionResponse>, ModelError>> + Send {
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
}

/// Owned model-bound capability handle.
pub struct TranscriptionClient {
    inner: Box<dyn ErasedSttBackend>,
}

/// Check callback support and language syntax before consulting the selected backend.
fn validate_request<B: TranscriptionBackend>(
    backend: &B,
    request: &TranscriptionRequest,
) -> Result<(), ModelError> {
    if let Some(url) = request.webhook_url.as_deref() {
        crate::jobs::check_webhook_url(url, TranscriptionBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    TranscriptionBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: TranscriptionClient, backend: TranscriptionBackend, erased: ErasedSttBackend,
    request: TranscriptionRequest, submitted: Submission<TranscriptionResponse>, output: TranscriptionResponse,
    operation: crate::JobOperation::Transcription,
    /// Checks portable settings and webhook compatibility locally. Submission enforces these checks automatically.
    validate: validate_request,
}
