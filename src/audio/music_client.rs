use super::*;
use crate::audio::generation::AudioResponse;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait MusicBackend: Send + Sync {
    /// Checks model compatibility locally. Custom backends opt into portable controls here.
    fn validate(&self, request: &MusicRequest) -> Result<(), ModelError> {
        if !request.settings().is_empty() || request.lyrics().is_some() {
            return Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this music backend",
            ));
        }
        request.input().validate_prompt_only(request.references())
    }
    /// Whether submissions honor the request's completion webhook URL. Opt in only when supported.
    fn supports_webhook_url(&self) -> bool {
        false
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &MusicRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, ModelError>> + Send;

    /// Whether submit accepts caller-supplied HTTP headers.
    fn supports_submit_headers(&self) -> bool {
        false
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<AudioResponse>, ModelError>> + Send {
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
pub struct MusicClient {
    inner: Box<dyn ErasedMusicBackend>,
}

/// Check callback support, duration and conflicting controls before backend validation.
fn validate_request<B: MusicBackend>(
    backend: &B,
    request: &MusicRequest,
) -> Result<(), ModelError> {
    if let Some(url) = &request.webhook_url {
        crate::jobs::check_webhook_url(url, MusicBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    MusicBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: MusicClient, backend: MusicBackend, erased: ErasedMusicBackend,
    request: MusicRequest, submitted: Submission<AudioResponse>, output: AudioResponse,
    operation: crate::JobOperation::Music { count: None },
    check: check_submission, check_poll: check_poll,
    /// Checks the bound model, portable controls and callback locally. Submission enforces the same checks.
    validate: validate_request,
}

/// Checks the result or preserves the required count for a later poll.
fn check_submission(
    request: &MusicRequest,
    result: &Submission<AudioResponse>,
) -> Result<(), ModelError> {
    if let Submission::Complete(output) = result {
        output.check_output(request.settings().count(), "music generation")?;
    } else if let Submission::Queued(receipt) = result
        && let crate::JobOperation::Music { count } = receipt.operation()
        && *count != request.settings().count()
    {
        return Err(ModelError::new(
            crate::ErrorKind::AcceptanceUnknown,
            "music acknowledgement does not preserve the requested track count",
        )
        .with_job_receipt(receipt.clone()));
    }
    Ok(())
}

/// Applies the output count retained when the job was acknowledged.
fn check_poll(receipt: &JobReceipt, status: &JobStatus<AudioResponse>) -> Result<(), ModelError> {
    if let (crate::JobOperation::Music { count }, JobStatus::Succeeded(audio)) =
        (receipt.operation(), status)
    {
        audio.check_output(*count, "music generation")?;
    }
    Ok(())
}
