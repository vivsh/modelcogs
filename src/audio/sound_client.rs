use super::*;
use crate::audio::generation::AudioResponse;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait SoundBackend: Send + Sync {
    /// Checks model compatibility locally. Custom backends opt into portable controls here.
    fn validate(&self, request: &SoundRequest) -> Result<(), ModelError> {
        if !request.settings().is_empty() {
            return Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this sound backend",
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
        request: &SoundRequest,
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
pub struct SoundClient {
    inner: Box<dyn ErasedSoundBackend>,
}

/// Check callback support and portable sound controls before the backend validates the request.
fn validate_request<B: SoundBackend>(
    backend: &B,
    request: &SoundRequest,
) -> Result<(), ModelError> {
    if let Some(url) = &request.webhook_url {
        crate::jobs::check_webhook_url(url, SoundBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    SoundBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: SoundClient, backend: SoundBackend, erased: ErasedSoundBackend,
    request: SoundRequest, submitted: Submission<AudioResponse>, output: AudioResponse,
    operation: crate::JobOperation::Sound,
    check: check_submission, check_poll: check_poll,
    /// Checks the bound model, portable controls and callback locally. Submission enforces the same checks.
    validate: validate_request,
}

fn check_submission(
    _: &SoundRequest,
    result: &Submission<AudioResponse>,
) -> Result<(), ModelError> {
    if let Submission::Complete(audio) = result {
        audio.check_output(None, "sound generation")?;
    }
    Ok(())
}

fn check_poll(_: &JobReceipt, status: &JobStatus<AudioResponse>) -> Result<(), ModelError> {
    if let JobStatus::Succeeded(audio) = status {
        audio.check_output(None, "sound generation")?;
    }
    Ok(())
}
