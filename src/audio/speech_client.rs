use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait SpeechBackend: Send + Sync {
    /// Checks a model's local synthesis contract. Custom backends opt into portable settings here.
    fn validate(&self, request: &SpeechRequest) -> Result<(), ModelError> {
        if !request.settings().is_empty()
            || matches!(request.input(), SpeechInput::SpeechToSpeech { .. })
        {
            return Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings or supplied speech are unsupported by this speech backend",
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
        request: &SpeechRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<SpeechResponse>, ModelError>> + Send;

    /// Whether submit accepts caller-supplied HTTP headers.
    fn supports_submit_headers(&self) -> bool {
        false
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<SpeechResponse>, ModelError>> + Send {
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
pub struct SpeechClient {
    inner: Box<dyn ErasedSpeechBackend>,
}

/// Check callback support and portable settings before consulting the selected backend.
fn validate_request<B: SpeechBackend>(
    backend: &B,
    request: &SpeechRequest,
) -> Result<(), ModelError> {
    if let Some(url) = request.webhook_url() {
        crate::jobs::check_webhook_url(url, SpeechBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    SpeechBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: SpeechClient, backend: SpeechBackend, erased: ErasedSpeechBackend,
    request: SpeechRequest, submitted: Submission<SpeechResponse>, output: SpeechResponse,
    operation: crate::JobOperation::Speech,
    check: check_submission, check_poll: check_poll,
    /// Checks the bound model and request locally. Submission applies the same checks before dispatch.
    validate: validate_request,
}

/// A successful speech response carries nonempty bytes and a usable audio media type.
fn check_output(response: &SpeechResponse) -> Result<(), ModelError> {
    // Native speech encodings can describe raw samples with MIME parameters.
    let mime = response
        .mime_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim();
    crate::core::media::inline_bytes(mime, std::borrow::Cow::Borrowed(&response.data), "audio/")
        .map(drop)
        .map_err(|error| {
            crate::core::media::output_error(
                error,
                response,
                response.raw_metadata.as_ref(),
                "speech generation",
            )
        })
}

fn check_submission(
    _: &SpeechRequest,
    result: &Submission<SpeechResponse>,
) -> Result<(), ModelError> {
    if let Submission::Complete(response) = result {
        check_output(response)?;
    }
    Ok(())
}

fn check_poll(_: &JobReceipt, status: &JobStatus<SpeechResponse>) -> Result<(), ModelError> {
    if let JobStatus::Succeeded(response) = status {
        check_output(response)?;
    }
    Ok(())
}
