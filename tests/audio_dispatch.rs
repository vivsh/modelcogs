//! Public audio dispatch through injected backends, independent of the implementation macro.
#[path = "audio_dispatch/generation.rs"]
mod generation;

use http::HeaderMap;
use modelcogs::{
    ErrorBody, ErrorKind, JobOperation, JobReceipt, JobStatus, ModelError, Provider, Submission,
    audio::speech::{SpeechBackend, SpeechClient, SpeechRequest, SpeechResponse, SpeechSettings},
    audio::transcription::{
        TranscriptionBackend, TranscriptionClient, TranscriptionRequest, TranscriptionResponse,
        TranscriptionSettings,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

#[derive(Default)]
struct Calls {
    webhook: AtomicUsize,
    validate: AtomicUsize,
    submit: AtomicUsize,
    submit_headers: AtomicUsize,
    poll: AtomicUsize,
    poll_headers: AtomicUsize,
    executed: AtomicUsize,
}

struct Speech(Arc<Calls>);

fn fixture() -> (SpeechClient, Arc<Calls>) {
    let counts = Arc::new(Calls::default());
    (SpeechClient::from_backend(Speech(counts.clone())), counts)
}

fn receipt(id: &str) -> JobReceipt {
    JobReceipt::new(
        id.into(),
        Provider::External("studio".into()),
        "voice".into(),
        JobOperation::Speech,
    )
    .unwrap()
}

fn response(value: &str) -> SpeechResponse {
    SpeechResponse::new("audio/wav".into(), value.as_bytes().to_vec())
}

/// Inject an echo into the message, binary response and nested cause to exercise redaction.
fn echoed_error(value: &str) -> ModelError {
    let body = [b"\xffprefix ".as_slice(), value.as_bytes()].concat();
    ModelError::new(ErrorKind::Provider, format!("rejected {value}"))
        .with_http_status(422)
        .with_provider_code("invalid_input", &[])
        .with_request_id("job-7", &[])
        .with_body(ErrorBody::Complete(body), &[])
        .with_source(ModelError::new(
            ErrorKind::Validation,
            format!("cause {value}"),
        ))
}

impl SpeechBackend for Speech {
    fn supports_webhook_url(&self) -> bool {
        self.0.webhook.fetch_add(1, Relaxed);
        true
    }

    fn validate(&self, request: &SpeechRequest) -> Result<(), ModelError> {
        self.0.validate.fetch_add(1, Relaxed);
        if request.text_input().unwrap() == "reject" {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "backend rejected input",
            ));
        }
        Ok(())
    }

    // Count construction separately so creating and dropping the wrong future is observable.

    /// Yield with borrowed headers so overlapping submissions can detect a leaked value.
    fn supports_submit_headers(&self) -> bool {
        true
    }

    fn submit(
        &self,
        request: &SpeechRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<Submission<SpeechResponse>, ModelError>> + Send {
        if headers.is_empty() {
            self.0.submit.fetch_add(1, Relaxed);
        } else {
            self.0.submit_headers.fetch_add(1, Relaxed);
        }
        async move {
            if headers.is_empty() {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    Ok(Submission::Complete(response(
                        request.text_input().unwrap(),
                    )))
                }
            } else {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    tokio::task::yield_now().await;
                    assert!(headers["x-work"].is_sensitive());
                    let work = headers["x-work"].to_str().unwrap();
                    if request.text_input().unwrap() == "fail" {
                        return Err(echoed_error(work));
                    }
                    assert_eq!(work, request.text_input().unwrap());
                    Ok(Submission::Queued(receipt("job-7")))
                }
            }
        }
    }

    /// Provide a pending observation, a failed read or a confirmed failure without resubmitting.
    fn supports_poll_headers(&self) -> bool {
        true
    }

    fn poll(
        &self,
        job: &JobReceipt,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<SpeechResponse>, ModelError>> + Send {
        if headers.is_empty() {
            self.0.poll.fetch_add(1, Relaxed);
        } else {
            self.0.poll_headers.fetch_add(1, Relaxed);
        }
        async move {
            if headers.is_empty() {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    Ok(JobStatus::Succeeded(response(job.id())))
                }
            } else {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    let work = headers["x-work"].to_str().unwrap();
                    match job.id() {
                        "read-error" => Err(echoed_error(work)),
                        "failed" => Ok(JobStatus::Failed(echoed_error(work))),
                        _ => Ok(JobStatus::Queued {
                            queue_position: Some(4),
                            retry_after: Some(format!("wait {work}")),
                        }),
                    }
                }
            }
        }
    }
}

/// Dropped calls do nothing. Explicit validation and each selected submit validate independently.
#[tokio::test]
async fn plain_calls_are_lazy_and_dispatch_exactly_once() {
    let (client, calls) = fixture();
    let request = SpeechRequest::new("hello");
    let job = receipt("restored");
    drop(client.submit(&request));
    drop(
        client
            .with_provider_header("X-Work", "unused")
            .unwrap()
            .poll(&job),
    );
    assert_eq!(calls.validate.load(Relaxed), 0);
    client.validate(&request).unwrap();
    assert_eq!(calls.validate.load(Relaxed), 1);
    let Submission::Complete(result) = client.submit(&request).await.unwrap() else {
        panic!("expected direct speech");
    };
    assert_eq!(result.data, b"hello");
    let _ = SpeechBackend::submit(&client, &request, &::http::HeaderMap::new())
        .await
        .unwrap();
    let _ = SpeechBackend::poll(&client, &job, &::http::HeaderMap::new())
        .await
        .unwrap();
    assert_eq!(calls.webhook.load(Relaxed), 0);
    assert_eq!(calls.validate.load(Relaxed), 3);
    assert_eq!(calls.submit.load(Relaxed), 2);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
    assert_eq!(calls.poll.load(Relaxed), 1);
    assert_eq!(calls.poll_headers.load(Relaxed), 0);
    assert_eq!(calls.executed.load(Relaxed), 3);
}

/// Callback syntax takes precedence over settings, then backend validation runs last.
#[tokio::test]
async fn preflight_errors_never_construct_a_submission_future() {
    let (client, calls) = fixture();
    let request = SpeechRequest::new("reject");
    let bad_speed = request
        .clone()
        .with_settings(SpeechSettings::default().with_speed(0.0));
    let invalid = bad_speed.clone().with_webhook_url("http://invalid.example");
    let error = client.submit(&invalid).await.unwrap_err();
    assert!(error.message().contains("webhook_url"));
    let error = client
        .with_provider_header("X-Work", "private")
        .unwrap()
        .submit(&bad_speed)
        .await
        .unwrap_err();
    assert!(error.message().contains("speech speed"));
    assert_eq!(calls.validate.load(Relaxed), 0);
    let valid = request.with_webhook_url("https://callback.example/job");
    let error = SpeechBackend::submit(&client, &valid, &HeaderMap::new())
        .await
        .unwrap_err();
    assert_eq!(error.message(), "backend rejected input");
    assert_eq!(calls.webhook.load(Relaxed), 2);
    assert_eq!(calls.validate.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
}

/// One-use handles and trait hooks keep headers isolated. Polling a restored job skips preflight.
#[tokio::test]
async fn annotated_calls_are_isolated_and_receipts_survive_reopening() {
    let (client, calls) = fixture();
    let first = SpeechRequest::new("first");
    let second = SpeechRequest::new("second");
    let call = client.with_provider_header("X-Work", "first").unwrap();
    let mut headers = HeaderMap::new();
    headers.insert("x-work", "second".parse().unwrap());
    let (a, b) = tokio::join!(
        call.submit(&first),
        SpeechBackend::submit(&client, &second, &headers)
    );
    let Submission::Queued(job) = a.unwrap() else {
        panic!("expected a receipt")
    };
    assert!(matches!(b.unwrap(), Submission::Queued(_)));
    assert_eq!(calls.validate.load(Relaxed), 2);
    assert_eq!(calls.submit_headers.load(Relaxed), 2);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.executed.load(Relaxed), 2);
    let saved = serde_json::to_string(&job).unwrap();
    assert!(!saved.contains("first"));
    drop(client);

    let (restored, reads) = fixture();
    let job = serde_json::from_str(&saved).unwrap();
    let status = SpeechBackend::poll(&restored, &job, &headers)
        .await
        .unwrap();
    let JobStatus::Queued {
        queue_position,
        retry_after,
    } = status
    else {
        panic!("expected a pending observation");
    };
    assert_eq!(queue_position, Some(4));
    assert_eq!(retry_after.as_deref(), Some("wait [REDACTED]"));
    let JobStatus::Succeeded(result) = restored.poll(&job).await.unwrap() else {
        panic!("expected completed speech");
    };
    assert_eq!(result.data, b"job-7");
    assert_eq!(reads.validate.load(Relaxed), 0);
    assert_eq!(reads.submit.load(Relaxed), 0);
    assert_eq!(reads.submit_headers.load(Relaxed), 0);
    assert_eq!(reads.poll_headers.load(Relaxed), 1);
    assert_eq!(reads.poll.load(Relaxed), 1);
    assert_eq!(reads.executed.load(Relaxed), 2);
}

/// The two layers of failure stay distinct, with useful evidence and no echoed header secrets.
#[tokio::test]
async fn annotated_errors_and_failed_jobs_preserve_sanitized_evidence() {
    let (client, calls) = fixture();
    let call = || {
        client
            .with_provider_header("X-Work", "private-value")
            .unwrap()
    };
    let submission = call()
        .submit(&SpeechRequest::new("fail"))
        .await
        .unwrap_err();
    let read = call().poll(&receipt("read-error")).await.unwrap_err();
    let JobStatus::Failed(failure) = call().poll(&receipt("failed")).await.unwrap() else {
        panic!("expected a failed job");
    };
    for error in [submission, read, failure] {
        assert_eq!(error.kind(), ErrorKind::Provider);
        assert_eq!(error.http_status(), Some(422));
        assert_eq!(error.provider_code(), Some("invalid_input"));
        assert_eq!(error.request_id(), Some("job-7"));
        assert_eq!(error.message(), "rejected [REDACTED]");
        assert_eq!(error.source().unwrap().message(), "cause [REDACTED]");
        assert_eq!(
            error.response_body().unwrap().bytes(),
            b"\xffprefix [REDACTED]"
        );
    }
    assert_eq!(calls.submit_headers.load(Relaxed), 1);
    assert_eq!(calls.poll_headers.load(Relaxed), 2);
}

/// Both the builder and client-as-backend reject managed or repeated headers before dispatch.
#[tokio::test]
async fn invalid_headers_fail_before_validation_or_dispatch() {
    let (client, calls) = fixture();
    let request = SpeechRequest::new("hello");
    for name in ["Authorization", "x-work"] {
        let call = client.with_provider_header("X-Work", "first").unwrap();
        assert_eq!(
            call.with_provider_header(name, "second")
                .unwrap_err()
                .kind(),
            ErrorKind::Validation
        );
        let mut headers = HeaderMap::new();
        headers.insert("X-Work", "first".parse().unwrap());
        headers.append(name, "second".parse().unwrap());
        let error = SpeechBackend::submit(&client, &request, &headers)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        let error = SpeechBackend::poll(&client, &receipt("job"), &headers)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
    }
    assert_eq!(calls.validate.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
    assert_eq!(calls.poll_headers.load(Relaxed), 0);
}

/// Backends implementing only submit retain unsupported defaults without unannotated fallback.
#[tokio::test]
async fn minimal_backend_requires_explicit_opt_in() {
    struct Direct;
    impl SpeechBackend for Direct {
        async fn submit(
            &self,
            _: &SpeechRequest,
            _headers: &::http::HeaderMap,
        ) -> Result<Submission<SpeechResponse>, ModelError> {
            panic!("an unsupported operation must never reach plain submission")
        }
    }
    let client = SpeechClient::from_backend(Direct);
    let request = SpeechRequest::new("hello");
    let call = || client.with_provider_header("X-Work", "private").unwrap();
    let job = receipt("job");
    for error in [
        call().submit(&request).await.unwrap_err(),
        call().poll(&job).await.unwrap_err(),
        client.poll(&job).await.unwrap_err(),
        client
            .submit(
                &request
                    .clone()
                    .with_settings(SpeechSettings::default().with_speed(1.2)),
            )
            .await
            .unwrap_err(),
        client
            .submit(&request.with_webhook_url("https://callback.example"))
            .await
            .unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    }
}

fn transcription_fixture() -> (TranscriptionClient, Arc<Calls>) {
    let counts = Arc::new(Calls::default());
    (
        TranscriptionClient::from_backend(Speech(counts.clone())),
        counts,
    )
}

fn recording(language: &str) -> TranscriptionRequest {
    TranscriptionRequest::new(modelcogs::audio::generation::AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: b"recording".to_vec(),
    })
    .with_settings(TranscriptionSettings::default().with_language(language))
}

impl TranscriptionBackend for Speech {
    fn supports_webhook_url(&self) -> bool {
        self.0.webhook.fetch_add(1, Relaxed);
        true
    }

    /// Accept a syntactically valid language only when this model recognizes it.
    fn validate(&self, request: &TranscriptionRequest) -> Result<(), ModelError> {
        self.0.validate.fetch_add(1, Relaxed);
        if request.settings().language() != Some("hi") {
            return Err(ModelError::new(
                ErrorKind::UnsupportedCapability,
                "expected Hindi",
            ));
        }
        Ok(())
    }

    /// Capture a callback and headers only for the queued operation.
    fn supports_submit_headers(&self) -> bool {
        true
    }

    fn submit(
        &self,
        request: &TranscriptionRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<Submission<TranscriptionResponse>, ModelError>> + Send {
        if headers.is_empty() {
            self.0.submit.fetch_add(1, Relaxed);
        } else {
            self.0.submit_headers.fetch_add(1, Relaxed);
        }
        async move {
            if headers.is_empty() {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    assert_eq!(
                        request.audio().inline_bytes().unwrap().1.as_ref(),
                        b"recording"
                    );
                    let response = TranscriptionResponse::new(String::new()).with_raw_metadata(
                        serde_json::json!({"mime": request.audio().inline_bytes().unwrap().0}),
                    );
                    Ok(Submission::Complete(response))
                }
            } else {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    assert_eq!(
                        request.webhook_url.as_deref(),
                        Some("https://callback.example/stt")
                    );
                    assert_eq!(headers["x-work"], "submit-secret");
                    assert!(headers["x-work"].is_sensitive());
                    Ok(Submission::Queued(
                        JobReceipt::new(
                            "stt-1".into(),
                            Provider::External("studio".into()),
                            "recognizer".into(),
                            JobOperation::Transcription,
                        )
                        .unwrap(),
                    ))
                }
            }
        }
    }

    /// Echo a read-specific header to exercise the transcription error path.
    fn supports_poll_headers(&self) -> bool {
        true
    }

    fn poll(
        &self,
        job: &JobReceipt,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<TranscriptionResponse>, ModelError>> + Send {
        if headers.is_empty() {
            self.0.poll.fetch_add(1, Relaxed);
        } else {
            self.0.poll_headers.fetch_add(1, Relaxed);
        }
        async move {
            if headers.is_empty() {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    assert!(matches!(job.operation(), JobOperation::Transcription));
                    Ok(JobStatus::Succeeded(TranscriptionResponse::new("नमस्ते")))
                }
            } else {
                {
                    self.0.executed.fetch_add(1, Relaxed);
                    assert_eq!(job.id(), "stt-1");
                    assert_eq!(headers["x-work"], "poll-secret");
                    Err(echoed_error(headers["x-work"].to_str().unwrap()))
                }
            }
        }
    }
}

/// Restored callback syntax precedes language syntax and model support on both submit paths.
#[tokio::test]
async fn transcription_preflight_preserves_error_order_without_dispatch() {
    let (client, calls) = transcription_fixture();
    let invalid = recording("HI").with_webhook_url("http://invalid.example");
    let mut request: TranscriptionRequest =
        serde_json::from_value(serde_json::to_value(invalid).unwrap()).unwrap();
    let error = client.validate(&request).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("webhook_url"));
    assert_eq!(
        client.submit(&request).await.unwrap_err().message(),
        error.message()
    );

    request.webhook_url = Some("https://callback.example/stt".into());
    let error = client
        .with_provider_header("X-Work", "private")
        .unwrap()
        .submit(&request)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("input language"));
    assert_eq!(calls.validate.load(Relaxed), 0);
    let error = TranscriptionBackend::submit(&client, &recording("eng"), &HeaderMap::new())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(error.message(), "expected Hindi");
    assert_eq!(calls.webhook.load(Relaxed), 3);
    assert_eq!(calls.validate.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
}

/// No webhook lookup or alternate future is needed for a direct, possibly empty transcript.
#[tokio::test]
async fn transcription_plain_submit_is_lazy_and_preserves_metadata() {
    let (client, calls) = transcription_fixture();
    let request = recording("hi");
    drop(client.submit(&request));
    let Submission::Complete(result) =
        TranscriptionBackend::submit(&client, &request, &HeaderMap::new())
            .await
            .unwrap()
    else {
        panic!("expected direct transcription");
    };
    assert!(result.text.is_empty());
    assert_eq!(result.raw_metadata.unwrap()["mime"], "audio/wav");
    assert_eq!(calls.webhook.load(Relaxed), 0);
    assert_eq!(calls.validate.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 1);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
    assert_eq!(calls.executed.load(Relaxed), 1);
}

/// A failed annotated read leaves a restored transcription receipt usable without resubmission.
#[tokio::test]
async fn transcription_reopens_receipts_without_reusing_headers() {
    let (client, calls) = transcription_fixture();
    let request = recording("hi").with_webhook_url("https://callback.example/stt");
    let mut headers = HeaderMap::new();
    headers.insert("x-work", "submit-secret".parse().unwrap());
    let Submission::Queued(job) = TranscriptionBackend::submit(&client, &request, &headers)
        .await
        .unwrap()
    else {
        panic!("expected queued transcription");
    };
    assert_eq!(calls.webhook.load(Relaxed), 1);
    assert_eq!(calls.validate.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 1);
    assert_eq!(calls.executed.load(Relaxed), 1);
    let saved = serde_json::to_string(&job).unwrap();
    assert!(!saved.contains("submit-secret"));
    drop(client);

    let (restored, reads) = transcription_fixture();
    let job = serde_json::from_str(&saved).unwrap();
    let error = restored
        .with_provider_header("X-Work", "poll-secret")
        .unwrap()
        .poll(&job)
        .await
        .unwrap_err();
    assert_eq!(error.message(), "rejected [REDACTED]");
    assert_eq!(error.source().unwrap().message(), "cause [REDACTED]");
    assert_eq!(error.http_status(), Some(422));
    let JobStatus::Succeeded(response) =
        TranscriptionBackend::poll(&restored, &job, &HeaderMap::new())
            .await
            .unwrap()
    else {
        panic!("expected completed transcription");
    };
    assert_eq!(response.text, "नमस्ते");
    assert_eq!(reads.webhook.load(Relaxed), 0);
    assert_eq!(reads.validate.load(Relaxed), 0);
    assert_eq!(reads.submit.load(Relaxed), 0);
    assert_eq!(reads.submit_headers.load(Relaxed), 0);
    assert_eq!(reads.poll_headers.load(Relaxed), 1);
    assert_eq!(reads.poll.load(Relaxed), 1);
    assert_eq!(reads.executed.load(Relaxed), 2);
}

/// A minimal transcription backend must opt in to language, callbacks and annotated requests.
#[tokio::test]
async fn transcription_defaults_reject_unsupported_options_without_fallback() {
    struct Direct;
    impl TranscriptionBackend for Direct {
        async fn submit(
            &self,
            _: &TranscriptionRequest,
            _headers: &::http::HeaderMap,
        ) -> Result<Submission<TranscriptionResponse>, ModelError> {
            panic!("an unsupported operation must never reach plain submission")
        }
    }
    let client = TranscriptionClient::from_backend(Direct);
    let error = client.submit(&recording("hi")).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(
        error.message(),
        "portable settings are unsupported by this transcription backend"
    );
    let request = TranscriptionRequest::new(modelcogs::audio::generation::AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: vec![1],
    });
    let error = client
        .with_provider_header("X-Work", "private")
        .unwrap()
        .submit(&request)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    let callback = request.with_webhook_url("https://callback.example/stt");
    let error = client.submit(&callback).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert!(error.message().contains("webhooks"));
}
