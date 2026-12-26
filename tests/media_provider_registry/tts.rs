use super::http::serve;
use modelcogs::audio::speech::SpeechBackend;
use modelcogs::audio::speech::{SpeechClient, SpeechOptions, SpeechRequest, SpeechResponse};
use modelcogs::registry::{ProviderFactory, ProviderRegistry};
use modelcogs::{ErrorBody, ErrorKind, ModelError, ModelUrl, Provider};
use serde_json::{Value, json};

struct SpeechProvider;
struct StudioSpeech {
    http: reqwest::Client,
    url: ModelUrl,
}

impl ProviderFactory<SpeechOptions> for SpeechProvider {
    type Client = SpeechClient;
    async fn create(
        &self,
        url: &ModelUrl,
        _options: SpeechOptions,
    ) -> Result<SpeechClient, ModelError> {
        Ok(SpeechClient::from_backend(StudioSpeech {
            http: reqwest::Client::new(),
            url: url.clone(),
        }))
    }
}

impl SpeechBackend for StudioSpeech {
    /// Performs one synthetic provider request and normalizes errors using only the public API.
    async fn submit(
        &self,
        request: &SpeechRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<modelcogs::Submission<SpeechResponse>, ModelError> {
        let secrets = self.url.api_key().into_iter().collect::<Vec<_>>();
        let response = self
            .http
            .post(self.url.base_url().unwrap())
            .json(&json!({"model":self.url.model(),"input":request.text_input()?}))
            .send()
            .await
            .map_err(|e| ModelError::from_error(ErrorKind::Transport, &e, &secrets))?;
        let status = response.status().as_u16();
        let body = response.bytes().await.unwrap().to_vec();
        decode(status, &body, &secrets)
            .map(modelcogs::Submission::Complete)
            .map_err(|error| {
                error
                    .with_context(self.url.provider().clone(), "speech synthesis")
                    .sanitized(&secrets)
            })
    }
}

/// Preserves original wire bytes for HTTP and JSON failures without logging private audio/text.
fn decode(status: u16, body: &[u8], secrets: &[&str]) -> Result<SpeechResponse, ModelError> {
    let result = if status != 200 {
        Err(ModelError::new(ErrorKind::Http, "voice is unavailable")
            .with_provider_code("unsupported_voice", secrets)
            .with_request_id("speech-request", secrets)
            .with_retry_after("10", secrets))
    } else {
        serde_json::from_slice::<Value>(body)
            .map(|raw| {
                let mut value = SpeechResponse::new("audio/wav".into(), vec![1, 2, 3]);
                value.raw_metadata = Some(raw);
                value
            })
            .map_err(|cause| ModelError::from_error(ErrorKind::Deserialize, &cause, secrets))
    };
    result.map_err(|error| {
        error
            .with_http_status(status)
            .with_body(ErrorBody::Complete(body.to_vec()), secrets)
    })
}

/// Registration and construction make no requests; the client survives registry disposal.
#[tokio::test]
async fn external_tts_executes_after_registry_is_dropped() {
    let (base, requests) = serve(200, r#"{"audio":"synthetic"}"#);
    let registry = ProviderRegistry::new()
        .with_speech_factory(modelcogs::Provider::External("acme".into()), SpeechProvider)
        .unwrap();
    let client = registry
        .speech_with(
            &format!("acme:///nested/speech?base_url={base}"),
            SpeechOptions::default(),
        )
        .await
        .unwrap();
    assert!(requests.try_recv().is_err());
    drop(registry);
    let response = client
        .finish_speech(&SpeechRequest::new("hello"))
        .await
        .unwrap();
    assert_eq!(response.data, [1, 2, 3]);
    let wire = requests.try_recv().unwrap();
    assert!(wire.contains("nested/speech"));
    assert!(wire.contains("hello"));
    assert!(requests.try_recv().is_err());
}

/// HTTP rejection and malformed output retain typed evidence, with no fallback execution.
#[tokio::test]
async fn external_tts_preserves_failures() {
    for (status, body, kind) in [
        (422, "PRIVATE-AUDIO-INPUT", ErrorKind::Http),
        (200, "{", ErrorKind::Deserialize),
    ] {
        let (base, requests) = serve(status, body);
        let registry = ProviderRegistry::new()
            .with_speech_factory(modelcogs::Provider::External("acme".into()), SpeechProvider)
            .unwrap();
        let client = registry
            .speech_with(
                &format!("acme:///speech?base_url={base}"),
                SpeechOptions::default(),
            )
            .await
            .unwrap();
        let error = client
            .finish_speech(&SpeechRequest::new(""))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert_eq!(error.provider(), Some(&Provider::External("acme".into())));
        assert_eq!(error.http_status(), Some(status));
        assert_eq!(error.response_body().unwrap().bytes(), body.as_bytes());
        assert!(!format!("{error} {error:?}").contains("PRIVATE-AUDIO-INPUT"));
        if status == 422 {
            assert_eq!(error.provider_code(), Some("unsupported_voice"));
            assert_eq!(error.request_id(), Some("speech-request"));
            assert_eq!(error.retry_after(), Some("10"));
            assert!(error.to_string().contains("voice is unavailable"));
        }
        assert_eq!(requests.try_iter().count(), 1);
    }
}

/// A provider with no overridden constructors reports the unsupported capability and its identity.
#[tokio::test]
async fn unsupported_constructor_is_informative() {
    let registry = ProviderRegistry::default();
    let error = registry
        .speech_with("acme:///speech", SpeechOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(error.provider(), Some(&Provider::External("acme".into())));
    assert!(error.to_string().contains("text-to-speech"));
    assert!(error.source().is_some());
}

use crate::media_jobs::SpeechFixture as _;

/// A third-party backend automatically rejects portable controls until it implements their contract.
#[tokio::test]
async fn external_tts_requires_portable_settings_support() {
    use modelcogs::audio::speech::SpeechSettings;
    let (base, requests) = serve(200, "{}");
    let client = ProviderRegistry::new()
        .with_speech_factory(modelcogs::Provider::External("acme".into()), SpeechProvider)
        .unwrap()
        .speech_with(
            &format!("acme:///speech?base_url={base}"),
            SpeechOptions::default(),
        )
        .await
        .unwrap();
    let request =
        SpeechRequest::new("Hello").with_settings(SpeechSettings::default().with_speed(1.0));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client.submit(&request).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(requests.try_recv().is_err());
}
