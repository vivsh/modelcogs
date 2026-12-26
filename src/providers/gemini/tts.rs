//! Single-speaker Gemini speech generation with client-owned immutable configuration.
use super::media;
use crate::audio::speech::{
    SpeechBackend, SpeechClient, SpeechOptions, SpeechRequest, SpeechResponse,
};
use crate::core::error::http;
use crate::{ModelError, ModelUrl, Provider};
mod request;
mod response;

struct GeminiTtsBackend {
    http: reqwest::Client,
    url: ModelUrl,
    options: SpeechOptions,
}

/// Prepares a verified speech-model adapter without generating audio or creating remote resources.
pub(crate) fn new_tts_client(
    url: &ModelUrl,
    options: SpeechOptions,
) -> Result<SpeechClient, ModelError> {
    let mapping = request::model(url)?;
    request::config(mapping, options.provider_config.as_ref(), None)?;
    Ok(SpeechClient::from_backend(GeminiTtsBackend {
        http: media::transport()?,
        url: media::resolved_url(url)?,
        options,
    }))
}

impl SpeechBackend for GeminiTtsBackend {
    fn validate(&self, request: &SpeechRequest) -> Result<(), ModelError> {
        request::payload(&self.url, &self.options, request)
            .map(drop)
            .map_err(|e| {
                e.with_context(Provider::Gemini, "text-to-speech")
                    .sanitized(&[self.url.api_key.as_deref().unwrap_or_default()])
            })
    }

    fn supports_submit_headers(&self) -> bool {
        true
    }

    async fn submit(
        &self,
        request: &SpeechRequest,
        headers: &::http::HeaderMap,
    ) -> Result<crate::Submission<SpeechResponse>, ModelError> {
        let key = self.url.api_key.as_deref().unwrap_or_default();
        let payload = request::payload(&self.url, &self.options, request).map_err(|e| {
            e.with_context(Provider::Gemini, "text-to-speech")
                .sanitized(&[key])
        })?;
        http::mapped_generation(
            crate::provider_call::attach(
                self.http
                    .post(media::endpoint(&self.url))
                    .header("x-goog-api-key", key)
                    .json(&payload),
                headers,
            )?,
            Provider::Gemini,
            "text-to-speech",
            &[key],
            |raw| response::decode(raw, request.format.as_deref() == Some("pcm")),
        )
        .await
        .map(crate::Submission::Complete)
    }
}

#[cfg(test)]
#[path = "tests/tts.rs"]
mod tests;
