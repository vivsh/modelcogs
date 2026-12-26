use modelcogs::audio::transcription::TranscriptionBackend;
use modelcogs::audio::voice_clone::VoiceCloneBackend;
use modelcogs::audio::voice_design::VoiceDesignBackend;
use modelcogs::audio::{transcription::*, voice::*, voice_clone::*, voice_design::*};
use modelcogs::images::ImageBackend;
use modelcogs::images::*;
use modelcogs::registry::{ProviderFactory, ProviderRegistry};
use modelcogs::{ModelError, ModelUrl};
use serde_json::{Value, json};

struct MediaFixture;
struct Client {
    url: ModelUrl,
    config: Option<Value>,
}

impl ProviderFactory<ImageOptions> for MediaFixture {
    type Client = ImageClient;
    async fn create(
        &self,
        url: &ModelUrl,
        options: ImageOptions,
    ) -> Result<ImageClient, ModelError> {
        Ok(ImageClient::from_backend(Client {
            url: url.clone(),
            config: options.provider_config,
        }))
    }
}

impl ProviderFactory<TranscriptionOptions> for MediaFixture {
    type Client = TranscriptionClient;
    async fn create(
        &self,
        url: &ModelUrl,
        options: TranscriptionOptions,
    ) -> Result<TranscriptionClient, ModelError> {
        Ok(TranscriptionClient::from_backend(Client {
            url: url.clone(),
            config: options.provider_config,
        }))
    }
}

impl ProviderFactory<VoiceDesignOptions> for MediaFixture {
    type Client = VoiceDesignClient;
    async fn create(
        &self,
        url: &ModelUrl,
        options: VoiceDesignOptions,
    ) -> Result<VoiceDesignClient, ModelError> {
        Ok(VoiceDesignClient::from_backend(Client {
            url: url.clone(),
            config: options.provider_config,
        }))
    }
}

impl ProviderFactory<VoiceCloneOptions> for MediaFixture {
    type Client = VoiceCloneClient;
    async fn create(
        &self,
        url: &ModelUrl,
        options: VoiceCloneOptions,
    ) -> Result<VoiceCloneClient, ModelError> {
        Ok(VoiceCloneClient::from_backend(Client {
            url: url.clone(),
            config: options.provider_config,
        }))
    }
}

impl ImageBackend for Client {
    async fn generate_and_wait(
        &self,
        request: &ImageRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<ImageResponse, ModelError> {
        Ok({
            let mut value = ImageResponse::new(vec![ImageData::Url {
                url: "https://example.test/image.png".into(),
            }]);
            value.raw_metadata = Some(
                json!({"model":self.url.model(),"config":self.config,"prompt":request.prompt()}),
            );
            value
        })
    }
}

impl TranscriptionBackend for Client {
    async fn submit(
        &self,
        request: &TranscriptionRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<modelcogs::Submission<TranscriptionResponse>, ModelError> {
        Ok(modelcogs::Submission::Complete({
            let mut value = TranscriptionResponse::new("hello");
            value.raw_metadata = Some(json!({"model":self.url.model(),
            "config":self.config,"bytes":request.audio().inline_bytes().unwrap().1.len()}));
            value
        }))
    }
}

impl VoiceDesignBackend for Client {
    async fn submit(
        &self,
        request: &VoiceDesignRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<modelcogs::Submission<VoiceDesignResponse>, ModelError> {
        Ok(modelcogs::Submission::Complete({
            let mut value = VoiceDesignResponse::new(vec![{
                let mut value =
                    VoicePreview::new(sample(&request.text), self.url.provider().as_str());
                value.registration_token = None;
                value
            }]);
            value.raw_metadata = Some(json!({"model":self.url.model(),"config":self.config}));
            value
        }))
    }
}

impl VoiceCloneBackend for Client {
    async fn submit(
        &self,
        request: &VoiceCloneRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<modelcogs::Submission<Voice>, ModelError> {
        Ok(modelcogs::Submission::Complete({
            Voice::new(
                self.url.provider().as_str().into(),
                VoiceData::ReferenceAudio {
                    samples: request.samples.clone(),
                },
            )
        }))
    }
}

fn sample(text: &str) -> VoiceSample {
    VoiceSample::new(modelcogs::audio::generation::AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: vec![1, 2],
    })
    .with_transcript(text)
}

/// Images and transcription use existing public types and preserve constructor options exactly.
#[tokio::test]
async fn image_and_stt_extensions_preserve_options() {
    let registry = ProviderRegistry::new()
        .with_image_factory(modelcogs::Provider::External("acme".into()), MediaFixture)
        .unwrap()
        .with_transcription_factory(modelcogs::Provider::External("acme".into()), MediaFixture)
        .unwrap();
    let config = Some(json!({"native":"option"}));
    let image = registry
        .image_with("acme:///image-model", {
            let mut value = ImageOptions::default();
            value.provider_config = config.clone();
            value
        })
        .await
        .unwrap();
    let stt = registry
        .transcription_with("acme:///stt-model", {
            let mut value = TranscriptionOptions::default();
            value.provider_config = config.clone();
            value
        })
        .await
        .unwrap();
    drop(registry);
    let result = image
        .generate_and_wait(&ImageRequest::new("hello"))
        .await
        .unwrap();
    assert_eq!(
        result.raw_metadata.unwrap(),
        json!({"model":"image-model","config":config,"prompt":"hello"})
    );
    assert_eq!(result.images.len(), 1);
    let result = stt
        .finish_transcription(&{
            let mut value =
                TranscriptionRequest::new(modelcogs::audio::generation::AudioData::Bytes {
                    mime_type: "audio/wav".into(),
                    data: vec![1, 2, 3],
                });
            value.provider_config = None;
            value
        })
        .await
        .unwrap();
    assert_eq!(result.text, "hello");
    assert_eq!(
        result.raw_metadata.unwrap(),
        json!({"model":"stt-model","config":config,"bytes":3})
    );
}

/// Voice design produces previews only, while explicit cloning returns the existing scoped voice type.
#[tokio::test]
async fn voice_extensions_keep_preview_and_identity_contracts() {
    let registry = ProviderRegistry::new()
        .with_voice_design_factory(modelcogs::Provider::External("acme".into()), MediaFixture)
        .unwrap()
        .with_voice_clone_factory(modelcogs::Provider::External("acme".into()), MediaFixture)
        .unwrap();
    let design = registry
        .voice_design_with("acme:///design", {
            let mut value = VoiceDesignOptions::default();
            value.provider_config = Some(json!({"candidate_count":1}));
            value
        })
        .await
        .unwrap();
    let clone = registry
        .voice_clone_with("acme:///clone", VoiceCloneOptions::default())
        .await
        .unwrap();
    let result = design
        .finish_design(&{
            let mut value = VoiceDesignRequest::new("", "");
            value.text = "hello".into();
            value
        })
        .await
        .unwrap();
    assert_eq!(
        result.raw_metadata.unwrap()["config"],
        json!({"candidate_count":1})
    );
    assert!(result.previews[0].registration_token.is_none());
    let error = design
        .register_voice(&result.previews[0], "name", None)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), modelcogs::ErrorKind::UnsupportedCapability);
    let request = VoiceCloneRequest::new(vec![result.previews[0].sample.clone()]);
    clone.validate(&request).unwrap();
    let voice = clone.finish_clone(&request).await.unwrap();
    let unsupported =
        request.with_settings(VoiceCloneSettings::default().with_noise_reduction(false));
    assert_eq!(
        clone.validate(&unsupported).unwrap_err().kind(),
        modelcogs::ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        clone.submit(&unsupported).await.unwrap_err().kind(),
        modelcogs::ErrorKind::UnsupportedCapability
    );
    voice.validate("acme").unwrap();
    assert!(matches!(voice.data, VoiceData::ReferenceAudio { samples } if samples.len()==1));
}

use crate::media_jobs::TranscriptionFixture as _;

use crate::media_jobs::DesignFixture as _;

use crate::media_jobs::CloneFixture as _;
