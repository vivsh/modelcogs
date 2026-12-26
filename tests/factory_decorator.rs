//! Typed decorators and explicit overrides through the public registry API.
#[allow(dead_code)]
#[path = "../examples/factory_decorator.rs"]
mod decorator;
use modelcogs::audio::speech::{SpeechClient, SpeechOptions};
use modelcogs::audio::transcription::{TranscriptionClient, TranscriptionOptions};
use modelcogs::audio::voice_clone::{VoiceCloneClient, VoiceCloneOptions};
use modelcogs::audio::voice_design::{VoiceDesignClient, VoiceDesignOptions};
use modelcogs::audio::{
    music::{MusicClient, MusicOptions},
    sound::{SoundClient, SoundOptions},
};
use modelcogs::embeddings::{EmbeddingClient, EmbeddingOptions};
use modelcogs::images::{ImageClient, ImageOptions};
use modelcogs::llm::{LlmClient, LlmOptions};
use modelcogs::registry::ProviderFactory;
use modelcogs::video::{VideoClient, VideoOptions};
use modelcogs::{ErrorKind, ModelError, ModelUrl, Provider};
struct Probe;
/// The same factory may implement several contracts without coupling their registrations.
macro_rules! probe {
    ($options:ty, $client:ty, $kind:literal) => {
        impl ProviderFactory<$options> for Probe {
            type Client = $client;
            async fn create(&self, url: &ModelUrl, options: $options) -> Result<$client, ModelError> {
                assert_eq!(url.model(), "model");
                assert_eq!(options.provider_config, Some(serde_json::json!({"custom":1})));
                Err(ModelError::new(ErrorKind::UnsupportedCapability, concat!("forwarded ", $kind)))
            }
        }
    };
}

impl ProviderFactory<LlmOptions> for Probe {
    type Client = LlmClient;
    async fn create(&self, url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, ModelError> {
        assert_eq!(options.name.as_deref(), Some("decorated"));
        assert_eq!(url.model(), "model");
        assert_eq!(
            options.provider_config,
            Some(serde_json::json!({"custom":1}))
        );
        Err(ModelError::new(
            ErrorKind::UnsupportedCapability,
            "forwarded llm",
        ))
    }
}

probe!(EmbeddingOptions, EmbeddingClient, "embeddings");
probe!(ImageOptions, ImageClient, "image");
probe!(VideoOptions, VideoClient, "video");
probe!(SpeechOptions, SpeechClient, "speech");
probe!(TranscriptionOptions, TranscriptionClient, "transcription");
probe!(VoiceDesignOptions, VoiceDesignClient, "voice_design");
probe!(VoiceCloneOptions, VoiceCloneClient, "voice_clone");
probe!(SoundOptions, SoundClient, "sound");
probe!(MusicOptions, MusicClient, "music");

/// A shared factory receives all ten independent bindings, including unsupported built-in pairs.
#[tokio::test]
async fn forwards_all_capabilities() {
    let shared = std::sync::Arc::new(Probe);
    let factory = crate::catalog_fixture::registry()
        .with_llm_factory(
            Provider::Ollama,
            decorator::NamedFactory::new(shared.clone()),
        )
        .unwrap()
        .with_embeddings_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_image_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_video_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_speech_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_transcription_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_voice_design_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_voice_clone_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_sound_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_music_factory(Provider::Ollama, shared)
        .unwrap();
    let url = "ollama:///model";
    macro_rules! check {
        ($method:ident,$options:ty) => {{
            let mut options=<$options>::default();
            options.provider_config=Some(serde_json::json!({"custom":1}));
            let error=factory.$method(url,options).await.err().unwrap();
            assert_eq!(error.message(),format!("forwarded {}", stringify!($method).trim_end_matches("_with")));
        }};
    }
    check!(llm_with, LlmOptions);
    check!(embeddings_with, EmbeddingOptions);
    check!(image_with, ImageOptions);
    check!(video_with, VideoOptions);
    check!(speech_with, SpeechOptions);
    check!(transcription_with, TranscriptionOptions);
    check!(voice_design_with, VoiceDesignOptions);
    check!(voice_clone_with, VoiceCloneOptions);
    check!(sound_with, SoundOptions);
    check!(music_with, MusicOptions);
}

/// An injected decorator forwards to real built-in construction without changing Options::create.
#[tokio::test]
async fn builtin_decorator_is_local_to_its_registry() {
    let registry = crate::catalog_fixture::registry()
        .with_llm_factory(
            Provider::Ollama,
            decorator::NamedFactory::new(modelcogs::registry::BuiltinProviderFactory),
        )
        .unwrap();
    let raw = "ollama:///model?thinking=off&base_url=http://127.0.0.1:1";
    let client = registry.llm_with(raw, LlmOptions::default()).await.unwrap();
    assert_eq!(client.options().name.as_deref(), Some("decorated"));
    assert_eq!(
        client.options().thinking,
        Some(modelcogs::ThinkingLevel::Off)
    );
    let direct = LlmOptions::default().create(raw).await.unwrap();
    assert_eq!(direct.options().name, None);
    let _embeddings = registry
        .embeddings_with(
            "ollama:///model?base_url=http://127.0.0.1:1",
            EmbeddingOptions::default(),
        )
        .await
        .unwrap();
}

/// An empty registry can enable one built-in operation without activating its provider's other routes.
#[tokio::test]
#[cfg(feature = "builtin-catalog")]
async fn voice_factories_are_independent_and_reject_duplicate_bindings() {
    use modelcogs::registry::{BuiltinProviderFactory, ProviderRegistry};
    let design = "elevenlabs:///eleven_ttv_v3?api_key_env=CARGO_PKG_VERSION";
    let clone = "elevenlabs:///ivc?api_key_env=CARGO_PKG_VERSION";
    let catalog = modelcogs::catalog::ModelCatalog::new()
        .with_translator(
            "design",
            modelcogs::catalog::ModelCatalog::builtin().definitions()["elevenlabs/design"].clone(),
        )
        .unwrap()
        .with_model(
            modelcogs::catalog::ModelEntry::new("elevenlabs:///eleven_ttv_v3")
                .with_translator("design"),
        )
        .unwrap();
    let registry = ProviderRegistry::new()
        .with_voice_design_factory(Provider::ElevenLabs, BuiltinProviderFactory)
        .unwrap()
        .with_catalog(&catalog)
        .unwrap();
    registry
        .voice_design_with(design, Default::default())
        .await
        .unwrap();
    let disabled = registry
        .voice_clone_with(clone, Default::default())
        .await
        .err()
        .unwrap();
    assert_eq!(disabled.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(disabled.provider(), Some(&Provider::ElevenLabs));
    let clone_catalog = modelcogs::catalog::ModelCatalog::new()
        .with_translator(
            "clone",
            modelcogs::catalog::ModelCatalog::builtin().definitions()["elevenlabs/clone"].clone(),
        )
        .unwrap()
        .with_model(
            modelcogs::catalog::ModelEntry::new("elevenlabs:///ivc").with_translator("clone"),
        )
        .unwrap();
    let registry = registry
        .with_voice_clone_factory(Provider::ElevenLabs, BuiltinProviderFactory)
        .unwrap()
        .with_catalog(&clone_catalog)
        .unwrap();
    registry
        .voice_clone_with(clone, Default::default())
        .await
        .unwrap();
    assert!(
        registry
            .with_voice_clone_factory(Provider::ElevenLabs, Probe)
            .is_err()
    );
}

/// A direct built-in decorator must apply URL controls again after modifying programmatic options.
#[tokio::test]
async fn direct_delegation_preserves_url_precedence() {
    use modelcogs::registry::BuiltinProviderFactory;
    let url = ModelUrl::parse("ollama:///demo?temperature=0.25&thinking=off").unwrap();
    let options = LlmOptions::default()
        .with_temperature(0.9)
        .with_thinking(modelcogs::ThinkingLevel::High);
    let client = BuiltinProviderFactory.create(&url, options).await.unwrap();
    assert_eq!(client.options().temperature, Some(0.25));
    assert_eq!(
        client.options().thinking,
        Some(modelcogs::ThinkingLevel::Off)
    );
    let error = BuiltinProviderFactory
        .create(&url, EmbeddingOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidUrl);
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
