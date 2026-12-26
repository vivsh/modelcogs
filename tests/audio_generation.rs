use modelcogs::{
    JobOperation, JobReceipt, JobStatus, Submission, audio::generation::AudioResponse,
};

use modelcogs::audio::music::{MusicBackend, MusicClient, MusicOptions, MusicRequest};
use modelcogs::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use modelcogs::registry::{ProviderFactory, ProviderRegistry};
use modelcogs::{ModelError, ModelUrl, Provider};

struct Fake;
impl SoundBackend for Fake {
    async fn submit(
        &self,
        _: &SoundRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, ModelError> {
        Ok(Submission::Queued(
            JobReceipt::new(
                "sound".into(),
                Provider::External("audio-test".into()),
                "sound-model".into(),
                JobOperation::Sound,
            )
            .unwrap(),
        ))
    }
    async fn poll(
        &self,
        _: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, ModelError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}
impl MusicBackend for Fake {
    async fn submit(
        &self,
        _: &MusicRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, ModelError> {
        Ok(Submission::Queued(
            JobReceipt::new(
                "music".into(),
                Provider::External("audio-test".into()),
                "music-model".into(),
                JobOperation::Music { count: None },
            )
            .unwrap(),
        ))
    }
    async fn poll(
        &self,
        _: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, ModelError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}
impl ProviderFactory<SoundOptions> for Fake {
    type Client = SoundClient;
    async fn create(&self, _: &ModelUrl, _: SoundOptions) -> Result<SoundClient, ModelError> {
        Ok(SoundClient::from_backend(Fake))
    }
}

impl ProviderFactory<MusicOptions> for Fake {
    type Client = MusicClient;
    async fn create(&self, _: &ModelUrl, _: MusicOptions) -> Result<MusicClient, ModelError> {
        Ok(MusicClient::from_backend(Fake))
    }
}

/// External factories route both capabilities and clients outlive their registry.
#[tokio::test]
async fn external_audio_factory() {
    let registry = ProviderRegistry::new()
        .with_music_factory(modelcogs::Provider::External("audio-test".into()), Fake)
        .unwrap()
        .with_sound_factory(modelcogs::Provider::External("audio-test".into()), Fake)
        .unwrap();
    let sound = registry
        .sound_with("audio-test:///sound-model", SoundOptions::default())
        .await
        .unwrap();
    let music = registry
        .music_with("audio-test:///music-model", MusicOptions::default())
        .await
        .unwrap();
    drop(registry);
    let Submission::Queued(s) = sound.submit(&SoundRequest::new("rain")).await.unwrap() else {
        panic!("expected queued sound")
    };
    let Submission::Queued(m) = music.submit(&MusicRequest::new("jazz")).await.unwrap() else {
        panic!("expected queued music")
    };
    assert_eq!(s.id(), "sound");
    assert_eq!(m.id(), "music");
    assert!(matches!(
        sound.poll(&s).await.unwrap(),
        JobStatus::Running { .. }
    ));
    assert!(matches!(
        music.poll(&m).await.unwrap(),
        JobStatus::Running { .. }
    ));
}

/// A legacy backend receives ordinary calls, and its default header hook refuses annotated calls.
#[tokio::test]
async fn legacy_backend_requires_header_opt_in() {
    let client = MusicClient::from_backend(Fake);
    let request = MusicRequest::new("jazz");
    assert_eq!(
        client
            .with_provider_header("X-Work", "42")
            .unwrap()
            .submit(&request)
            .await
            .unwrap_err()
            .kind(),
        modelcogs::ErrorKind::UnsupportedCapability
    );
    assert!(
        matches!(client.submit(&request).await.unwrap(), Submission::Queued(job) if job.id() == "music")
    );
}

/// Existing custom backends opt out of callbacks by default and still accept ordinary submissions.
#[tokio::test]
async fn legacy_backend_requires_webhook_opt_in() {
    let client = MusicClient::from_backend(Fake);
    let request = MusicRequest::new("jazz");
    let callback = request
        .clone()
        .with_webhook_url("https://hooks.example/job");
    assert_eq!(
        client.submit(&callback).await.unwrap_err().kind(),
        modelcogs::ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client
            .with_provider_header("X-Work", "42")
            .unwrap()
            .submit(&callback)
            .await
            .unwrap_err()
            .kind(),
        modelcogs::ErrorKind::UnsupportedCapability
    );
    assert!(
        matches!(client.submit(&request).await.unwrap(), Submission::Queued(job) if job.id() == "music")
    );
}
