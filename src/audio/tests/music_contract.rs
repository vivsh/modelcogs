use super::*;
use crate::audio::generation::{AudioData, AudioResponse};
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus, Provider, Submission};

/// Guarantees enforced by a client even when an adapter implements no portable validation.
struct OneTrack;

impl MusicBackend for OneTrack {
    fn validate(&self, _: &MusicRequest) -> Result<(), ModelError> {
        Ok(())
    }

    async fn submit(
        &self,
        _: &MusicRequest,
        _: &http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, ModelError> {
        Ok(Submission::Complete(track()))
    }

    async fn poll(
        &self,
        receipt: &JobReceipt,
        _: &http::HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, ModelError> {
        assert!(matches!(receipt.operation(), JobOperation::Music { .. }));
        Ok(JobStatus::Succeeded(track()))
    }
}

fn track() -> AudioResponse {
    AudioResponse::new(AudioData::Url {
        url: "https://media.example/track.mp3".into(),
    })
}

#[tokio::test]
async fn direct_and_restored_results_obey_track_count() {
    let client = MusicClient::from_backend(OneTrack);
    assert!(matches!(
        client
            .submit(&MusicRequest::new("score").with_count(1))
            .await
            .unwrap(),
        Submission::Complete(_)
    ));
    assert_eq!(
        client
            .submit(&MusicRequest::new("score").with_count(2))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidResponse,
    );
    let receipt = JobReceipt::new(
        "score-1".into(),
        Provider::Fal,
        "score".into(),
        JobOperation::Music { count: Some(2) },
    )
    .unwrap();
    let restored = serde_json::from_str(&serde_json::to_string(&receipt).unwrap()).unwrap();
    assert_eq!(
        client.poll(&restored).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let wrong = JobReceipt::new(
        "score-1".into(),
        Provider::Fal,
        "score".into(),
        JobOperation::Video,
    )
    .unwrap();
    assert_eq!(
        client.poll(&wrong).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
}

#[tokio::test]
async fn one_use_headers_require_opt_in_even_on_a_custom_backend() {
    let client = MusicClient::from_backend(OneTrack);
    let result = client
        .with_provider_header("x-work", "job-1")
        .unwrap()
        .submit(&MusicRequest::new("score"))
        .await;
    assert_eq!(result.unwrap_err().kind(), ErrorKind::UnsupportedCapability);
}
