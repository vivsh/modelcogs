use modelcogs::registry::{ProviderFactory, ProviderRegistry};
use modelcogs::video::VideoBackend;
use modelcogs::video::*;
use modelcogs::{ErrorBody, ErrorKind, ModelError, ModelUrl, Provider};
use modelcogs::{JobOperation, JobReceipt, JobStatus};
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct VideoFixture {
    submissions: Arc<AtomicUsize>,
}
struct Client {
    url: ModelUrl,
    submissions: Arc<AtomicUsize>,
}

impl ProviderFactory<VideoOptions> for VideoFixture {
    type Client = VideoClient;
    async fn create(&self, url: &ModelUrl, _: VideoOptions) -> Result<VideoClient, ModelError> {
        Ok(VideoClient::from_backend(Client {
            url: url.clone(),
            submissions: self.submissions.clone(),
        }))
    }
}

impl VideoBackend for Client {
    async fn submit(
        &self,
        _: &VideoRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, ModelError> {
        self.submissions.fetch_add(1, Ordering::SeqCst);
        JobReceipt::new(
            "job-1".into(),
            self.url.provider().clone(),
            self.url.model().into(),
            JobOperation::Video,
        )
    }
    async fn poll(
        &self,
        job: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, ModelError> {
        let job_id = job.id();
        assert_eq!(job_id, "job-1");
        match self.url.model() {
            "pending" => Ok(JobStatus::Running { retry_after: None }),
            "failed" => Ok(JobStatus::Failed(
                ModelError::new(ErrorKind::Provider, "render rejected").with_body(
                    ErrorBody::Complete(br#"{"detail":"PRIVATE-VIDEO"}"#.to_vec()),
                    &[],
                ),
            )),
            _ => Ok(JobStatus::Succeeded(VideoResponse::new(vec![
                VideoData::Url {
                    url: "https://example.test/clip.mp4".into(),
                },
            ]))),
        }
    }
}

fn registry(count: &Arc<AtomicUsize>) -> ProviderRegistry {
    ProviderRegistry::new()
        .with_video_factory(
            Provider::External("acme".into()),
            VideoFixture {
                submissions: count.clone(),
            },
        )
        .unwrap()
}

/// Submission receipts round-trip external identity; polling and webhook defaults require no wrapper.
#[tokio::test]
async fn external_video_identity_and_lifecycle() {
    let count = Arc::new(AtomicUsize::new(0));
    let registry = registry(&count);
    let client = registry
        .video_with("acme:///clip", VideoOptions::default())
        .await
        .unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 0);
    drop(registry);
    let job = client
        .submit(&VideoRequest::new("", VideoInput::TextToVideo))
        .await
        .unwrap()
        .into_receipt()
        .unwrap();
    assert_eq!(job.provider(), &Provider::External("acme".into()));
    let value = serde_json::to_value(&job).unwrap();
    assert_eq!(value["provider"], json!({"External":"acme"}));
    let restored: JobReceipt = serde_json::from_value(value).unwrap();
    assert_eq!(restored.provider(), job.provider());
    assert!(matches!(
        client.poll(&restored).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    let error = client
        .parse_webhook(&http::HeaderMap::new(), b"unverified")
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

/// Generate submits once for success, provider failure and cancelled local waiting.
#[tokio::test]
async fn video_generation_never_resubmits() {
    for model in ["clip", "failed", "pending"] {
        let count = Arc::new(AtomicUsize::new(0));
        let client = registry(&count)
            .video_with(&format!("acme:///{model}"), VideoOptions::default())
            .await
            .unwrap();
        let job = client
            .submit(&VideoRequest::new("", VideoInput::TextToVideo))
            .await
            .unwrap()
            .into_receipt()
            .unwrap();
        match client.poll(&job).await.unwrap() {
            JobStatus::Running { .. } => assert_eq!(model, "pending"),
            JobStatus::Failed(error) => {
                assert_eq!(error.kind(), ErrorKind::Provider);
                assert!(error.message().contains("render rejected"));
                assert!(
                    String::from_utf8_lossy(error.response_body().unwrap().bytes())
                        .contains("PRIVATE-VIDEO")
                );
                assert!(!format!("{error} {error:?}").contains("PRIVATE-VIDEO"));
            }
            JobStatus::Succeeded(response) => assert_eq!(response.videos.len(), 1),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }
}
