//! Veo generation and optional registered-webhook parsing through existing ModelCogs video contracts.
//! Running this example only constructs a client; generation requires an explicit function call.
use modelcogs::video::{
    VideoClient, VideoEvent, VideoInput, VideoOptions, VideoRequest, VideoResponse,
};
use modelcogs::{JobReceipt, JobStatus, ModelError};
use serde_json::json;

/// Constructs the model-bound adapter without submitting paid work or registering a webhook.
#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let _client = configured_client().await?;
    println!("Constructed Gemini/Veo client; no generation requested.");
    Ok(())
}

/// Configures an optional caller-provisioned signing-secret variable and native generation defaults.
pub async fn configured_client() -> Result<VideoClient, ModelError> {
    VideoOptions::default()
        .with_provider_config(json!({
            "parameters":{"durationSeconds":4,"resolution":"720p","aspectRatio":"16:9"},
            "webhook_signing_secret_env":"GEMINI_WEBHOOK_SIGNING_SECRET"
        }))
        .create("gemini:///veo-3.1-fast-generate-preview")
        .await
}

/// Submits one paid generation; callers persist the receipt before waiting or accepting callbacks.
pub async fn submit(client: &VideoClient, prompt: String) -> Result<JobReceipt, ModelError> {
    client
        .submit(&VideoRequest::new(prompt, VideoInput::TextToVideo))
        .await?
        .into_receipt()
        .ok_or_else(|| {
            ModelError::new(
                modelcogs::ErrorKind::InvalidResponse,
                "expected a queued video",
            )
        })
}

/// Checks a saved operation; returned Google URLs need authenticated, caller-owned downloads.
pub async fn poll(
    client: &VideoClient,
    receipt: &JobReceipt,
) -> Result<JobStatus<VideoResponse>, ModelError> {
    client.poll(receipt).await
}

/// Verifies registered callbacks; the application durably authorizes/deduplicates before acknowledging.
pub async fn receive(
    client: &VideoClient,
    headers: &http::HeaderMap,
    original_body: &[u8],
) -> Result<VideoEvent, ModelError> {
    client.parse_webhook(headers, original_body).await
}
