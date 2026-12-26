//! Receipts and outcomes for caller-owned provider jobs.

use crate::{ErrorKind, ModelError, Provider};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// Rejects an unsupported callback or an invalid destination before dispatching generation.
pub(crate) fn check_webhook_url(value: &str, supported: bool) -> Result<(), ModelError> {
    if !supported {
        return Err(ModelError::new(
            ErrorKind::UnsupportedCapability,
            "backend does not support per-request completion webhooks",
        ));
    }
    webhook_url(value).map(|_| ())
}

/// Parses an absolute HTTPS callback destination without exposing its contents in errors.
pub(crate) fn webhook_url(value: &str) -> Result<reqwest::Url, ModelError> {
    let invalid = || {
        ModelError::new(
            ErrorKind::Validation,
            "webhook_url must be an absolute HTTPS URL without credentials, whitespace or a fragment",
        )
    };
    let (scheme, rest) = value.split_once("://").ok_or_else(invalid)?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if !scheme.eq_ignore_ascii_case("https")
        || authority.is_empty()
        || authority.contains('@')
        || value.contains('\\')
    {
        return Err(invalid());
    }
    let url = reqwest::Url::parse(value).map_err(|_| invalid())?;
    if value.chars().any(|c| c.is_whitespace() || c.is_control())
        || url.scheme() != "https"
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid());
    }
    Ok(url)
}

/// Capability that issued a receipt. Voice decoders retain only required source text.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum JobOperation {
    /// Speech synthesis or voice conversion.
    Speech,
    /// Speech transcription.
    Transcription,
    /// Voice preview and the transcript supplied at submission, when needed.
    VoiceDesign {
        /// Exact preview words.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcript: Option<String>,
    },
    /// Voice identity and the reference words required for conditioning, when needed.
    VoiceClone {
        /// Exact reference words where required by the model.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcript: Option<String>,
        /// Caller-supplied provider voice identifier when needed to resume cloning.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voice_id: Option<String>,
    },
    /// Music generation.
    Music {
        /// Requested number of tracks retained for completion checks.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<u32>,
    },
    /// Sound effects generation.
    Sound,
    /// Image generation. Retain only the output checks needed after a restart.
    Image {
        /// Requested number of outputs, if specified.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<u32>,
        /// Requested encoding, checked when inline MIME information is available.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        format: Option<crate::images::ImageFormat>,
    },
    /// Video generation.
    Video,
}

#[derive(Clone, Serialize, Deserialize)]
enum ReceiptVersion {
    #[serde(rename = "1")]
    V1,
}

/// Serializable job correlation. Restore only from a trusted private store.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct JobReceipt {
    version: ReceiptVersion,
    /// Remote job ID.
    pub(crate) id: String,
    /// Issuing provider.
    pub(crate) provider: Provider,
    /// Exact model used for submission.
    pub(crate) provider_model: String,
    /// Issuing capability and operation-specific decoding context.
    pub(crate) operation: JobOperation,
    /// Optional provider status endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) status_url: Option<String>,
    /// Optional provider result endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) response_url: Option<String>,
    /// Optional provider cancellation endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cancel_url: Option<String>,
    /// Private, credential-sanitized provider metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) raw_metadata: Option<Value>,
}

impl JobReceipt {
    /// Constructs an owned receipt for a specific provider, model and capability.
    pub fn new(
        id: String,
        provider: Provider,
        provider_model: String,
        operation: JobOperation,
    ) -> Result<Self, ModelError> {
        let receipt = Self {
            version: ReceiptVersion::V1,
            id,
            provider,
            provider_model,
            operation,
            status_url: None,
            response_url: None,
            cancel_url: None,
            raw_metadata: None,
        };
        receipt.check(&receipt.operation)?;
        Ok(receipt)
    }

    /// Borrows the remote job ID.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Borrows the issuing provider.
    pub fn provider(&self) -> &Provider {
        &self.provider
    }

    /// Borrows the exact issuing model.
    pub fn provider_model(&self) -> &str {
        &self.provider_model
    }

    /// Borrows the operation and its recovery context.
    pub fn operation(&self) -> &JobOperation {
        &self.operation
    }

    /// Borrows the saved provider status URL, if present.
    pub fn status_url(&self) -> Option<&str> {
        self.status_url.as_deref()
    }

    /// Borrows the saved provider result URL, if present.
    pub fn response_url(&self) -> Option<&str> {
        self.response_url.as_deref()
    }

    /// Borrows the saved provider cancellation URL, if present.
    pub fn cancel_url(&self) -> Option<&str> {
        self.cancel_url.as_deref()
    }

    /// Borrows private provider metadata for recovery.
    pub fn raw_metadata(&self) -> Option<&Value> {
        self.raw_metadata.as_ref()
    }

    /// Attaches the optional status url. The adapter must validate the destination against its binding before use.
    pub fn with_status_url(mut self, value: Option<String>) -> Self {
        self.status_url = value;
        self
    }

    /// Attaches the optional response url. The adapter must validate the destination against its binding before use.
    pub fn with_response_url(mut self, value: Option<String>) -> Self {
        self.response_url = value;
        self
    }

    /// Attaches the optional cancel url. The adapter must validate the destination against its binding before use.
    pub fn with_cancel_url(mut self, value: Option<String>) -> Self {
        self.cancel_url = value;
        self
    }

    /// Attaches the optional raw metadata. The adapter must sanitize provider metadata before saving.
    pub fn with_raw_metadata(mut self, value: Option<Value>) -> Self {
        self.raw_metadata = value;
        self
    }

    /// Verifies the issuing provider, exact model and capability before a provider read.
    /// The adapter remains responsible for checking origin and account.
    pub fn validate(
        &self,
        provider: &Provider,
        model: &str,
        operation: &JobOperation,
    ) -> Result<(), ModelError> {
        self.check(operation)?;
        if &self.provider != provider || self.provider_model != model {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "job provider or model mismatch",
            ));
        }
        Ok(())
    }

    /// Checks recovery data independently of provider binding.
    pub(crate) fn check(&self, operation: &JobOperation) -> Result<(), ModelError> {
        if self.id.trim().is_empty() || self.provider_model.trim().is_empty() {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "job ID and provider model must be nonblank",
            ));
        }
        if std::mem::discriminant(&self.operation) != std::mem::discriminant(operation) {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "job operation mismatch",
            ));
        }
        if matches!(
            self.operation,
            JobOperation::Music { count: Some(0) } | JobOperation::Image { count: Some(0), .. }
        ) {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "job receipt output count must be positive",
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for JobReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JobReceipt")
            .field("provider", &self.provider)
            .finish_non_exhaustive()
    }
}

/// Immediate typed output or an acknowledged job the caller can save.
#[must_use]
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "the caller takes ownership of the receipt on submission"
)]
pub enum Submission<T> {
    /// Direct provider operation completed.
    Complete(T),
    /// Queued provider accepted the request.
    Queued(JobReceipt),
}

impl<T> Submission<T> {
    /// Takes the receipt if the provider queued the work. Immediate results return None.
    pub fn into_receipt(self) -> Option<JobReceipt> {
        match self {
            Self::Queued(receipt) => Some(receipt),
            Self::Complete(_) => None,
        }
    }
}

/// One verified provider observation. Errors reading the job are returned separately.
#[must_use]
#[derive(Debug)]
pub enum JobStatus<T> {
    /// Accepted and waiting to execute.
    Queued {
        /// Queue position when supplied.
        queue_position: Option<u64>,
        /// Native Retry-After hint.
        retry_after: Option<String>,
    },
    /// Provider is executing the job.
    Running {
        /// Native Retry-After hint.
        retry_after: Option<String>,
    },
    /// Complete typed output.
    Succeeded(T),
    /// Provider confirmed terminal failure of this job.
    Failed(ModelError),
}

impl<T> JobStatus<T> {
    /// Completes a typed result download while forwarding pending states and provider failures.
    pub(crate) async fn finish<U, F: Future<Output = Result<U, ModelError>>>(
        self,
        decode: impl FnOnce(T) -> F,
    ) -> Result<JobStatus<U>, ModelError> {
        Ok(match self {
            Self::Succeeded(value) => JobStatus::Succeeded(decode(value).await?),
            Self::Queued {
                queue_position,
                retry_after,
            } => JobStatus::Queued {
                queue_position,
                retry_after,
            },
            Self::Running { retry_after } => JobStatus::Running { retry_after },
            Self::Failed(error) => JobStatus::Failed(error),
        })
    }
}

/// Classifies ambiguous post-dispatch failures while retaining transport and HTTP evidence.
pub(crate) fn submit_error(error: ModelError) -> ModelError {
    if matches!(
        error.kind(),
        ErrorKind::Transport
            | ErrorKind::Timeout
            | ErrorKind::InvalidResponse
            | ErrorKind::Deserialize
            | ErrorKind::Validation
    ) || error.http_status().is_some_and(|s| s >= 500 || s == 408)
    {
        error.classified(ErrorKind::AcceptanceUnknown)
    } else {
        error
    }
}
