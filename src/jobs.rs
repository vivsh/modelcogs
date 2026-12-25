//! Receipts and outcomes for caller-owned provider jobs.

#[cfg(feature = "testing")]
use crate::ErrorKind;
use crate::{ModelError, Provider};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// Capability that issued a receipt. Voice decoders retain only required source text.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(from = "OperationWire", into = "OperationWire")]
pub enum JobOperation {
    /// Speech synthesis or voice conversion.
    Speech,
    /// Speech transcription.
    Transcription,
    /// Voice preview and the transcript supplied at submission, when needed.
    VoiceDesign {
        /// Exact preview words.
        transcript: Option<String>,
    },
    /// Voice identity and the reference words required for conditioning, when needed.
    VoiceClone {
        /// Exact reference words where required by the model.
        transcript: Option<String>,
        /// Caller-supplied provider voice identifier when needed to resume cloning.
        voice_id: Option<String>,
    },
    /// Music generation.
    Music {
        /// Requested number of tracks retained for completion checks.
        count: Option<u32>,
    },
    /// Sound effects generation.
    Sound,
    /// Image generation. Retain only the output checks needed after a restart.
    Image {
        /// Requested number of outputs, if specified.
        count: Option<u32>,
        /// Requested encoding, checked when inline MIME information is available.
        format: Option<crate::images::ImageFormat>,
    },
    /// Video generation.
    Video,
}

// Preserve the historical unit string "music" while storing explicit output counts.
#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum OperationWire {
    Counted(CountedOperation),
    Legacy(LegacyOperation),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CountedOperation {
    Music { count: u32 },
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum LegacyOperation {
    Speech,
    Transcription,
    VoiceDesign {
        transcript: Option<String>,
    },
    VoiceClone {
        transcript: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voice_id: Option<String>,
    },
    Music,
    Sound,
    Image {
        count: Option<u32>,
        format: Option<crate::images::ImageFormat>,
    },
    Video,
}

impl From<JobOperation> for OperationWire {
    fn from(op: JobOperation) -> Self {
        Self::Legacy(match op {
            JobOperation::Speech => LegacyOperation::Speech,
            JobOperation::Transcription => LegacyOperation::Transcription,
            JobOperation::VoiceDesign { transcript } => LegacyOperation::VoiceDesign { transcript },
            JobOperation::VoiceClone {
                transcript,
                voice_id,
            } => LegacyOperation::VoiceClone {
                transcript,
                voice_id,
            },
            JobOperation::Music { count: Some(count) } => {
                return Self::Counted(CountedOperation::Music { count });
            }
            JobOperation::Music { count: None } => LegacyOperation::Music,
            JobOperation::Sound => LegacyOperation::Sound,
            JobOperation::Image { count, format } => LegacyOperation::Image { count, format },
            JobOperation::Video => LegacyOperation::Video,
        })
    }
}

impl From<OperationWire> for JobOperation {
    fn from(op: OperationWire) -> Self {
        match op {
            OperationWire::Counted(CountedOperation::Music { count }) => {
                Self::Music { count: Some(count) }
            }
            OperationWire::Legacy(legacy) => match legacy {
                LegacyOperation::Speech => Self::Speech,
                LegacyOperation::Transcription => Self::Transcription,
                LegacyOperation::VoiceDesign { transcript } => Self::VoiceDesign { transcript },
                LegacyOperation::VoiceClone {
                    transcript,
                    voice_id,
                } => Self::VoiceClone {
                    transcript,
                    voice_id,
                },
                LegacyOperation::Music => Self::Music { count: None },
                LegacyOperation::Sound => Self::Sound,
                LegacyOperation::Image { count, format } => Self::Image { count, format },
                LegacyOperation::Video => Self::Video,
            },
        }
    }
}

/// Serializable job correlation. Restore only from a trusted private store.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct JobReceipt {
    /// Remote job ID.
    pub id: String,
    /// Issuing provider.
    pub provider: Provider,
    /// Exact model used for submission.
    pub provider_model: String,
    /// Issuing capability and operation-specific decoding context.
    pub operation: JobOperation,
    /// Optional provider status endpoint.
    pub status_url: Option<String>,
    /// Optional provider result endpoint.
    pub response_url: Option<String>,
    /// Optional provider cancellation endpoint.
    pub cancel_url: Option<String>,
    /// Private, credential-sanitized provider metadata.
    pub raw_metadata: Option<Value>,
}

impl JobReceipt {
    /// Constructs an owned receipt for a specific provider, model and capability.
    pub fn new(
        id: String,
        provider: Provider,
        provider_model: String,
        operation: JobOperation,
    ) -> Self {
        Self {
            id,
            provider,
            provider_model,
            operation,
            status_url: None,
            response_url: None,
            cancel_url: None,
            raw_metadata: None,
        }
    }

    /// Verifies the receipt belongs to this provider, model and operation before network I/O.
    #[cfg(feature = "testing")]
    pub(crate) fn validate(
        &self,
        provider: Provider,
        model: &str,
        op: &JobOperation,
    ) -> Result<(), ModelError> {
        if matches!(self.operation, JobOperation::Music { count: Some(0) }) {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "music receipt output count must be positive",
            ));
        }
        if self.provider != provider
            || self.provider_model != model
            || std::mem::discriminant(&self.operation) != std::mem::discriminant(op)
        {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "job provider, model or operation mismatch",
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

/// One verified provider observation. Errors reading the job are returned separately.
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
