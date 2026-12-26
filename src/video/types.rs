use crate::audio::generation::AudioData;

use crate::images::{Canvas, ImageData, ResolutionTier};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Explicit operation inputs; typed variants require compatible endpoints.
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoInput {
    /// Generate a shot from the required request prompt.
    #[default]
    TextToVideo,
    /// Animate a starting composition, optionally ending at a specified frame.
    ImageToVideo {
        /// Opening frame, not merely a character identity reference.
        start_image: ImageData,
        /// Closing frame when supported by the endpoint.
        end_image: Option<ImageData>,
    },
    /// Generate a performance driven by the supplied recording.
    SpeechToVideo {
        /// Optional portrait for models that condition the performance on an image.
        image: Option<ImageData>,
        /// The recording that drives the performance.
        audio: AudioData,
    },
    /// Transform the supplied video, optionally using a separate audio track.
    VideoToVideo {
        /// Source to edit. Guidance clips belong in the request's references.
        video: VideoData,
        /// Input recording for routes supporting audio-driven editing.
        audio: Option<AudioData>,
    },
    /// Extend an existing video by appending a new segment.
    ExtendVideo {
        /// Source clip to continue.
        video: VideoData,
    },
    /// Generate a multi-person performance from positional audio tracks.
    DialogueToVideo {
        /// Visual input.
        source: DialogueSource,
        /// Tracks in the configured spatial order.
        tracks: Vec<AudioData>,
        /// Playback timing for the tracks.
        order: DialogueOrder,
    },
    /// Prompt with the ordered guidance supplied on the request.
    ReferenceToVideo,
    /// Transfer a driving performance to a character image.
    MotionTransfer {
        /// Character appearance and composition.
        character_image: ImageData,
        /// Recording supplying movement/performance.
        driving_video: VideoData,
    },
    /// Synchronize an existing video's visible speech with an audio track.
    LipSync {
        /// Source video; ModelCogs does not inspect its duration.
        video: VideoData,
        /// Encoded audio or a URL; ModelCogs does not inspect its duration.
        audio: AudioData,
        /// Explicit model selection; provider pricing may differ.
        model: LipSyncModel,
        /// Explicit provider policy for mismatched durations.
        sync_mode: LipSyncMode,
    },
    /// Native input without portable model validation or field mapping.
    Native {
        /// Object payload overriding client defaults and request configuration.
        payload: Value,
    },
}

/// Visual source for a multi-speaker performance.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
#[non_exhaustive]
pub enum DialogueSource {
    /// Animate a still image.
    Image(ImageData),
    /// Drive an existing video.
    Video(VideoData),
}

/// Playback order for positional dialogue tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DialogueOrder {
    /// Play the tracks concurrently.
    Simultaneous,
    /// Play in track order.
    Sequential,
    /// Play in reverse track order.
    ReverseSequential,
}

/// Whether interleaving between reference modalities is significant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReferenceOrder {
    /// Preserve the complete sequence of references.
    #[default]
    Ordered,
    /// Preserve order within each modality; different modalities may be grouped.
    PerKind,
}

impl ReferenceOrder {
    fn is_ordered(&self) -> bool {
        *self == Self::Ordered
    }
}

/// Ordered guidance independent of primary frames, speech and edit sources.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoReference {
    /// Appearance or composition guidance.
    Image(ImageData),
    /// Video guidance, distinct from a motion-transfer driver or an extension source.
    Video(VideoData),
    /// Sound or voice guidance, distinct from the recording driving a performance.
    Audio(AudioData),
}

/// Model used by the Fal Sync Lipsync v2 endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LipSyncModel {
    /// Fal's lipsync-2 model.
    Standard,
    /// Fal's lipsync-2-pro model.
    Pro,
}

/// Fal's policy for input durations that do not match.
/// The provider determines exact timing; ModelCogs does not inspect input duration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LipSyncMode {
    /// Provider cut_off policy.
    CutOff,
    /// Provider loop policy.
    Loop,
    /// Provider bounce policy.
    Bounce,
    /// Provider silence policy.
    Silence,
    /// Provider remap policy.
    Remap,
}

/// Caller-owned generation request; ModelCogs does not upload files or retain inputs.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VideoRequest {
    /// The selected route determines whether a prompt is required, optional or forbidden.
    pub(crate) prompt: String,
    /// Generation operation and its media.
    pub(crate) input: VideoInput,
    /// Ordered guidance shared by input modes that support it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) references: Vec<VideoReference>,
    #[serde(default, skip_serializing_if = "ReferenceOrder::is_ordered")]
    pub(crate) reference_order: ReferenceOrder,
    /// Optional HTTPS completion callback, transported outside model input.
    pub(crate) webhook_url: Option<String>,
    /// Object-shaped native controls overriding client defaults.
    pub(crate) provider_config: Option<Value>,
    /// Portable output controls for this call.
    #[serde(default, skip_serializing_if = "VideoSettings::is_empty")]
    pub(crate) settings: VideoSettings,
}

/// Per-request output requirements. Omitted settings use the model defaults.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration_seconds: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    canvas: Option<Canvas>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generate_audio: Option<bool>,
}

impl VideoSettings {
    /// Requests a positive duration in whole seconds.
    pub fn with_duration_seconds(mut self, seconds: u32) -> Self {
        self.duration_seconds = Some(seconds);
        self
    }
    /// Returns the requested duration, if set.
    pub fn duration_seconds(&self) -> Option<u32> {
        self.duration_seconds
    }
    /// Requests exact output dimensions or a width-to-height ratio.
    pub fn with_canvas(mut self, canvas: Canvas) -> Self {
        self.canvas = Some(canvas);
        self
    }
    /// Borrows the requested canvas.
    pub fn canvas(&self) -> Option<&Canvas> {
        self.canvas.as_ref()
    }
    pub(crate) fn geometry(&self) -> Option<&Canvas> {
        self.canvas().filter(|canvas| canvas.has_geometry())
    }
    pub(crate) fn resolution(&self) -> Option<&ResolutionTier> {
        self.canvas().and_then(Canvas::resolution)
    }

    /// Explicitly enables or disables provider-generated audio.
    pub fn with_generate_audio(mut self, generate: bool) -> Self {
        self.generate_audio = Some(generate);
        self
    }
    /// Returns the requested audio behavior, including explicit silence.
    pub fn generate_audio(&self) -> Option<bool> {
        self.generate_audio
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.duration_seconds.is_none() && self.canvas.is_none() && self.generate_audio.is_none()
    }
}

/// Encoded video or remote location, usable as input or caller-owned output.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoData {
    /// Complete video encoding carried as bytes.
    Bytes {
        /// Parameter-free video MIME type.
        mime_type: String,
        /// Encoded file bytes.
        data: Vec<u8>,
    },
    /// HTTP(S) location; input media is not downloaded by ModelCogs.
    Url {
        /// Location of encoded video.
        url: String,
    },
    /// Complete encoded video in standard base64.
    Base64 {
        /// Parameter-free video MIME type.
        mime_type: String,
        /// Standard base64 without a data-URI prefix.
        data: String,
    },
}

impl VideoData {
    /// Borrows bytes or decodes inline Base64. A URL requires an explicit download.
    pub fn inline_bytes(&self) -> Result<(&str, std::borrow::Cow<'_, [u8]>), crate::ModelError> {
        use crate::core::media;
        match self {
            Self::Bytes { mime_type, data } => {
                media::inline_bytes(mime_type, std::borrow::Cow::Borrowed(data), "video/")
            }
            Self::Base64 { mime_type, data } => media::decode_inline(mime_type, data, "video/"),
            Self::Url { .. } => Err(media::hosted_inline_error()),
        }
    }
}

/// Generated media; downloading and persistence belong to the caller.
#[derive(Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct VideoResponse {
    /// Nonempty media for a successful adapter result.
    pub videos: Vec<VideoData>,
    /// Native result/envelope, potentially containing private data and signed URLs.
    pub raw_metadata: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider: Option<crate::Provider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<crate::TokenUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_cost: Option<crate::ProviderCost>,
}

/// Remote state snapshot; the caller owns transitions and reconciliation.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoEventStatus {
    /// Accepted but not executing.
    Queued {
        /// Provider-reported position when available.
        queue_position: Option<u64>,
        /// Native queue metadata.
        raw_metadata: Option<Value>,
    },
    /// Execution in progress.
    Running {
        /// Native execution metadata.
        raw_metadata: Option<Value>,
    },
    /// Generation completed with usable output.
    Succeeded {
        /// Generated media and provider evidence.
        response: VideoResponse,
    },
    /// Provider-reported failure, not a local polling/verification error.
    Failed {
        /// Failure message, potentially containing private user text.
        message: String,
        /// Native failure evidence.
        raw_metadata: Option<Value>,
    },
}

/// Authenticated notification; authorization and deduplication remain caller-owned.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VideoEvent {
    /// Stable ID to match against the caller's provider/model/account record.
    pub job_id: String,
    /// Serializable provider callback payload.
    pub status: VideoEventStatus,
}

impl VideoRequest {
    /// Requests the clip duration in seconds.
    pub fn with_duration_seconds(mut self, seconds: u32) -> Self {
        self.settings = self.settings.with_duration_seconds(seconds);
        self
    }
    /// Requests output geometry.
    pub fn with_canvas(mut self, canvas: Canvas) -> Self {
        self.settings = self.settings.with_canvas(canvas);
        self
    }
    /// Selects whether to generate an audio track.
    pub fn with_generate_audio(mut self, enabled: bool) -> Self {
        self.settings = self.settings.with_generate_audio(enabled);
        self
    }

    /// Checks common portable invariants before calling a backend.
    pub(crate) fn validate_settings(&self) -> Result<(), crate::ModelError> {
        use crate::{ErrorKind::Validation, ModelError};
        if matches!(&self.input, VideoInput::ReferenceToVideo) && self.references.is_empty() {
            return Err(ModelError::new(
                Validation,
                "reference-to-video requires at least one reference",
            ));
        }
        if matches!(&self.input, VideoInput::DialogueToVideo { tracks, .. } if tracks.len() < 2) {
            return Err(ModelError::new(
                Validation,
                "dialogue requires at least two driving tracks",
            ));
        }
        if !self.references.is_empty() && matches!(self.input, VideoInput::Native { .. }) {
            return Err(ModelError::new(
                Validation,
                "request references conflict with a native payload or an existing reference list",
            ));
        }
        if self.settings.duration_seconds() == Some(0) {
            return Err(ModelError::new(
                Validation,
                "video duration must be positive",
            ));
        }
        if let Some(canvas) = self.settings.canvas() {
            canvas.validate()?;
            if matches!(canvas, Canvas::NativeSize { .. }) {
                return Err(ModelError::new(
                    Validation,
                    "video requires a portable canvas",
                ));
            }
        }
        if matches!(self.input, VideoInput::Native { .. }) && !self.settings.is_empty() {
            return Err(ModelError::new(
                Validation,
                "use native controls with a Native video input",
            ));
        }
        Ok(())
    }

    /// Constructs required values; optional controls start unset.
    pub fn new(prompt: impl Into<String>, input: VideoInput) -> Self {
        Self {
            prompt: prompt.into(),
            input,
            references: Vec::new(),
            reference_order: ReferenceOrder::default(),
            webhook_url: None,
            provider_config: None,
            settings: VideoSettings::default(),
        }
    }
    /// Borrows the prompt.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }
    /// Borrows the operation and its media roles.
    pub fn input(&self) -> &VideoInput {
        &self.input
    }
    /// Appends one guidance asset in prompt order. Unsupported combinations fail before dispatch.
    pub fn with_reference(mut self, reference: VideoReference) -> Self {
        self.references.push(reference);
        self
    }

    /// Explicitly permits grouping across modalities when PerKind is selected.
    pub fn with_reference_order(mut self, order: ReferenceOrder) -> Self {
        self.reference_order = order;
        self
    }

    /// Returns the caller's reference order requirement.
    pub fn reference_order(&self) -> ReferenceOrder {
        self.reference_order
    }

    /// Replaces the ordered reference list.
    pub fn with_references(mut self, references: impl IntoIterator<Item = VideoReference>) -> Self {
        self.references = references.into_iter().collect();
        self
    }

    /// Borrows all guidance in caller order.
    pub fn references(&self) -> &[VideoReference] {
        &self.references
    }

    /// Existing provider contracts allow guidance only on a prompt without a primary media input.
    pub(crate) fn standalone_references(&self) -> Result<&[VideoReference], crate::ModelError> {
        if !self.references().is_empty()
            && !matches!(
                self.input,
                VideoInput::TextToVideo | VideoInput::ReferenceToVideo
            )
        {
            return Err(crate::ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this route cannot combine references with a primary media input",
            ));
        }
        Ok(self.references())
    }

    /// Returns the optional per-submission callback.
    pub fn webhook_url(&self) -> Option<&str> {
        self.webhook_url.as_deref()
    }
    /// Borrows the native request overrides.
    pub fn provider_config(&self) -> Option<&Value> {
        self.provider_config.as_ref()
    }
    /// Replaces the portable output requirements.
    pub fn with_settings(mut self, settings: VideoSettings) -> Self {
        self.settings = settings;
        self
    }
    /// Borrows the portable output requirements.
    pub fn settings(&self) -> &VideoSettings {
        &self.settings
    }
    /// Requests a completion callback. Submission validates the URL and backend support.
    pub fn with_webhook_url(mut self, value: impl Into<String>) -> Self {
        self.webhook_url = Some(value.into());
        self
    }
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl VideoResponse {
    pub(crate) fn checked(self) -> Result<Self, crate::ModelError> {
        use crate::{ErrorKind, ModelError, core::media};
        let result = if self.videos.is_empty() {
            Err(ModelError::new(
                ErrorKind::InvalidResponse,
                "video result is empty",
            ))
        } else {
            self.videos
                .iter()
                .try_for_each(|video| media::video(video, true).map(drop))
        };
        result.map_err(|error| {
            media::output_error(error, &self, self.raw_metadata.as_ref(), "video generation")
        })?;
        Ok(self)
    }

    /// Borrows all results in provider order.
    pub fn videos(&self) -> &[VideoData] {
        &self.videos
    }

    /// Borrows the sole result and reports any unexpected output count.
    pub fn single_video(&self) -> Result<&VideoData, crate::ModelError> {
        match self.videos.as_slice() {
            [value] => Ok(value),
            _ => Err(crate::ModelError::new(
                crate::ErrorKind::InvalidResponse,
                "expected exactly one video result",
            )),
        }
    }

    /// Constructs required values; optional controls start unset.
    pub fn new(videos: Vec<VideoData>) -> Self {
        Self {
            videos,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Sets `raw_metadata` for this value.
    pub fn with_raw_metadata(mut self, value: Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}

impl VideoEvent {
    /// Constructs required values; optional controls start unset.
    pub fn new(job_id: String, status: VideoEventStatus) -> Self {
        Self { job_id, status }
    }
}

crate::core::debug::private_debug!(
    VideoData,
    VideoInput,
    VideoRequest,
    VideoResponse,
    VideoEvent,
    VideoEventStatus
);
