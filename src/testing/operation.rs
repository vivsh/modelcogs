//! Operation identities shared by the script and mock backends.
use std::fmt;

macro_rules! operations {
    ($( $(#[$attr:meta])* $variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(super) enum Operation {
            External(&'static str, std::any::TypeId),
            $( $(#[$attr])* $variant, )+
        }

        impl Operation {
            pub(super) fn name(self) -> &'static str {
                match self {
                    Self::External(name,_) => name,
                    $( $(#[$attr])* Self::$variant => $name, )+
                }
            }
        }
    };
}
operations!(
    LlmOpen => "llm.open",
    LlmExecute => "llm.execute",
    LlmStream => "llm.stream",
    LlmEstimateTokens => "llm.estimate_tokens",
    LlmCountTokens => "llm.count_tokens",
    LlmEstimateContentTokens => "llm.estimate_content_tokens",
    LlmCountContentTokens => "llm.count_content_tokens",
    EmbeddingsOpen => "embeddings.open",
    EmbeddingsEmbed => "embeddings.embed",
    ImageOpen => "image.open",
    ImageValidate => "image.validate",
    ImageGenerate => "image.generate",
    ImageSubmit => "image.submit",
    ImagePoll => "image.poll",
    VideoOpen => "video.open",
    VideoValidate => "video.validate",
    VideoSubmit => "video.submit",
    VideoPoll => "video.poll",
    VideoWebhook => "video.webhook",
    SpeechOpen => "speech.open",
    SpeechValidate => "speech.validate",
    SpeechSubmit => "speech.submit",
    SpeechPoll => "speech.poll",
    SttOpen => "transcription.open",
    SttValidate => "transcription.validate",
    SttSubmit => "transcription.submit",
    SttPoll => "transcription.poll",
    SoundOpen => "sound.open",
    SoundValidate => "sound.validate",
    SoundSubmit => "sound.submit",
    SoundPoll => "sound.poll",
    MusicOpen => "music.open",
    MusicValidate => "music.validate",
    MusicSubmit => "music.submit",
    MusicPoll => "music.poll",
    VoiceDesignOpen => "voice_design.open",
    VoiceDesignValidate => "voice_design.validate",
    VoiceDesignSubmit => "voice_design.submit",
    VoiceDesignPoll => "voice_design.poll",
    VoiceDesignRegister => "voice_design.register",
    VoiceCloneOpen => "voice_clone.open",
    VoiceCloneValidate => "voice_clone.validate",
    VoiceCloneSubmit => "voice_clone.submit",
    VoiceClonePoll => "voice_clone.poll",
    BillingFetch => "billing.fetch",
    WebhookVerify => "webhook.verify",
    MediaUpload => "media.upload",
    #[cfg(feature = "local-face-detection")]
    FaceDetectionOpen => "face_detection.open",
    #[cfg(feature = "local-face-detection")]
    FaceDetectionExecute => "face_detection.execute",
    #[cfg(feature = "local-pose")]
    HeadPoseOpen => "head_pose.open",
    #[cfg(feature = "local-pose")]
    HeadPoseExecute => "head_pose.execute",
    #[cfg(feature = "local-pose")]
    BodyPoseOpen => "body_pose.open",
    #[cfg(feature = "local-pose")]
    BodyPoseExecute => "body_pose.execute",
    #[cfg(feature = "local-object-detection")]
    ObjectDetectionOpen => "object_detection.open",
    #[cfg(feature = "local-object-detection")]
    ObjectDetectionExecute => "object_detection.execute",
);

impl Operation {
    pub(super) fn is_synchronous(self) -> bool {
        matches!(
            self,
            Self::LlmEstimateTokens | Self::LlmEstimateContentTokens
        )
    }
}
impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
