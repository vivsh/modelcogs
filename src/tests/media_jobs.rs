//! Caller-side completion for bounded scripted provider fixtures.
use super::modelcogs::{
    JobStatus, ModelError, Submission,
    audio::{speech::*, transcription::*, voice::Voice, voice_clone::*, voice_design::*},
};

macro_rules! fixture {
    ($extension:ident,$backend:ident,$method:ident,$request:ty,$response:ty) => {
        pub(crate) trait $extension: $backend {
            /// Consumes the finite scripted status responses, propagating the original diagnostic.
            async fn $method(&self, request: &$request) -> Result<$response, ModelError> {
                let receipt = match self.submit(request, &::http::HeaderMap::new()).await? {
                    Submission::Complete(out) => return Ok(out),
                    Submission::Queued(job) => job,
                };
                for _ in 0..8 {
                    match self.poll(&receipt, &::http::HeaderMap::new()).await? {
                        JobStatus::Succeeded(out) => return Ok(out),
                        JobStatus::Failed(error) => return Err(error),
                        JobStatus::Running { .. } | JobStatus::Queued { .. } => {}
                    }
                }
                panic!("fixture exceeded scripted checks")
            }
        }
        impl<T: $backend> $extension for T {}
    };
}
fixture!(
    SpeechFixture,
    SpeechBackend,
    finish_speech,
    SpeechRequest,
    SpeechResponse
);
fixture!(
    TranscriptionFixture,
    TranscriptionBackend,
    finish_transcription,
    TranscriptionRequest,
    TranscriptionResponse
);
fixture!(
    DesignFixture,
    VoiceDesignBackend,
    finish_design,
    VoiceDesignRequest,
    VoiceDesignResponse
);
fixture!(
    CloneFixture,
    VoiceCloneBackend,
    finish_clone,
    VoiceCloneRequest,
    Voice
);
