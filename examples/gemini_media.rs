//! Shared Gemini credentials for chat, transcription, synthesis and image generation.
//! Running this example only constructs clients; no provider generation is performed.
use modelcogs::ModelError;
use modelcogs::audio::{
    stt::{SttOptions, SttRequest},
    tts::{TtsOptions, TtsRequest},
    voice::Voice,
};
use modelcogs::images::{ImageOptions, ImageRequest};
use modelcogs::llm::LlmOptions;

/// Constructs independent model-bound clients using the same GEMINI_API_KEY environment default.
#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let _chat = LlmOptions::default()
        .create("gemini:///gemini-3.8-flash")
        .await?;
    let _stt = SttOptions::default()
        .create("gemini:///gemini-3.8-flash")
        .await?;
    let _tts = TtsOptions::default()
        .create("gemini:///gemini-3.8-flash-tts")
        .await?;
    let _images = ImageOptions::default()
        .create("gemini:///gemini-3.1-flash-image")
        .await?;
    println!("Constructed Gemini clients; no generation requested.");
    Ok(())
}

/// Demonstrates paid operations for consumer integration; main deliberately does not invoke this.
/// Requires encoded audio with the supplied MIME type and explicit permission to generate remotely.
pub async fn generate_media(mime: String, audio: Vec<u8>) -> Result<(), ModelError> {
    let stt = SttOptions::default()
        .create("gemini:///gemini-3.8-flash")
        .await?;
    let modelcogs::Submission::Complete(transcript) =
        stt.submit(&SttRequest::new(mime, audio)).await?
    else {
        return Err(ModelError::new(
            modelcogs::ErrorKind::InvalidResponse,
            "expected direct Gemini transcription",
        ));
    };
    let tts = TtsOptions::default()
        .create("gemini:///gemini-3.8-flash-tts")
        .await?;
    let modelcogs::Submission::Complete(speech) = tts
        .submit(
            &TtsRequest::new(transcript.text.into())
                .with_voice(Voice::id("gemini", "Kore"))
                .with_language("en-IN".into())
                .with_instructions("Speak warmly".into()),
        )
        .await?
    else {
        return Err(ModelError::new(
            modelcogs::ErrorKind::InvalidResponse,
            "expected direct Gemini speech",
        ));
    };
    let images = ImageOptions::default()
        .create("gemini:///gemini-3.1-flash-image")
        .await?;
    let image = images
        .generate_image(
            &ImageRequest::new("A blue bird in a quiet garden".into()).with_size("1K".into()),
        )
        .await?;
    println!(
        "{} bytes of {}, {} image(s)",
        speech.data.len(),
        speech.mime_type,
        image.images.len()
    );
    Ok(())
}
