//! Portable speech and audio generation contracts exercised through registry-selected mappings.
#[path = "../src/providers/fal/tests/http.rs"]
mod wire;

use modelcogs::audio::{
    generation::{AudioData, AudioInput, AudioResponse},
    music::{
        MusicBackend, MusicClient, MusicDuration, MusicOptions, MusicRequest, MusicSettings,
        MusicTranslator,
    },
    sound::{SoundOptions, SoundRequest, SoundTranslator},
    speech::{SpeechInput, SpeechOptions, SpeechRequest, SpeechTranslator},
    transcription::{TranscriptionRequest, TranscriptionSettings, TranscriptionTranslator},
    voice::Voice,
};
use modelcogs::registry::{InputFields, Translator};
use modelcogs::{ErrorKind, JobReceipt, ModelError, Submission};
use serde_json::{Value, json};

const ENV: &str = "MODELCOGS_AUDIO_INPUT_FIXTURE";

fn isolated(name: &str) -> bool {
    if std::env::var(ENV).as_deref() == Ok("fixture") {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(ENV, "fixture")
            .status()
            .unwrap()
            .success()
    );
    false
}

fn route(base: &str, model: &str) -> String {
    format!("fal:///{model}?base_url={base}&api_key_env={ENV}")
}

fn audio(name: &str) -> AudioData {
    AudioData::Url {
        url: format!("https://media.example/{name}.wav"),
    }
}

fn body(wire: &str) -> Value {
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn map<R>(translator: &impl Translator<R>, req: &R) -> Result<Value, ModelError> {
    let mut fields = InputFields::default();
    translator.translate("fixture", req, &mut fields)?;
    Ok(Value::Object(fields.finish()?))
}

#[test]
fn audio_requests_restore_exactly() {
    let speech = json!({"input":{"type":"text_to_speech","text":"hello"},"voice":null,"format":null,"language":null,"instructions":null,"provider_config":null});
    let restored: SpeechRequest = serde_json::from_value(speech.clone()).unwrap();
    assert!(matches!(restored.input(),SpeechInput::TextToSpeech{text} if text=="hello"));
    assert_eq!(serde_json::to_value(restored).unwrap(), speech);
    let music = json!({"prompt":"jazz","provider_config":null});
    let sound = json!({"prompt":"rain","provider_config":null});
    let m: MusicRequest = serde_json::from_value(music.clone()).unwrap();
    let s: SoundRequest = serde_json::from_value(sound.clone()).unwrap();
    assert!(matches!(m.input(), AudioInput::TextToAudio));
    assert!(m.references().is_empty());
    assert_eq!(serde_json::to_value(m).unwrap(), music);
    assert_eq!(serde_json::to_value(s).unwrap(), sound);
}

#[tokio::test]
async fn registered_audio_roles_and_references_reach_queue() {
    if !isolated("registered_audio_roles_and_references_reach_queue") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(wire::ack("studio/speech")),
        wire::json(wire::ack("studio/sound")),
        wire::json(wire::ack("studio/music")),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_speech_translator(
            "fal:///studio/speech/**",
            SpeechTranslator::convert("source").with_voice("target"),
        )
        .unwrap()
        .with_sound_translator(
            "fal:///studio/sound/**",
            SoundTranslator::edit("description", "source").with_audio_references("guides"),
        )
        .unwrap()
        .with_music_translator(
            "fal:///studio/music/**",
            MusicTranslator::generate("prompt")
                .with_lyrics("lyrics")
                .with_audio_references("refs")
                .with_duration_milliseconds("duration_ms"),
        )
        .unwrap();
    let speech = registry
        .speech_with(&route(&base, "studio/speech/v1"), SpeechOptions::default())
        .await
        .unwrap();
    let source = SpeechRequest::new(SpeechInput::SpeechToSpeech {
        audio: audio("spoken"),
    })
    .with_voice(Voice::id("fal/studio/speech/v1", "speaker"));
    assert!(matches!(
        speech.submit(&source).await.unwrap(),
        Submission::Queued(_)
    ));
    assert_eq!(
        body(&wires.try_recv().unwrap()),
        json!({"source":"https://media.example/spoken.wav","target":"speaker"})
    );
    let sound = registry
        .sound_with(&route(&base, "studio/sound/v1"), SoundOptions::default())
        .await
        .unwrap();
    let request = SoundRequest::new("Distant rain")
        .with_input(AudioInput::AudioToAudio {
            audio: audio("original"),
        })
        .with_reference(audio("first"))
        .with_reference(audio("second"));
    let request: SoundRequest =
        serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
    assert!(matches!(
        sound.submit(&request).await.unwrap(),
        Submission::Queued(_)
    ));
    assert_eq!(
        body(&wires.try_recv().unwrap()),
        json!({"description":"Distant rain","source":"https://media.example/original.wav","guides":["https://media.example/first.wav","https://media.example/second.wav"]})
    );
    let music = registry
        .music_with(&route(&base, "studio/music/v1"), MusicOptions::default())
        .await
        .unwrap();
    let request = MusicRequest::new("A lullaby")
        .with_lyrics(
            "पहली पंक्ति
दूसरी पंक्ति",
        )
        .with_reference(audio("melody"))
        .with_reference(audio("instrument"))
        .with_settings(MusicSettings::default().with_duration(MusicDuration::TargetSeconds(12.25)));
    assert!(matches!(
        music.submit(&request).await.unwrap(),
        Submission::Queued(_)
    ));
    assert_eq!(
        body(&wires.try_recv().unwrap()),
        json!({"prompt":"A lullaby","lyrics":"पहली पंक्ति
दूसरी पंक्ति","refs":["https://media.example/melody.wav","https://media.example/instrument.wav"],"duration_ms":12250})
    );
    assert!(wires.try_recv().is_err());
}

#[test]
fn translators_preserve_controls_and_reject_unsupported_roles() {
    let music = MusicRequest::new("Jazz")
        .with_settings(MusicSettings::default().with_duration(MusicDuration::MaxSeconds(30.0)));
    assert_eq!(
        map(
            &MusicTranslator::generate("text").with_duration("duration"),
            &music
        )
        .unwrap_err()
        .kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        map(
            &MusicTranslator::generate("text").with_max_duration("limit"),
            &music
        )
        .unwrap(),
        json!({"text":"Jazz","limit":30.0})
    );
    let hint = MusicRequest::new("Jazz").with_settings(
        MusicSettings::default().with_duration(MusicDuration::PromptHintSeconds(8.0)),
    );
    assert!(
        map(
            &MusicTranslator::generate("text").with_prompt_duration(),
            &hint
        )
        .unwrap()["text"]
            .as_str()
            .unwrap()
            .contains("8 seconds")
    );
    assert_eq!(
        map(
            &MusicTranslator::generate("text").with_lyrics("lyrics"),
            &MusicRequest::new("Jazz")
                .with_lyrics("Hi")
                .with_instrumental(true)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Validation
    );
    let native = json!({"instrumental_only": true});
    let mut fields = InputFields::new(Some(&native), None).unwrap();
    assert_eq!(
        MusicTranslator::generate("prompt")
            .with_lyrics("lyrics")
            .with_instrumental("instrumental_only")
            .translate(
                "fixture",
                &MusicRequest::new("Jazz").with_lyrics("Hi"),
                &mut fields
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    assert_eq!(
        map(
            &SoundTranslator::generate("prompt"),
            &SoundRequest::new("effect").with_reference(audio("guide"))
        )
        .unwrap_err()
        .kind(),
        ErrorKind::UnsupportedCapability
    );
    let bad = SpeechRequest::new(SpeechInput::SpeechToSpeech {
        audio: AudioData::Base64 {
            mime_type: "audio/wav".into(),
            data: "bad!".into(),
        },
    });
    assert_eq!(
        map(&SpeechTranslator::convert("source"), &bad)
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    let stt = TranscriptionRequest::new(modelcogs::audio::generation::AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: b"abc".to_vec(),
    })
    .with_settings(TranscriptionSettings::default().with_language("hi"));
    assert_eq!(
        map(
            &TranscriptionTranslator::transcribe("recording").with_language("language"),
            &stt
        )
        .unwrap(),
        json!({"recording":"data:audio/wav;base64,YWJj","language":"hi"})
    );
}

#[cfg(feature = "builtin-catalog")]
#[tokio::test]
async fn unsupported_and_conflicting_inputs_fail_before_dispatch() {
    if !isolated("unsupported_and_conflicting_inputs_fail_before_dispatch") {
        return;
    }
    let (base, wires) = wire::serve(vec![wire::json(json!({}))]);
    let plain = MusicOptions::default()
        .create(&route(&base, "fal-ai/elevenlabs/music"))
        .await
        .unwrap();
    for req in [
        MusicRequest::new("Jazz").with_reference(audio("reference")),
        MusicRequest::new("Jazz").with_lyrics("words"),
    ] {
        assert_eq!(
            plain.validate(&req).unwrap_err().kind(),
            ErrorKind::UnsupportedCapability
        );
        assert_eq!(
            plain.submit(&req).await.unwrap_err().kind(),
            ErrorKind::UnsupportedCapability
        );
    }
    let minimax = MusicOptions::default()
        .create(&route(&base, "minimax/music-3"))
        .await
        .unwrap();
    let conflict = MusicRequest::new("Jazz")
        .with_lyrics("words")
        .with_provider_config(json!({"lyrics":"native"}));
    assert_eq!(
        minimax.submit(&conflict).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    let tts = SpeechOptions::default()
        .create(&route(&base, "fal-ai/kokoro/american-english"))
        .await
        .unwrap();
    let edit = SpeechRequest::new(SpeechInput::SpeechToSpeech {
        audio: audio("source"),
    });
    assert_eq!(
        tts.submit(&edit).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(wires.try_recv().is_err());
}

#[cfg(feature = "builtin-catalog")]
#[tokio::test]
async fn built_in_typed_lyrics_reach_minimax() {
    if !isolated("built_in_typed_lyrics_reach_minimax") {
        return;
    }
    let (base, wires) = wire::serve(vec![wire::json(wire::ack("minimax/music-3"))]);
    let client = MusicOptions::default()
        .create(&route(&base, "minimax/music-3"))
        .await
        .unwrap();
    let request = MusicRequest::new("Soft guitar").with_lyrics(
        "One
Two",
    );
    let Submission::Queued(job) = client.submit(&request).await.unwrap() else {
        panic!("expected receipt")
    };
    assert_eq!(job.provider_model(), "minimax/music-3");
    assert_eq!(
        body(&wires.try_recv().unwrap())["lyrics"],
        "One
Two"
    );
}

struct DirectMusic;
impl MusicBackend for DirectMusic {
    async fn submit(
        &self,
        _: &MusicRequest,
        _headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, ModelError> {
        Ok(Submission::Complete(AudioResponse::new(audio("finished"))))
    }
}
#[tokio::test]
async fn direct_music_uses_the_common_submission_contract() {
    let client = MusicClient::from_backend(DirectMusic);
    assert!(matches!(
        client.submit(&MusicRequest::new("Music")).await.unwrap(),
        Submission::Complete(_)
    ));
    let job = JobReceipt::new(
        "job".into(),
        modelcogs::Provider::Fal,
        "model".into(),
        modelcogs::JobOperation::Music { count: None },
    )
    .unwrap();
    assert_eq!(
        client.poll(&job).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
}

/// Real flat endpoint field names for single-reference music and source-driven sound.
#[test]
fn single_reference_and_edit_preserve_their_roles() {
    let mapper = MusicTranslator::generate("prompt").with_audio_reference("reference_audio_url");
    let request = MusicRequest::new("Create a song").with_reference(audio("guide"));
    assert_eq!(
        map(&mapper, &request).unwrap(),
        json!({"prompt":"Create a song","reference_audio_url":"https://media.example/guide.wav"})
    );
    assert_eq!(
        map(&mapper, &request.with_reference(audio("another")))
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    let effect = SoundRequest::new("Thunder").with_input(AudioInput::AudioToAudio {
        audio: audio("recorded"),
    });
    assert_eq!(
        map(&SoundTranslator::edit("prompt", "audio_url"), &effect).unwrap(),
        json!({"prompt":"Thunder","audio_url":"https://media.example/recorded.wav"})
    );
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
