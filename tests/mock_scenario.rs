//! Consumer-facing scripted workflow regression tests.
#![cfg(feature = "testing")]

use futures_util::StreamExt;
use modelcogs::{
    ErrorKind, GenerationMetadata, JobReceipt, JobStatus, ModelError, Provider, ProviderCost,
    Submission,
    audio::{
        generation::{AudioData, AudioResponse},
        music::{MusicOptions, MusicRequest},
        sound::{SoundOptions, SoundRequest},
        speech::{SpeechOptions, SpeechRequest, SpeechResponse},
        transcription::{TranscriptionOptions, TranscriptionRequest, TranscriptionResponse},
        voice::{Voice, VoiceSample},
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest, VoiceDesignResponse, VoicePreview},
    },
    embeddings::{EmbeddingOptions, EmbeddingRequest, EmbeddingResponse},
    images::{ImageData, ImageOptions, ImageRequest, ImageResponse},
    llm::{
        LlmEvent, LlmOptions, LlmOutput, LlmResponse, Message, Role, TokenCount, TokenCountSource,
    },
    testing::{ModelMock, Reply, ScriptedStream},
    video::{VideoData, VideoInput, VideoOptions, VideoRequest, VideoResponse, VideoSettings},
};

const LLM: &str = "openrouter:///mock/text";
const IMAGE: &str = "fal:///mock/image";
const VIDEO: &str = "wavespeed:///mock/video";
const SPEECH: &str = "elevenlabs:///mock/speech";
const MUSIC: &str = "fal:///mock/music";

fn text_response(text: &str) -> LlmResponse {
    LlmResponse::new(Provider::OpenRouter, LlmOutput::Text(text.into()))
}
fn messages(text: &str) -> Vec<Message> {
    vec![Message::new(Role::User, text)]
}
fn image() -> ImageResponse {
    ImageResponse::new(vec![ImageData::Url {
        url: "https://example.test/character.png".into(),
    }])
}
fn video(id: &str) -> VideoResponse {
    VideoResponse::new(vec![VideoData::Url {
        url: "https://example.test/movie.mp4".into(),
    }])
    .with_provider(Provider::WaveSpeed)
    .with_provider_request_id(id)
}
fn speech() -> SpeechResponse {
    SpeechResponse::new("audio/wav".into(), b"prerecorded".to_vec())
}
fn audio() -> AudioResponse {
    AudioResponse::new(AudioData::Url {
        url: "https://example.test/score.mp3".into(),
    })
}
fn speech_request() -> SpeechRequest {
    SpeechRequest::new("नमस्ते")
}
fn temporary() -> ModelError {
    ModelError::new(ErrorKind::Transport, "offline scripted failure")
}

#[tokio::test]
async fn workflow_uses_concurrent_branches_and_restores_receipts_before_billing() {
    let cost = ProviderCost::new("0.00000012345678", "USD").unwrap();
    let mock = ModelMock::builder()
        .llm(LLM)
        .execute(
            Reply::ok(text_response("screenplay"))
                .matching("outline", |messages: &[Message]| messages.len() == 1),
        )
        .unordered(|s| {
            s.branch(|b| b.image(IMAGE).job("image-01").running().succeeds(image()))
                .branch(|b| {
                    b.speech(SPEECH)
                        .submit(
                            Reply::ok(speech())
                                .matching("Hindi text", |request: &SpeechRequest| {
                                    request.text_input().unwrap() == "नमस्ते"
                                }),
                        )
                        .music(MUSIC)
                        .submit(audio())
                })
        })
        .video(VIDEO)
        .job("shot-01")
        .poll(Reply::error(temporary()))
        .succeeds(video("shot-01"))
        .billing(Provider::WaveSpeed, "shot-01", None)
        .billing(Provider::WaveSpeed, "shot-01", Reply::error(temporary()))
        .billing(Provider::WaveSpeed, "shot-01", Some(cost.clone()))
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let llm = registry.llm_with(LLM, LlmOptions::default()).await.unwrap();
    assert!(matches!(
        llm.execute(&messages("outline")).await.unwrap().output,
        LlmOutput::Text(_)
    ));
    let images = registry
        .image_with(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    let narration = registry
        .speech_with(SPEECH, SpeechOptions::default())
        .await
        .unwrap();
    let music = registry
        .music_with(MUSIC, MusicOptions::default())
        .await
        .unwrap();
    // A barrier ensures both branch heads have been invoked before either branch continues.
    let barrier = tokio::sync::Barrier::new(2);
    tokio::join!(
        async {
            let Submission::Queued(job) = images
                .submit(&ImageRequest::new("character"))
                .await
                .unwrap()
            else {
                panic!("missing image receipt")
            };
            barrier.wait().await;
            assert!(matches!(
                images.poll(&job).await.unwrap(),
                JobStatus::Running { .. }
            ));
            assert!(matches!(
                images.poll(&job).await.unwrap(),
                JobStatus::Succeeded(_)
            ));
        },
        async {
            assert!(matches!(
                narration.submit(&speech_request()).await.unwrap(),
                Submission::Complete(_)
            ));
            barrier.wait().await;
            assert!(matches!(
                music.submit(&MusicRequest::new("score")).await.unwrap(),
                Submission::Complete(_)
            ));
        }
    );
    let client = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let receipt = client
        .submit(&VideoRequest::new("", VideoInput::TextToVideo))
        .await
        .unwrap()
        .into_receipt()
        .expect("video is queued");
    let saved = serde_json::to_vec(&receipt).unwrap();
    drop(client);
    drop(registry);
    let registry = mock.registry().unwrap();
    let client = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let receipt: JobReceipt = serde_json::from_slice(&saved).unwrap();
    assert!(client.poll(&receipt).await.is_err());
    let JobStatus::Succeeded(result) = client.poll(&receipt).await.unwrap() else {
        panic!("expected completed video")
    };
    assert!(
        registry
            .fetch_provider_cost(&result)
            .await
            .unwrap()
            .is_none()
    );
    assert!(registry.fetch_provider_cost(&result).await.is_err());
    assert_eq!(
        registry.fetch_provider_cost(&result).await.unwrap(),
        Some(cost)
    );
    assert!(result.provider_cost().is_none());
    let calls = mock.calls().unwrap();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.operation == "video.submit")
            .count(),
        1
    );
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.operation == "video.poll")
            .count(),
        2
    );
    mock.verify().unwrap();
}

#[tokio::test]
async fn unexpected_calls_are_reported_even_if_caller_catches_the_error() {
    let mock = ModelMock::builder()
        .video(VIDEO)
        .job("job")
        .finish()
        .video(VIDEO)
        .poll("job", JobStatus::Succeeded(video("job")))
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let client = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let receipt = client
        .submit(&VideoRequest::new("", VideoInput::TextToVideo))
        .await
        .unwrap()
        .into_receipt()
        .expect("video is queued");
    let error = client
        .submit(&VideoRequest::new("", VideoInput::TextToVideo))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("unexpected"));
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    assert!(
        mock.verify()
            .unwrap_err()
            .to_string()
            .contains("1 violation")
    );
}

#[tokio::test]
async fn ambiguous_group_and_wrong_model_fail_without_consuming_steps() {
    let mock = ModelMock::builder()
        .unordered(|s| {
            s.video(VIDEO)
                .job("one")
                .finish()
                .video(VIDEO)
                .job("two")
                .finish()
        })
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let wrong = registry
        .video_with("fal:///unexpected", VideoOptions::default())
        .await
        .unwrap();
    assert!(
        wrong
            .submit(&VideoRequest::new("", VideoInput::TextToVideo))
            .await
            .unwrap_err()
            .to_string()
            .contains("unexpected")
    );
    let client = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    assert!(
        client
            .submit(&VideoRequest::new("", VideoInput::TextToVideo))
            .await
            .unwrap_err()
            .to_string()
            .contains("ambiguous")
    );
    let failure = mock.verify().unwrap_err().to_string();
    assert!(failure.contains("#1") && failure.contains("#2"));
    assert_eq!(
        mock.calls()
            .unwrap()
            .iter()
            .filter(|call| call.matched)
            .count(),
        0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_same_model_predicates_and_atomic_consumption() {
    let request = |prompt: &str| VideoRequest::new(prompt, VideoInput::TextToVideo);
    let mock = ModelMock::builder()
        .unordered(|s| {
            s.video(VIDEO)
                .job("one")
                .matching("first", |req| req.prompt() == "first")
                .finish()
                .video(VIDEO)
                .job("two")
                .matching("second", |req| req.prompt() == "second")
                .finish()
        })
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let first = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let second = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let a = tokio::spawn(async move { first.submit(&request("first")).await.unwrap() });
    let b = tokio::spawn(async move { second.submit(&request("second")).await.unwrap() });
    assert_eq!(a.await.unwrap().into_receipt().unwrap().id(), "one");
    assert_eq!(b.await.unwrap().into_receipt().unwrap().id(), "two");
    mock.verify().unwrap();

    // Two contending submissions cannot consume a single paid acknowledgement twice.
    let once = ModelMock::builder()
        .video(VIDEO)
        .job("once")
        .finish()
        .build()
        .unwrap();
    let registry = once.registry().unwrap();
    let a = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let b = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let a = tokio::spawn(async move {
        a.submit(&VideoRequest::new("", VideoInput::TextToVideo))
            .await
    });
    let b = tokio::spawn(async move {
        b.submit(&VideoRequest::new("", VideoInput::TextToVideo))
            .await
    });
    assert_ne!(a.await.unwrap().is_ok(), b.await.unwrap().is_ok());
    assert_eq!(
        once.calls()
            .unwrap()
            .iter()
            .filter(|call| call.matched)
            .count(),
        1
    );
    assert!(once.verify().is_err());
}

#[tokio::test]
async fn stream_tokens_and_explicit_cancellation_are_scripted() {
    let count = TokenCount {
        input_tokens: 7,
        source: TokenCountSource::ProviderReported,
    };
    let mock = ModelMock::builder()
        .llm(LLM)
        .count_tokens(count)
        .llm(LLM)
        .stream(
            ScriptedStream::new([
                Ok(LlmEvent::TextDelta {
                    text: "hello".into(),
                }),
                Ok(LlmEvent::Completed {
                    response: text_response("hello"),
                }),
            ])
            .unwrap(),
        )
        .llm(LLM)
        .stream(
            ScriptedStream::cancelled([LlmEvent::TextDelta {
                text: "partial".into(),
            }])
            .unwrap(),
        )
        .llm(LLM)
        .stream(
            ScriptedStream::new([
                Ok(LlmEvent::TextDelta {
                    text: "another partial".into(),
                }),
                Err(temporary()),
            ])
            .unwrap(),
        )
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let client = registry.llm_with(LLM, LlmOptions::default()).await.unwrap();
    let req = messages("story");
    assert_eq!(client.count_tokens(&req).await.unwrap().input_tokens, 7);
    let mut stream = client.stream(&req).await.unwrap();
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        LlmEvent::TextDelta { .. }
    ));
    assert!(mock.verify().is_err());
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        LlmEvent::Completed { .. }
    ));
    assert!(stream.next().await.is_none());
    drop(stream);
    let mut stream = client.stream(&req).await.unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    let mut stream = client.stream(&req).await.unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    assert!(stream.next().await.unwrap().is_err());
    assert!(stream.next().await.is_none());
    mock.verify().unwrap();
}

#[tokio::test]
async fn dropped_uncancelled_stream_is_a_violation() {
    let mock = ModelMock::builder()
        .llm(LLM)
        .stream(
            ScriptedStream::new([
                Ok(LlmEvent::TextDelta { text: "a".into() }),
                Ok(LlmEvent::Completed {
                    response: text_response("a"),
                }),
            ])
            .unwrap(),
        )
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let client = registry.llm_with(LLM, LlmOptions::default()).await.unwrap();
    let mut stream = client.stream(&[]).await.unwrap();
    stream.next().await.unwrap().unwrap();
    drop(stream);
    assert!(mock.verify().unwrap_err().to_string().contains("cancelled"));
}

#[tokio::test]
async fn other_capabilities_webhooks_validation_and_headers() {
    // Recorded voice fixtures use the saved request representation.
    let sample: VoiceSample = serde_json::from_value(serde_json::json!({
        "audio": {"type":"bytes","mime_type":"audio/wav","data":[1,2]},
        "transcript": null
    }))
    .unwrap();
    let preview = VoicePreview::new(sample.clone(), "mock/voice");
    let mock = ModelMock::builder()
        .embeddings("openai:///mock/embed")
        .embed(EmbeddingResponse::new(
            Provider::OpenAi,
            vec![vec![0.1, 0.2]],
        ))
        .sound("fal:///mock/sound")
        .submit(audio())
        .transcription("fal:///mock/stt")
        .submit(TranscriptionResponse::new("hello"))
        .voice_design("fal:///mock/design")
        .submit(VoiceDesignResponse::new(vec![preview.clone()]))
        .voice_design("fal:///mock/design")
        .register_voice(
            Reply::ok(Voice::id("mock/voice", "narrator"))
                .matching_registration("name", |_, name, _| name == "Narrator"),
        )
        .voice_clone("fal:///mock/clone")
        .submit(Voice::id("mock/voice", "clone"))
        .webhook(
            "fal-video",
            Reply::ok("job".to_owned()).matching("callback", |body: &[u8]| body == b"fixture"),
        )
        .image(IMAGE)
        .generate_and_wait(image())
        .video(VIDEO)
        .validate_with(|request| {
            if request.settings().duration_seconds() == Some(8) {
                Ok(())
            } else {
                Err(ModelError::new(
                    ErrorKind::UnsupportedCapability,
                    "only 8 seconds in fixture",
                ))
            }
        })
        .video(VIDEO)
        .job("job")
        .matching_headers("correlation", |headers| {
            headers
                .get("x-request-id")
                .is_some_and(|value| value == "scene-01")
        })
        .finish()
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let embedding = registry
        .embeddings_with("openai:///mock/embed", EmbeddingOptions::default())
        .await
        .unwrap();
    assert_eq!(
        embedding
            .embed(&EmbeddingRequest::new("text"))
            .await
            .unwrap()
            .embeddings
            .len(),
        1
    );
    let sound = registry
        .sound_with("fal:///mock/sound", SoundOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        sound.submit(&SoundRequest::new("wind")).await.unwrap(),
        Submission::Complete(_)
    ));
    let stt = registry
        .transcription_with("fal:///mock/stt", TranscriptionOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        stt.submit(&TranscriptionRequest::new(
            modelcogs::audio::generation::AudioData::Bytes {
                mime_type: "audio/wav".into(),
                data: vec![1]
            }
        ))
        .await
        .unwrap(),
        Submission::Complete(_)
    ));
    let design = registry
        .voice_design_with("fal:///mock/design", VoiceDesignOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        design
            .submit(&VoiceDesignRequest::new("narrator", "hello"))
            .await
            .unwrap(),
        Submission::Complete(_)
    ));
    assert_eq!(
        design
            .register_voice(&preview, "Narrator", None)
            .await
            .unwrap(),
        Voice::id("mock/voice", "narrator")
    );
    let clone = registry
        .voice_clone_with("fal:///mock/clone", VoiceCloneOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        clone
            .submit(&VoiceCloneRequest::new(vec![sample]))
            .await
            .unwrap(),
        Submission::Complete(_)
    ));
    assert_eq!(
        registry
            .verify_webhook("fal-video", &http::HeaderMap::new(), b"fixture")
            .await
            .unwrap(),
        "job"
    );
    let images = registry
        .image_with(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    assert_eq!(
        images
            .generate_and_wait(&ImageRequest::new("x"))
            .await
            .unwrap()
            .images
            .len(),
        1
    );
    let video = registry
        .video_with(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    assert!(
        video
            .validate(&VideoRequest::new("", VideoInput::TextToVideo))
            .is_err()
    );
    let request = VideoRequest::new("", VideoInput::TextToVideo)
        .with_settings(VideoSettings::default().with_duration_seconds(8));
    video.validate(&request).unwrap();
    assert_eq!(
        video
            .with_provider_header("x-request-id", "scene-01")
            .unwrap()
            .submit(&request)
            .await
            .unwrap()
            .into_receipt()
            .unwrap()
            .id(),
        "job"
    );
    mock.verify().unwrap();
}

#[tokio::test]
async fn cost_reported_or_zero_short_circuits_and_missing_mock_cannot_use_live_billing() {
    let zero = ProviderCost::new("0", "USD").unwrap();
    let mock = ModelMock::builder().build().unwrap();
    let registry = mock.registry().unwrap();
    let reported = video("job").with_provider_cost(zero.clone());
    assert_eq!(
        registry.fetch_provider_cost(&reported).await.unwrap(),
        Some(zero)
    );
    mock.verify().unwrap();
    assert!(registry.fetch_provider_cost(&video("job")).await.is_err());
    assert!(mock.verify().is_err());
    let unidentified = ImageResponse::new(vec![]);
    assert!(
        registry
            .fetch_provider_cost(&unidentified)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn queued_image_retains_count_across_restore_and_wrong_receipt_is_rejected() {
    let mock = ModelMock::builder()
        .image(IMAGE)
        .job("image-01")
        .succeeds(image())
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let client = registry
        .image_with(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    let request = ImageRequest::new("character")
        .with_settings(modelcogs::images::ImageSettings::default().with_count(2));
    let Submission::Queued(receipt) = client.submit(&request).await.unwrap() else {
        panic!("missing image receipt")
    };
    assert!(matches!(
        receipt.operation(),
        modelcogs::JobOperation::Image { count: Some(2), .. }
    ));
    let saved = serde_json::to_vec(&receipt).unwrap();
    let restored: JobReceipt = serde_json::from_slice(&saved).unwrap();
    let mut wrong = serde_json::to_value(&restored).unwrap();
    wrong["provider_model"] = "different/model".into();
    let wrong: JobReceipt = serde_json::from_value(wrong).unwrap();
    assert!(client.poll(&wrong).await.is_err());
    // Scripted output contains only one image, so the real image client rejects count mismatch.
    assert!(client.poll(&restored).await.is_err());
    assert!(mock.verify().is_err());
    assert_eq!(
        mock.calls()
            .unwrap()
            .iter()
            .filter(|call| call.matched)
            .count(),
        2
    );
}

#[test]
fn invalid_mock_model_and_duplicate_validation_are_rejected() {
    assert!(
        ModelMock::builder()
            .video("fal:///model?api_key_env=SECRET")
            .job("job")
            .finish()
            .build()
            .is_err()
    );
    assert!(
        ModelMock::builder()
            .video(VIDEO)
            .validate_with(|_| Ok(()))
            .video(VIDEO)
            .validate_with(|_| Ok(()))
            .build()
            .is_err()
    );
}

#[cfg(feature = "local-face-detection")]
#[tokio::test]
async fn registry_vision_fixture_does_not_load_weights() {
    use modelcogs::{
        testing::LocalCall,
        vision::Rect,
        vision::{DetectFaces, DetectedFace, FaceDetectionOptions},
    };
    let mock = ModelMock::builder()
        .face_detection("onnx:///yunet")
        .execute(
            Reply::ok(vec![DetectedFace::new(Rect::new(0, 0, 10, 10), 0.95)]).matching_local(
                "face threshold",
                |call| matches!(call, LocalCall::DetectFaces(req) if req.min_score() == Some(0.5)),
            ),
        )
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let client = registry
        .face_detection_with("onnx:///yunet", FaceDetectionOptions::default())
        .await
        .unwrap();
    let faces = client
        .execute(DetectFaces::new(std::path::Path::new("no-image-needed.png")).with_min_score(0.5))
        .await
        .unwrap();
    assert_eq!(faces.len(), 1);
    mock.verify().unwrap();
}

#[cfg(feature = "local-object-detection")]
#[tokio::test]
async fn registry_scripts_object_detection_with_decoded_pixels() {
    use modelcogs::{
        local_models::YOLOX_NANO,
        testing::LocalCall,
        vision::Rect,
        vision::{DetectObjects, ObjectDetection, ObjectDetectionOptions, ObjectImage},
    };

    let mock = ModelMock::builder()
        .object_detection(YOLOX_NANO)
        .open(Reply::ok(()))
        .object_detection(YOLOX_NANO)
        .execute(
            Reply::ok(vec![ObjectDetection {
                label: "backpack".into(),
                bounds: Rect::new(0, 0, 1, 1),
                score: 0.88,
            }])
            .matching_local("decoded pixels and filter", |call| {
                matches!(call, LocalCall::DetectObjects(request)
                if matches!(request.input(), ObjectImage::Pixels {
                    width: 1, height: 1, alpha: false, bytes: [20, 30, 40]
                }) && request.classes() == Some(&["backpack"][..]))
            }),
        )
        .build()
        .unwrap();
    let detector = mock
        .registry()
        .unwrap()
        .object_detection_with(YOLOX_NANO, ObjectDetectionOptions::default())
        .await
        .unwrap();
    let detected = detector
        .execute(DetectObjects::from_rgb8(1, 1, &[20, 30, 40]).with_classes(&["backpack"]))
        .await
        .unwrap();
    assert_eq!(detected[0].label, "backpack");
    mock.verify().unwrap();
}
