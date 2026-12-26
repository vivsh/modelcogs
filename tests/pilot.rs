use modelcogs::{JobOperation, JobReceipt, images::ImageRequest};
const REQUEST: &[u8] = include_bytes!("fixtures/request.json");
const RECEIPT: &[u8] = include_bytes!("fixtures/receipt.json");

#[test]
fn saved_requests_and_receipts_keep_their_wire_forms() {
    let request: ImageRequest = serde_json::from_slice(REQUEST).unwrap();
    let receipt: JobReceipt = serde_json::from_slice(RECEIPT).unwrap();
    assert_eq!(serde_json::to_vec(&request).unwrap(), REQUEST);
    assert_eq!(serde_json::to_vec(&receipt).unwrap(), RECEIPT);
    for wire in [
        r#"{"kind":"music"}"#,
        r#"{"kind":"music","count":2}"#,
        r#"{"kind":"voice_clone"}"#,
        r#"{"kind":"voice_clone","transcript":"hello","voice_id":"agent"}"#,
    ] {
        let op: JobOperation = serde_json::from_str(wire).unwrap();
        assert_eq!(serde_json::to_string(&op).unwrap(), wire);
    }
}

#[cfg(feature = "testing")]
#[tokio::test]
async fn receipt_validation_precedes_poll_without_new_submission() {
    use modelcogs::{JobStatus, images::ImageResponse, testing::ModelMock};
    let model = "fal:///studio/illustration";
    let mock = ModelMock::builder()
        .image(model)
        .poll(
            "001",
            JobStatus::Succeeded(ImageResponse::new(vec![
                modelcogs::images::ImageData::Url {
                    url: "https://example.org/city.png".into(),
                },
            ])),
        )
        .build()
        .unwrap();
    let client = mock
        .registry()
        .unwrap()
        .image_with(model, Default::default())
        .await
        .unwrap();
    let receipt: JobReceipt = serde_json::from_slice(RECEIPT).unwrap();
    let mut wrong = serde_json::to_value(&receipt).unwrap();
    wrong["operation"] = serde_json::json!({"kind":"video"});
    let wrong: JobReceipt = serde_json::from_value(wrong).unwrap();
    assert!(client.poll(&wrong).await.is_err());
    assert!(mock.calls().unwrap().is_empty());
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    mock.verify().unwrap();
}

#[cfg(feature = "testing")]
#[tokio::test]
async fn unexpected_call_history_is_bounded_and_cannot_consume_a_step() {
    use modelcogs::testing::ModelMock;
    let model = "fal:///studio/illustration";
    let mock = ModelMock::builder()
        .image(model)
        .job("001")
        .matching("city", |r| r.prompt() == "city")
        .finish()
        .build()
        .unwrap();
    let client = mock
        .registry()
        .unwrap()
        .image_with(model, Default::default())
        .await
        .unwrap();
    for _ in 0..64 {
        assert!(client.submit(&ImageRequest::new("sea")).await.is_err());
    }
    assert_eq!(mock.calls().unwrap().len(), 32);
    let _ = client
        .submit(&serde_json::from_slice(REQUEST).unwrap())
        .await
        .unwrap();
    assert_eq!(mock.calls().unwrap().len(), 33);
    assert!(mock.verify().is_err());
}

#[cfg(feature = "local-face-detection")]
#[tokio::test]
async fn refuses_invalid_weights() {
    assert!(
        modelcogs::vision::FaceDetector::human("tests/fixtures/request.json")
            .await
            .is_err()
    );
}

#[cfg(feature = "testing")]
#[tokio::test]
async fn missing_image_fails_the_requested_count() {
    use modelcogs::{JobStatus, images::ImageResponse, testing::ModelMock};
    let model = "fal:///studio/illustration";
    let mock = ModelMock::builder()
        .image(model)
        .poll("001", JobStatus::Succeeded(ImageResponse::new(vec![])))
        .build()
        .unwrap();
    let client = mock
        .registry()
        .unwrap()
        .image_with(model, Default::default())
        .await
        .unwrap();
    let receipt: JobReceipt = serde_json::from_slice(RECEIPT).unwrap();
    let error = client.poll(&receipt).await.unwrap_err();
    assert!(error.to_string().contains("requested 1 images, received 0"));
}

#[cfg(feature = "testing")]
#[tokio::test]
async fn wrong_external_response_type_does_not_consume_a_step() {
    use modelcogs::testing::{ModelMock, Reply};
    let mock = ModelMock::builder()
        .external(
            "custom.decode",
            3usize,
            Reply::ok(Ok::<_, std::io::Error>(42u32)),
        )
        .build()
        .unwrap();
    let input = String::from("abc");
    let matches = |len: &usize, request: &&str| *len == request.len();
    let wrong = mock
        .run_external(
            "custom.decode",
            input.as_str(),
            matches,
            |_, _: String| async { Ok::<_, std::io::Error>(()) },
        )
        .await;
    assert!(wrong.is_err());
    let result = mock
        .run_external(
            "custom.decode",
            input.as_str(),
            matches,
            |_, value: u32| async move { Ok::<_, std::io::Error>(value) },
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result, 42);
    assert!(mock.verify().is_err());
}

/// A pre-dispatch operation error never reaches the backend. A wrong model does and is recorded.
#[cfg(feature = "testing")]
#[tokio::test]
async fn wrong_image_model_keeps_the_valid_poll_available_and_fails_verification() {
    use modelcogs::{JobStatus, images::ImageResponse, testing::ModelMock};
    let saved: JobReceipt = serde_json::from_slice(RECEIPT).unwrap();
    let model = "fal:///studio/illustration";
    let mock = ModelMock::builder()
        .image(model)
        .poll(
            "001",
            JobStatus::<ImageResponse>::Running { retry_after: None },
        )
        .build()
        .unwrap();
    let client = mock
        .registry()
        .unwrap()
        .image_with(model, Default::default())
        .await
        .unwrap();
    let mut wrong = serde_json::to_value(&saved).unwrap();
    wrong["provider_model"] = "other".into();
    let wrong: JobReceipt = serde_json::from_value(wrong).unwrap();
    assert!(client.poll(&wrong).await.is_err());
    assert!(matches!(
        client.poll(&saved).await.unwrap(),
        JobStatus::Running { .. }
    ));
    let calls = mock.calls().unwrap();
    assert_eq!(
        calls
            .iter()
            .map(|call| (call.operation, call.matched))
            .collect::<Vec<_>>(),
        [("image.poll", false), ("image.poll", true)]
    );
    assert!(
        mock.verify()
            .unwrap_err()
            .message()
            .contains("binding mismatch")
    );
}

#[test]
fn saved_receipt_rejects_an_unknown_version() {
    let mut saved: serde_json::Value = serde_json::from_slice(RECEIPT).unwrap();
    saved["version"] = "2".into();
    assert!(serde_json::from_value::<JobReceipt>(saved).is_err());
}
