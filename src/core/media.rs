//! Operation-local media validation and data-URI encoding.
use crate::ErrorKind;
use crate::audio::generation::AudioData;
use crate::core::ModelError;
use crate::images::ImageData;
use crate::video::VideoData;
use base64::{Engine, engine::general_purpose::STANDARD, read::DecoderReader};
use serde_json::Value;
use std::borrow::Cow;

fn invalid(message: &str) -> ModelError {
    ModelError::new(ErrorKind::Validation, message)
}

/// Validates a remote input without downloading it or revealing signed query values.
pub(crate) fn url(value: &str) -> Result<reqwest::Url, ModelError> {
    let url = reqwest::Url::parse(value).map_err(|_| invalid("invalid media/transport URL"))?;
    if value.trim() != value
        || !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid(
            "URL must be HTTP(S), without credentials or fragments",
        ));
    }
    Ok(url)
}

/// Checks a hosted URL or inline metadata without decoding the frame or building a data URI.
pub(crate) fn validate_image(value: &ImageData) -> Result<(), ModelError> {
    match value {
        ImageData::Url { url: value } => url(value).map(drop),
        ImageData::Base64 { mime_type, data } => validate_inline(mime_type, data, "image/"),
        ImageData::Bytes { mime_type, data } => {
            inline_bytes(mime_type, Cow::Borrowed(data), "image/").map(drop)
        }
    }
}

pub(crate) fn image(value: &ImageData) -> Result<String, ModelError> {
    match value {
        ImageData::Url { url: value } => Ok(url(value)?.to_string()),
        ImageData::Base64 { mime_type, data } => inline(mime_type, data, "image/", false),
        ImageData::Bytes { mime_type, data } => bytes_uri(mime_type, data, "image/", false),
    }
}

pub(crate) fn video(value: &VideoData, validation_only: bool) -> Result<String, ModelError> {
    match value {
        VideoData::Url { url: value } => location(value, validation_only),
        VideoData::Base64 { mime_type, data } => inline(mime_type, data, "video/", validation_only),
        VideoData::Bytes { mime_type, data } => {
            bytes_uri(mime_type, data, "video/", validation_only)
        }
    }
}

/// Validates an audio URL or encodes nonempty audio as a data URI.
pub(crate) fn audio(value: &AudioData, validation_only: bool) -> Result<String, ModelError> {
    match value {
        AudioData::Url { url: value } => location(value, validation_only),
        AudioData::Base64 { mime_type, data } => inline(mime_type, data, "audio/", validation_only),
        AudioData::Bytes { mime_type, data } => {
            if !crate::audio::voice::valid_audio_mime(mime_type) || data.is_empty() {
                return Err(invalid("invalid or empty inline audio"));
            }
            Ok(if validation_only {
                String::new()
            } else {
                format!("data:{mime_type};base64,{}", STANDARD.encode(data))
            })
        }
    }
}

fn location(value: &str, validation_only: bool) -> Result<String, ModelError> {
    let parsed = url(value)?;
    Ok(if validation_only {
        String::new()
    } else {
        parsed.into()
    })
}

/// Checks the media category and parameter-free MIME syntax.
pub(crate) fn validate_mime(mime: &str, prefix: &str) -> Result<(), ModelError> {
    let subtype = mime
        .get(..prefix.len())
        .filter(|category| category.eq_ignore_ascii_case(prefix))
        .map_or("", |_| &mime[prefix.len()..]);
    if subtype.is_empty()
        || !subtype
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
    {
        return Err(invalid("incompatible or malformed media MIME type"));
    }
    Ok(())
}

/// Checks the MIME category and presence of data without reading the encoded contents.
fn validate_inline(mime: &str, data: &str, prefix: &str) -> Result<(), ModelError> {
    validate_mime(mime, prefix)?;
    if data.is_empty() {
        return Err(invalid("media must not be empty"));
    }
    Ok(())
}

/// Borrows and validates a MIME-labelled base64 data URI from a media result.
pub(crate) fn data_uri<'a>(value: &'a str, prefix: &str) -> Result<(&'a str, &'a str), ModelError> {
    let (mime, data) = data_uri_parts(value, prefix)?;
    validate_base64(mime, data, prefix)?;
    Ok((mime, data))
}

/// Checks a data URI's MIME and nonempty payload before a caller decodes the bytes.
pub(crate) fn data_uri_parts<'a>(
    value: &'a str,
    prefix: &str,
) -> Result<(&'a str, &'a str), ModelError> {
    let (mime, data) = value
        .strip_prefix("data:")
        .and_then(|value| value.split_once(";base64,"))
        .ok_or_else(|| invalid("expected a MIME-labelled base64 data URI"))?;
    validate_inline(mime, data, prefix)?;
    Ok((mime, data))
}

/// Validates the full base64 payload before building a data URI for submission.
fn inline(
    mime: &str,
    data: &str,
    prefix: &str,
    validation_only: bool,
) -> Result<String, ModelError> {
    validate_base64(mime, data, prefix)?;
    Ok(if validation_only {
        String::new()
    } else {
        format!("data:{mime};base64,{data}")
    })
}

/// Validates MIME and complete base64 in bounded memory without constructing a data URI.
pub(crate) fn validate_base64(mime: &str, data: &str, prefix: &str) -> Result<(), ModelError> {
    validate_inline(mime, data, prefix)?;
    let mut decoder = DecoderReader::new(data.as_bytes(), &STANDARD);
    std::io::copy(&mut decoder, &mut std::io::sink())
        .map_err(|_| invalid("invalid media base64"))?;
    Ok(())
}

fn invalid_result(message: &str) -> ModelError {
    ModelError::new(ErrorKind::InvalidResponse, message)
}

/// Resolves a documented file field to an HTTP(S) URL or MIME-labelled inline recording.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum File<'a> {
    Url(&'a str),
    Inline { mime: &'a str, data: &'a str },
}

fn declared_mime(value: &Value) -> Result<Option<&str>, ModelError> {
    let mut declared: Option<&str> = None;
    for name in ["content_type", "mime_type"] {
        if let Some(value) = value.get(name).filter(|value| !value.is_null()) {
            let mime = value
                .as_str()
                .ok_or_else(|| invalid_result("invalid media content type"))?;
            if declared.is_some_and(|previous| !previous.eq_ignore_ascii_case(mime)) {
                return Err(invalid_result("conflicting media content types"));
            }
            declared = Some(mime);
        }
    }
    Ok(declared)
}

pub(crate) fn file<'a>(
    value: &'a Value,
    default_mime: &'a str,
    prefix: &str,
    api_key: &str,
) -> Result<File<'a>, ModelError> {
    let mime = declared_mime(value)?;
    let location = match value {
        Value::String(url) => Some(url.as_str()),
        Value::Object(_) => value
            .get("url")
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| invalid_result("invalid media URL"))
            })
            .transpose()?,
        _ => None,
    };
    if let Some(url) = location {
        if url.starts_with("data:") {
            let (detected, data) = data_uri(url, prefix)
                .map_err(|cause| invalid_result("invalid inline media URL").with_source(cause))?;
            if mime.is_some_and(|mime| !mime.eq_ignore_ascii_case(detected)) {
                return Err(invalid_result(
                    "inline media URL disagrees with content type",
                ));
            }
            return Ok(File::Inline {
                mime: detected,
                data,
            });
        }
        if (!api_key.is_empty() && url.contains(api_key)) || self::url(url).is_err() {
            return Err(invalid_result("invalid or credential-bearing media URL"));
        }
        if let Some(mime) =
            mime.filter(|mime| !mime.eq_ignore_ascii_case("application/octet-stream"))
        {
            validate_mime(mime, prefix).map_err(|cause| {
                invalid_result("incompatible hosted media content type").with_source(cause)
            })?;
        }
        return Ok(File::Url(url));
    }
    let data = value
        .get("base64")
        .or_else(|| value.get("data"))
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_result("missing media URL or encoded data"))?;
    let mime = mime.unwrap_or(default_mime);
    validate_base64(mime, data, prefix)
        .map_err(|cause| invalid_result("invalid encoded media result").with_source(cause))?;
    Ok(File::Inline { mime, data })
}

/// Exposes inline encoded bytes after checking their category and nonempty content.
pub(crate) fn inline_bytes<'a>(
    mime: &'a str,
    value: Cow<'a, [u8]>,
    prefix: &str,
) -> Result<(&'a str, Cow<'a, [u8]>), ModelError> {
    validate_mime(mime, prefix)?;
    if value.is_empty() {
        return Err(invalid("media must not be empty"));
    }
    Ok((mime, value))
}

/// Decodes standard base64 on demand and retains the reason for any invalid encoding.
pub(crate) fn decode_inline<'a>(
    mime: &'a str,
    encoded: &str,
    prefix: &str,
) -> Result<(&'a str, Cow<'a, [u8]>), ModelError> {
    validate_mime(mime, prefix)?;
    let bytes = STANDARD.decode(encoded).map_err(|cause| {
        invalid("invalid media base64").with_source(ModelError::from_native_error(
            ErrorKind::Deserialize,
            &cause,
        ))
    })?;
    inline_bytes(mime, Cow::Owned(bytes), prefix)
}

pub(crate) fn bytes_uri(
    mime: &str,
    data: &[u8],
    prefix: &str,
    validation_only: bool,
) -> Result<String, ModelError> {
    inline_bytes(mime, Cow::Borrowed(data), prefix)?;
    Ok(if validation_only {
        String::new()
    } else {
        format!("data:{mime};base64,{}", STANDARD.encode(data))
    })
}

pub(crate) fn hosted_inline_error() -> ModelError {
    ModelError::new(
        ErrorKind::UnsupportedCapability,
        "hosted media requires an explicit download",
    )
}

/// Retains correlation and provider evidence when a completed result violates the contract.
pub(crate) fn output_error(
    mut error: ModelError,
    result: &impl crate::GenerationMetadata,
    raw: Option<&Value>,
    operation: &'static str,
) -> ModelError {
    error = error.classified(ErrorKind::InvalidResponse);
    if let Some(provider) = result.provider() {
        error = error.with_context(provider.clone(), operation);
    }
    if let Some(id) = result.provider_request_id() {
        error = error.with_request_id(id, &[]);
    }
    if let Some(raw) = raw {
        error = error.with_response(raw);
    }
    error
}
