//! Stateless embedding validation shared by HTTP and local backends.
use super::{EmbeddingOptions, EmbeddingRequest, EmbeddingResponse, EmbeddingTaskType};
use crate::{ErrorKind, ModelError, Provider, TokenUsage};
use serde_json::{Map, Value};

pub(crate) fn invalid(message: impl Into<String>) -> ModelError {
    ModelError::new(ErrorKind::Validation, message)
}

/// Validates input shape without changing user text or making provider calls.
pub(crate) fn validate(request: &EmbeddingRequest) -> Result<(), ModelError> {
    if request.input.is_empty() || request.input.iter().any(String::is_empty) {
        return Err(invalid(
            "embeddings require a nonempty batch of nonempty strings",
        ));
    }
    if request.output_dimensionality == Some(0) {
        return Err(invalid("output_dimensionality must be positive"));
    }
    if request.title.is_some() && request.task_type != Some(EmbeddingTaskType::RetrievalDocument) {
        return Err(invalid("title requires RetrievalDocument"));
    }
    if request
        .instructions
        .as_ref()
        .is_some_and(|s| s.trim().is_empty())
    {
        return Err(invalid("instructions must not be blank"));
    }
    if request.instructions.is_some()
        && request.task_type != Some(EmbeddingTaskType::RetrievalQuery)
    {
        return Err(invalid("instructions require RetrievalQuery"));
    }
    Ok(())
}

/// Resolves native defaults with explicit request overrides, rejecting unhandled fields.
pub(crate) fn config(
    defaults: Option<&Value>,
    request: Option<&Value>,
    allowed: &[&str],
) -> Result<Map<String, Value>, ModelError> {
    let mut merged = Map::new();
    for value in [defaults, request].into_iter().flatten() {
        let object = value
            .as_object()
            .ok_or_else(|| invalid("provider_config must be an object"))?;
        for (key, value) in object {
            if !allowed.contains(&key.as_str()) {
                return Err(invalid(format!(
                    "unsupported embedding provider_config.{key}; use typed controls where available"
                )));
            }
            merged.insert(key.clone(), value.clone());
        }
    }
    if merged.get("user").is_some_and(|v| !v.is_string())
        || merged.get("options").is_some_and(|v| !v.is_object())
    {
        return Err(invalid(
            "embedding user must be a string and options must be an object",
        ));
    }
    Ok(merged)
}

pub(crate) fn remote_options(
    options: &EmbeddingOptions,
    allowed: &[&str],
) -> Result<(), ModelError> {
    if options.fastembed.is_some() {
        return Err(invalid(
            "fastembed setup is only supported by the FastEmbed backend",
        ));
    }
    config(options.provider_config.as_ref(), None, allowed)?;
    Ok(())
}

/// Enforces supported controls; absence leaves provider defaults untouched.
pub(crate) fn controls(
    provider: Provider,
    request: &EmbeddingRequest,
    tasks: bool,
    truncation: bool,
) -> Result<(), ModelError> {
    validate(request)?;
    if (!tasks
        && (request.task_type.is_some()
            || request.title.is_some()
            || request.instructions.is_some()))
        || (!truncation && request.truncate.is_some())
    {
        return Err(ModelError::unsupported(
            provider,
            "requested embedding task, title, instructions or truncation",
        ));
    }
    Ok(())
}

/// Validates vectors before returning an all-or-nothing batch, retaining native evidence.
pub(crate) fn response(
    provider: Provider,
    raw: Value,
    vectors: Vec<Vec<f32>>,
    request: &EmbeddingRequest,
    usage: Option<TokenUsage>,
) -> Result<EmbeddingResponse, ModelError> {
    check_vectors(request, &vectors).map_err(|error| error.with_response(&raw))?;
    let mut result = EmbeddingResponse::new(provider, vectors);
    result.provider_model = raw.get("model").and_then(Value::as_str).map(str::to_owned);
    result.usage = usage;
    result.raw_metadata = Some(raw);
    Ok(result)
}

/// Parses a numeric vector without losing response evidence on type errors.
pub(crate) fn vector(value: &Value, raw: &Value) -> Result<Vec<f32>, ModelError> {
    value
        .as_array()
        .ok_or_else(|| ModelError::invalid("missing embedding vector", raw))?
        .iter()
        .map(|n| {
            n.as_f64()
                .map(|n| n as f32)
                .ok_or_else(|| ModelError::invalid("embedding contains a non-number", raw))
        })
        .collect()
}

/// Applies the common result contract at the public boundary, including for custom backends.
pub(crate) fn check_response(
    request: &EmbeddingRequest,
    result: &EmbeddingResponse,
) -> Result<(), ModelError> {
    check_vectors(request, &result.embeddings).map_err(|mut error| {
        use crate::GenerationMetadata;
        error = error.with_context(result.provider.clone(), "embeddings");
        if let Some(id) = result.provider_request_id() {
            error = error.with_request_id(id, &[]);
        }
        if let Some(raw) = &result.raw_metadata {
            error = error.with_response(raw);
        }
        error
    })
}

fn check_vectors(request: &EmbeddingRequest, vectors: &[Vec<f32>]) -> Result<(), ModelError> {
    let dimension = vectors.first().map_or(0, Vec::len);
    if vectors.len() != request.input.len()
        || dimension == 0
        || vectors
            .iter()
            .any(|v| v.len() != dimension || v.iter().any(|x| !x.is_finite()))
        || request
            .output_dimensionality
            .is_some_and(|d| d as usize != dimension)
    {
        return Err(ModelError::new(
            ErrorKind::InvalidResponse,
            "invalid embedding vector count, dimensions or nonfinite value",
        ));
    }
    Ok(())
}
