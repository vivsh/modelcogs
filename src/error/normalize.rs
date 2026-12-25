use super::{ErrorBody, ErrorKind, ModelError, redact};
use crate::Provider;
#[cfg(feature = "testing")]
use serde_json::Value;
impl ModelError {
    /// Converts each native source level into a separately inspectable ModelCogs diagnostic.
    /// Known credentials are removed before storing messages; the native error is not retained.
    pub fn from_error(
        kind: ErrorKind,
        error: &(dyn std::error::Error + 'static),
        secrets: &[&str],
    ) -> Self {
        let mut message = error.to_string();
        if let Some(source) = error.source() {
            let suffix = format!(": {source}");
            if let Some(context) = message.strip_suffix(&suffix).filter(|s| !s.is_empty()) {
                message = context.to_owned();
            }
        }
        let mut result = Self::new(kind, redact::text(&message, secrets));
        if let Some(source) = error.source() {
            result = result.with_source(Self::from_error(ErrorKind::Other, source, secrets));
        }
        result
    }

    /// Normalizes internal causes whose operation supplies credentials at its return boundary.
    #[cfg(feature = "testing")]
    pub(crate) fn from_native_error(
        kind: ErrorKind,
        error: &(dyn std::error::Error + 'static),
    ) -> Self {
        Self::from_error(kind, error, &[])
    }

    /// Removes operation-local credentials from all retained diagnostic fields.
    /// Includes external provider names, explicit bodies and every cause. Credentials are not stored.
    /// This covers known values and credential-bearing locations, not arbitrary private prose.
    pub fn sanitized(mut self, secrets: &[&str]) -> Self {
        self.inner.message = redact::text(&self.inner.message, secrets);
        if let Some(Provider::External(name)) = &mut self.inner.provider {
            *name = redact::text(name, secrets);
        }
        for value in [
            &mut self.inner.provider_code,
            &mut self.inner.request_id,
            &mut self.inner.retry_after,
        ]
        .into_iter()
        .flatten()
        {
            *value = redact::text(value, secrets);
        }
        if let Some(body) = &mut self.inner.response_body {
            match body {
                ErrorBody::Complete(bytes) | ErrorBody::Incomplete(bytes) => {
                    *bytes = redact::bytes(bytes, secrets)
                }
            }
        }
        self.inner.source = self.inner.source.map(|source| source.sanitized(secrets));
        self
    }

    /// Retains explicit body bytes and their transfer completeness without formatting them.
    /// Replaces any existing body after sanitization and sanitizes the rest of this error too.
    pub fn with_body(mut self, body: ErrorBody, secrets: &[&str]) -> Self {
        self.inner.response_body = Some(match body {
            ErrorBody::Complete(bytes) => ErrorBody::Complete(redact::bytes(&bytes, secrets)),
            ErrorBody::Incomplete(bytes) => ErrorBody::Incomplete(redact::bytes(&bytes, secrets)),
        });
        self.sanitized(secrets)
    }

    /// Attaches internal response bytes before operation-wide credential sanitization.
    #[cfg(feature = "testing")]
    pub(crate) fn with_raw_body(self, body: ErrorBody) -> Self {
        self.with_body(body, &[])
    }

    /// Attaches a decoded response when no original body is already available.
    #[cfg(feature = "testing")]
    pub(crate) fn with_response(mut self, response: &Value) -> Self {
        if self.inner.response_body.is_none() {
            match serde_json::to_vec(response) {
                Ok(bytes) => self = self.with_raw_body(ErrorBody::Complete(bytes)),
                Err(error) => {
                    self = self.with_source(Self::from_native_error(ErrorKind::Serialize, &error))
                }
            }
        }
        self
    }
}
