//! Typed extension operations. Only the stored matcher and response are type erased.
use super::{
    ModelMock, ModelMockBuilder,
    engine::{Key, mismatch},
};
use crate::{ErrorKind, ModelError};
use std::{future::Future, time::Duration};

pub(super) type Predicate<R> = Box<dyn Fn(&R) -> bool + Send + Sync>;
/// Scripted success, error, delay or expected cancellation.
pub struct Reply<R, T> {
    pub(super) result: Result<T, ModelError>,
    pub(super) checks: Vec<Predicate<R>>,
    pub(super) description: String,
    pub(super) delay: Duration,
    pub(super) cancelled: bool,
}
impl<R, T> Reply<R, T> {
    /// Complete successfully with this value.
    pub fn ok(value: T) -> Self {
        Self::new(Ok(value))
    }
    /// Return an expected failure.
    pub fn error(error: ModelError) -> Self {
        Self::new(Err(error))
    }
    fn new(result: Result<T, ModelError>) -> Self {
        Self {
            result,
            checks: Vec::new(),
            description: String::new(),
            delay: Duration::ZERO,
            cancelled: false,
        }
    }
    /// Wait until dropped. Combining this with a delay fails at build time.
    pub fn cancelled() -> Self {
        Self {
            cancelled: true,
            ..Self::error(mismatch("cancelled operation has no result"))
        }
    }
    /// Wait after reservation, before application of this reply.
    pub fn after(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }
    /// Require a pure check. The check may run again if eligibility changes.
    pub fn matching(
        mut self,
        label: &str,
        check: impl Fn(&R) -> bool + Send + Sync + 'static,
    ) -> Self {
        if !self.description.is_empty() {
            self.description.push_str(", ");
        }
        self.description.push_str(label);
        self.checks.push(Box::new(check));
        self
    }
}
impl<R, T> From<T> for Reply<R, T> {
    fn from(value: T) -> Self {
        Self::ok(value)
    }
}

impl ModelMockBuilder {
    /// Adds a named operation with an owned matcher and a typed domain outcome.
    /// Names must be static diagnostic labels without payloads or credentials.
    pub fn external<M, T, E>(
        mut self,
        operation: &'static str,
        matcher: M,
        reply: Reply<(), Result<T, E>>,
    ) -> Self
    where
        M: Send + Sync + 'static,
        T: Send + 'static,
        E: Send + 'static,
    {
        if operation.is_empty()
            || !operation
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            self.errors.push("invalid external operation name".into());
        }
        self.push(
            Key::new("external", operation),
            reply.description,
            (matcher, reply.checks),
            reply.result,
            reply.delay,
            reply.cancelled,
        );
        self
    }
}
impl ModelMock {
    /// Reserves one eligible external step. Matching is synchronous and borrows the
    /// request. The reservation spans the complete future, including publication.
    /// A scripted domain error is expected. An error from apply also fails verification.
    /// Infrastructure errors are returned separately, including premature calls.
    pub async fn run_external<R, M, T, E, O, F>(
        &self,
        operation: &'static str,
        request: R,
        matches: impl Fn(&M, &R) -> bool + Send + Sync,
        apply: impl FnOnce(R, T) -> F + Send,
    ) -> Result<Result<O, E>, ModelError>
    where
        R: Send,
        M: Send + Sync + 'static,
        T: Send + 'static,
        E: std::error::Error + Send + 'static,
        O: Send,
        F: Future<Output = Result<O, E>> + Send,
    {
        let key = Key::new("external", operation);
        let mut claim = self
            .claim::<(M, Vec<Predicate<()>>), Result<T, E>>(&key, |(m, checks)| {
                matches(m, &request) && checks.iter().all(|check| check(&()))
            })?;
        claim.wait().await;
        let result = match claim.take() {
            Ok(Ok(value)) => {
                let applied = apply(request, value).await;
                if applied.is_err() {
                    self.unexpected(
                        &key,
                        format!("{operation} failed while applying the scripted reply"),
                    );
                }
                Ok(applied)
            }
            Ok(Err(expected)) => Ok(Err(expected)),
            Err(infrastructure) => Err(infrastructure),
        };
        if let Err(completion) = claim.complete() {
            return Err(match result {
                Err(primary) => primary.with_source(completion),
                Ok(Err(domain)) => {
                    ModelError::from_error(ErrorKind::Other, &domain, &[]).with_source(completion)
                }
                Ok(Ok(_)) => completion,
            });
        }
        result
    }
}
