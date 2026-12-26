//! Application-owned steps use the same plan, validation and completion as built-in calls.
use super::{
    ModelMock, ModelMockBuilder, Reply,
    operation::Operation,
    scenario::mismatch,
    script::{Check, Input, Invocation, Key, Plan, Predicate},
};
use crate::{ErrorKind, ModelError};
use std::{
    any::{Any, TypeId},
    future::Future,
};

fn key<T: 'static, E: 'static>(name: &'static str) -> Key {
    Key::new(
        "external",
        Operation::External(name, TypeId::of::<Result<T, E>>()),
    )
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
        let mut draft = reply.draft(key::<T, E>(operation), |_| Some(&()), &mut self.errors);
        draft.0.predicates.insert(
            0,
            Predicate {
                description: operation.into(),
                check: Check::External(Box::new(matcher)),
            },
        );
        self.segments.push(vec![Plan::Step(draft)]);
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
        let key = key::<T, E>(operation);
        // Keep the borrow inside synchronous matching. A failed type check cannot reserve a step.
        let mut claim = {
            let check = |value: &dyn Any| {
                value
                    .downcast_ref::<M>()
                    .is_some_and(|m| matches(m, &request))
            };
            self.claim_matching::<Result<T, E>>(
                &key,
                &Invocation::new(Input::External, None),
                check,
            )?
        };
        claim.wait().await;
        let result = match claim
            .result
            .take()
            .ok_or_else(|| mismatch("mock result was already consumed"))?
        {
            Ok(Ok(value)) => {
                let applied = apply(request, value).await;
                match applied {
                    Err(domain) => match self.application_failure(format!(
                        "{operation} failed while applying the scripted reply"
                    )) {
                        Ok(()) => Ok(Err(domain)),
                        Err(recording) => Err(recording.with_source(ModelError::from_error(
                            ErrorKind::Other,
                            &domain,
                            &[],
                        ))),
                    },
                    Ok(output) => Ok(Ok(output)),
                }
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
