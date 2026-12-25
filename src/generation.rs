//! Common evidence returned by a completed provider call.
use crate::{ErrorKind, ModelError};
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer, Serialize};

/// Provider-reported charge for the entire generation, including all returned artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderCost {
    #[serde(serialize_with = "rust_decimal::serde::str::serialize")]
    amount: Decimal,
    currency: String,
}

impl ProviderCost {
    /// Parses a nonnegative exact decimal and an ASCII three-letter currency code.
    /// Returns a validation error for invalid or unrepresentable amounts.
    pub fn new(amount: &str, currency: &str) -> Result<Self, ModelError> {
        if currency.len() != 3 || !currency.bytes().all(|c| c.is_ascii_alphabetic()) {
            return Err(ModelError::new(
                ErrorKind::Validation,
                "expected a three-letter currency code",
            ));
        }
        let invalid = || {
            ModelError::new(
                ErrorKind::Validation,
                "expected an exact nonnegative decimal amount",
            )
        };
        let (base, exponent) = amount
            .split_once(['e', 'E'])
            .map_or((amount, None), |(base, exp)| (base, Some(exp)));
        if !base
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
        {
            return Err(invalid());
        }
        let mut value = Decimal::from_str_exact(base).map_err(|_| invalid())?;
        if value < Decimal::ZERO {
            return Err(invalid());
        }
        if exponent.is_some() {
            // Validate the significand above because from_scientific alone permits rounding it.
            value = Decimal::from_scientific(amount).map_err(|_| invalid())?;
        }
        Ok(Self {
            amount: value,
            currency: currency.to_ascii_uppercase(),
        })
    }

    /// Returns the exact amount in the reported currency.
    pub fn amount(&self) -> Decimal {
        self.amount
    }

    /// Returns the uppercase currency code.
    pub fn currency(&self) -> &str {
        &self.currency
    }
}

impl<'de> Deserialize<'de> for ProviderCost {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            amount: String,
            currency: String,
        }
        let wire = Wire::deserialize(deserializer)?;
        Self::new(&wire.amount, &wire.currency).map_err(serde::de::Error::custom)
    }
}
