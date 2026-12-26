//! Explicit compatibility registration for frozen 0.4.2 provider fixtures.
pub fn registry() -> modelcogs::registry::ProviderRegistry {
    let registry = modelcogs::registry::ProviderRegistry::with_builtin_transports();
    #[cfg(feature = "builtin-catalog")]
    let registry = registry
        .with_catalog(&modelcogs::catalog::ModelCatalog::builtin())
        .unwrap();
    registry
}

/// Rebinds a frozen baseline definition to a synthetic test route through the public catalogue.
#[cfg(feature = "builtin-catalog")]
#[allow(dead_code)]
pub trait FixtureBindings {
    fn with_fixture_model(self, target: &str, source: &str) -> Result<Self, modelcogs::ModelError>
    where
        Self: Sized;
}

#[cfg(feature = "builtin-catalog")]
impl FixtureBindings for modelcogs::registry::ProviderRegistry {
    fn with_fixture_model(self, target: &str, source: &str) -> Result<Self, modelcogs::ModelError> {
        let builtin = modelcogs::catalog::ModelCatalog::builtin();
        let entry = builtin
            .entries()
            .iter()
            .find(|entry| entry.url() == source)
            .ok_or_else(|| {
                modelcogs::ModelError::new(
                    modelcogs::ErrorKind::Validation,
                    "unknown fixture model",
                )
            })?;
        let mut catalog = modelcogs::catalog::ModelCatalog::new();
        let mut target = modelcogs::catalog::ModelEntry::new(target);
        for name in entry.translators() {
            catalog = catalog.with_translator(name, builtin.definitions()[name].clone())?;
            target = target.with_translator(name);
        }
        self.with_catalog(&catalog.with_model(target)?)
    }
}
