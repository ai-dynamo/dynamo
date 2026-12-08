// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A sidecar that builds its engine through the engine's plugin.
//!
//! An engine crate registers its engine type once, with the hosts it supports. A direct-mode
//! frontend resolves it from the registry the Python extension installs. An engine's own sidecar
//! keeps its command line, maps its typed flags to the engine type's parameters
//! ([`EngineParameters::from_serialize`]), and hands them to [`run_target`] with the engine's
//! address and its worker configuration:
//!
//! ```ignore
//! let mut registry = EnginePluginRegistry::default();
//! dynamo_myengine::plugin::register(&mut registry)?;
//! let parameters = EngineParameters::from_serialize(&args.engine_parameters())?;
//! dynamo_sidecar_common::run_target(&registry, "myengine", &parameters, url, worker)
//! ```

use std::future::Future;

use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
use dynamo_backend_common::plugins::{
    EngineBuild, EngineHost, EngineParameters, EnginePluginRegistry, EngineTarget,
};
use dynamo_backend_common::{RuntimeConfig, WorkerConfig};

use crate::SidecarStartupError;

/// Host the engine type `engine_type` in a worker until shutdown: build it as an
/// [`EngineHost::Sidecar`] target at `url`, with `parameters` and the base worker configuration
/// `worker`. An unknown engine type, one that does not support the sidecar host, and rejected
/// parameters fail before the runtime starts. The factory is called on the runtime, as the
/// direct host calls it, so what it rejects in the target, its `url` or `worker`, fails only
/// after the runtime has connected: a caller that must refuse such a setting first checks it
/// before calling this.
pub fn run_target(
    registry: &EnginePluginRegistry,
    engine_type: &str,
    parameters: &EngineParameters,
    url: String,
    worker: WorkerConfig,
) -> anyhow::Result<()> {
    crate::run_engine(bootstrap(registry, engine_type, parameters, url, worker)?)
}

/// What [`run_engine`](crate::run_engine) takes for `engine_type`: the runtime settings and the
/// engine's build. The build calls the factory when the runtime first polls it, not here, so a
/// factory can use the runtime and the log before its first await.
fn bootstrap(
    registry: &EnginePluginRegistry,
    engine_type: &str,
    parameters: &EngineParameters,
    url: String,
    worker: WorkerConfig,
) -> Result<(RuntimeConfig, impl Future<Output = EngineBuild> + use<>), SidecarStartupError> {
    let factory = registry
        .resolve(EngineHost::Sidecar, engine_type, parameters)
        .map_err(|error| SidecarStartupError::from(invalid_argument(error.to_string())))?;
    let runtime = worker.runtime.clone();
    let target = EngineTarget::new(url, EngineHost::Sidecar, worker);
    Ok((runtime, async move { factory(target).await }))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use dynamo_backend_common::plugins::{EngineFactory, EngineProvider};
    use futures::FutureExt;

    use super::*;

    /// An engine type that takes no parameters and must not be built: these runs stop first.
    fn provider() -> EngineProvider {
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            let factory: EngineFactory =
                Arc::new(|_target| async { panic!("startup must fail before the build") }.boxed());
            Ok(factory)
        })
    }

    fn startup_error(
        hosts: &[EngineHost],
        engine_type: &str,
        parameters: &EngineParameters,
    ) -> String {
        let mut registry = EnginePluginRegistry::default();
        registry.register("a", hosts, provider()).unwrap();
        let error = run_target(
            &registry,
            engine_type,
            parameters,
            "http://127.0.0.1:1".to_string(),
            WorkerConfig::default(),
        )
        .unwrap_err();
        assert!(error.downcast_ref::<SidecarStartupError>().is_some());
        error.to_string()
    }

    #[test]
    fn an_unknown_engine_type_fails_before_the_runtime_starts() {
        let error = startup_error(&[EngineHost::Sidecar], "nope", &EngineParameters::empty());
        assert!(
            error.contains(r#"unknown engine type "nope"; available: a"#),
            "{error}"
        );
    }

    #[test]
    fn a_direct_only_engine_type_fails_before_the_runtime_starts() {
        let error = startup_error(&[EngineHost::Direct], "a", &EngineParameters::empty());
        assert!(error.contains("not supported in sidecar mode"), "{error}");
    }

    #[test]
    fn rejected_parameters_fail_before_the_runtime_starts() {
        let parameters = EngineParameters::from_json(r#"{"x": 1}"#).unwrap();
        let error = startup_error(&[EngineHost::Sidecar], "a", &parameters);
        assert!(
            error.contains(r#"invalid parameters for engine type "a""#),
            "{error}"
        );
    }

    #[test]
    fn the_factory_is_called_on_the_runtime_with_the_sidecar_target() {
        let seen = Arc::new(Mutex::new(None));
        let record = seen.clone();
        let mut registry = EnginePluginRegistry::default();
        registry
            .register(
                "a",
                &[EngineHost::Sidecar],
                Arc::new(move |_: &EngineParameters| {
                    let record = record.clone();
                    let factory: EngineFactory = Arc::new(move |target: EngineTarget| {
                        // As in direct mode, a factory can use the runtime before its first
                        // await. This panics when no runtime is running.
                        let _runtime = tokio::runtime::Handle::current();
                        *record.lock().unwrap() = Some(target);
                        async { Err(invalid_argument("not built in this test")) }.boxed()
                    });
                    Ok(factory)
                }),
            )
            .unwrap();
        let worker = WorkerConfig {
            namespace: "serving".to_string(),
            ..WorkerConfig::default()
        };
        let (runtime, build) = bootstrap(
            &registry,
            "a",
            &EngineParameters::empty(),
            "http://127.0.0.1:1".to_string(),
            worker.clone(),
        )
        .unwrap();
        assert_eq!(runtime, worker.runtime);
        assert!(seen.lock().unwrap().is_none(), "called before the runtime");

        let built = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(build);
        assert!(built.is_err());
        let target = seen.lock().unwrap().take().unwrap();
        assert_eq!(target.url, "http://127.0.0.1:1");
        assert_eq!(target.host, EngineHost::Sidecar);
        assert_eq!(target.worker.namespace, "serving");
    }
}
