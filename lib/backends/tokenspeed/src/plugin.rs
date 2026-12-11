// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TokenSpeed as an engine plugin: the `tokenspeed` engine type, for the direct host. A frontend
//! resolves it by name and serves the engine itself, with no sidecar beside it.

use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::*;
use futures::FutureExt;

use crate::engine::{TokenspeedEngine, TokenspeedEngineOptions};

/// The engine type TokenSpeed registers as.
pub const ENGINE_TYPE: &str = "tokenspeed";

/// The query parameter of an `--engine-url` that names the engine's
/// attention-DP rank count, its `--data-parallel-size`.
const RANKS_PARAMETER: &str = "data-parallel-size";

/// One `--engine-url`: `tcp://HOST:PORT[?data-parallel-size=N]`.
///
/// TokenSpeed reverses the usual direction: the frontend binds this address
/// and the engine dials it (`--data-parallel-address HOST
/// --data-parallel-rpc-port PORT`). The engine is then told the request and
/// output sockets on the same `HOST`, so it must be an address of this
/// frontend the engine can reach, not a wildcard. The client waits for a set
/// number of ranks, so an engine with several names how many.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineUrl {
    pub host: String,
    pub port: u16,
    pub ranks: u16,
}

impl EngineUrl {
    pub fn parse(url: &str) -> Result<Self, DynamoError> {
        let trimmed = url.trim();
        let rest = match trimmed.split_once("://") {
            Some(("tcp", rest)) => rest,
            Some(_) => {
                return Err(invalid_argument(format!(
                    "unsupported scheme in `--engine-url` `{url}`: TokenSpeed takes tcp://HOST:PORT"
                )));
            }
            None => trimmed,
        };
        let (authority, query) = rest.split_once('?').unwrap_or((rest, ""));
        let authority = authority.trim_end_matches('/');
        let parsed = authority.rsplit_once(':').and_then(|(host, port)| {
            let port = port.parse::<u16>().ok().filter(|port| *port != 0)?;
            (!host.is_empty()).then_some((host, port))
        });
        let Some((host, port)) = parsed else {
            return Err(invalid_argument(format!(
                "`--engine-url` `{url}` must be tcp://HOST:PORT, the address TokenSpeed dials"
            )));
        };
        if matches!(host, "*" | "0.0.0.0" | "[::]") {
            return Err(invalid_argument(format!(
                "`--engine-url` `{url}` must name an address of this frontend the engine can reach, not a wildcard"
            )));
        }
        let mut ranks = 1;
        for parameter in query.split('&').filter(|parameter| !parameter.is_empty()) {
            let parsed = parameter
                .strip_prefix(RANKS_PARAMETER)
                .and_then(|value| value.strip_prefix('='))
                .and_then(|value| value.parse::<u16>().ok())
                .filter(|ranks| *ranks > 0);
            ranks = parsed.ok_or_else(|| {
                invalid_argument(format!(
                    "`--engine-url` `{url}` takes only `?{RANKS_PARAMETER}=N`, got `{parameter}`"
                ))
            })?;
        }
        Ok(Self {
            host: host.to_string(),
            port,
            ranks,
        })
    }

    /// The address the engine dials.
    pub fn handshake_address(&self) -> String {
        format!("tcp://{}:{}", self.host, self.port)
    }

    /// One spelling per engine, which names it in discovery.
    pub fn normalized(&self) -> String {
        let address = self.handshake_address();
        if self.ranks > 1 {
            format!("{address}?{RANKS_PARAMETER}={}", self.ranks)
        } else {
            address
        }
    }
}

/// Register the `tokenspeed` engine type for the direct host, with its own address parser
/// ([`EngineUrl`]): the address is one the host binds, not a gRPC endpoint it dials. It takes no
/// parameters: the address carries the engine's rank count.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register_with_address(
        ENGINE_TYPE,
        &[EngineHost::Direct],
        Arc::new(|url: &str| Ok(EngineUrl::parse(url)?.normalized())),
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            Ok(engine_factory())
        }),
    )
}

/// Build each target with [`TokenspeedEngine::connect`]: bind the target's address, wait for
/// every rank to dial in, and register the engine from what it reports at the handshake: its
/// role (aggregated, prefill or decode), served name, context window, KV capacity, and a
/// prefill engine's bootstrap address.
///
/// The engine reports its served name only, so the tokenizer comes from the frontend's
/// `--model-path` unless the served name is itself a local path or a Hugging Face ID.
pub fn engine_factory() -> EngineFactory {
    Arc::new(move |target: EngineTarget| {
        async move {
            let url = EngineUrl::parse(&target.url)?;
            let (engine, config) = TokenspeedEngine::connect(TokenspeedEngineOptions {
                handshake_address: url.handshake_address(),
                socket_host: url.host.clone(),
                first_engine_index: 0,
                num_engines: url.ranks,
                // The host retries a failed build, so this only bounds how long one bind
                // waits before it is made again.
                handshake_timeout: Duration::from_secs(3600),
                send_timeout: Duration::from_secs(60),
                model_path: None,
                kv_events_host: url.host,
                kv_events_endpoint: None,
                worker: target.worker,
            })
            .await?;
            Ok(EngineBuild::one(EngineKind::Llm(Arc::new(engine)), config))
        }
        .boxed()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenspeed_registers_for_the_direct_host_only() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert_eq!(registry.hosts(ENGINE_TYPE), Some(&[EngineHost::Direct][..]));
    }

    #[test]
    fn engine_urls_normalize_and_reject_what_an_engine_cannot_dial() {
        let normalized = |url: &str| EngineUrl::parse(url).unwrap().normalized();
        assert_eq!(normalized("10.0.0.7:30500"), "tcp://10.0.0.7:30500");
        assert_eq!(
            normalized(" tcp://10.0.0.7:30500/ "),
            "tcp://10.0.0.7:30500"
        );
        assert_eq!(
            normalized("tcp://10.0.0.7:30500?data-parallel-size=1"),
            "tcp://10.0.0.7:30500"
        );
        let ranked = EngineUrl::parse("tcp://10.0.0.7:30500?data-parallel-size=16").unwrap();
        assert_eq!(ranked.ranks, 16);
        assert_eq!(
            ranked.normalized(),
            "tcp://10.0.0.7:30500?data-parallel-size=16"
        );
        for rejected in [
            "grpc://10.0.0.7:30500",
            "tcp://10.0.0.7",
            "tcp://0.0.0.0:30500",
            "tcp://*:30500",
            "tcp://10.0.0.7:0",
            "tcp://10.0.0.7:30500?data-parallel-size=0",
            "tcp://10.0.0.7:30500?ranks=4",
        ] {
            let error = EngineUrl::parse(rejected).unwrap_err();
            assert!(error.to_string().contains("--engine-url"), "{error}");
        }
    }
}
