// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routing settings each worker role runs with.
//!
//! A frontend routes two kinds of worker pool: serving sets (aggregated or decode), and the
//! prefill pool in front of a decode set. A role's settings come from the frontend's
//! [`RouterConfig`] and from the `router_config` its workers advertise on their model card.
//! The rules that combine the two live here.

use std::borrow::Cow;
use std::time::Duration;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_runtime::pipeline::RouterMode;

use crate::session_affinity::{DecodeSessionAffinityMode, SessionAffinityMode};
use dynamo_model_card::router_config::RouterConfig;
use dynamo_router_protocol::worker_type::WorkerType;

/// Resolve the routing settings of a serving worker set (aggregated or decode).
///
/// A set that advertises a `router_config` replaces the frontend's configuration whole; it
/// does not merge with it. Process-local frontend settings stay the frontend's: worker-selection
/// policy overrides and session-affinity modes.
pub fn serving_set_routing<'a>(
    advertised: Option<&'a RouterConfig>,
    frontend: &'a RouterConfig,
) -> Cow<'a, RouterConfig> {
    let Some(advertised) = advertised else {
        return Cow::Borrowed(frontend);
    };

    let mut routing = advertised.clone();
    routing.kv_router_config.router_prefill_policy =
        frontend.kv_router_config.router_prefill_policy.clone();
    routing.kv_router_config.router_decode_policy =
        frontend.kv_router_config.router_decode_policy.clone();
    routing.session_affinity_mode = frontend.session_affinity_mode;
    routing.decode_session_affinity_mode = frontend.decode_session_affinity_mode;
    Cow::Owned(routing)
}

/// Resolve the effective `(session_affinity_ttl_secs, session_affinity_mode)` for a
/// serving worker set, or `None` when session affinity is disabled for that set.
///
/// When `worker_type == WorkerType::Decode`, `routing.decode_session_affinity_mode`
/// overrides the global session affinity setting (`DecodeSessionAffinityMode::None`
/// disables decode session affinity completely so decode worker selection such as
/// `least-loaded` is never masked by multi-turn pinning). Prefill and aggregated
/// worker sets are unaffected.
pub fn serving_set_session_affinity(
    routing: &RouterConfig,
    worker_type: WorkerType,
) -> Option<(u64, SessionAffinityMode)> {
    let ttl_secs = routing.session_affinity_ttl_secs?;
    if worker_type != WorkerType::Decode {
        return Some((ttl_secs, routing.session_affinity_mode));
    }
    match routing.decode_session_affinity_mode {
        None => Some((ttl_secs, routing.session_affinity_mode)),
        Some(DecodeSessionAffinityMode::None) => None,
        Some(DecodeSessionAffinityMode::Hard) => Some((ttl_secs, SessionAffinityMode::Hard)),
        Some(DecodeSessionAffinityMode::Soft) => Some((ttl_secs, SessionAffinityMode::Soft)),
    }
}

/// What the prefill hop inherits from the decode set it fronts.
#[derive(Debug)]
pub(crate) struct DecodeRouting {
    pub(crate) router_mode: RouterMode,
    /// The decode set's KV configuration as handed to the prefill router. `None` leaves an
    /// inheriting prefill KV router on its defaults.
    pub(crate) kv_router_config: Option<KvRouterConfig>,
    pub(crate) session_affinity_ttl: Option<Duration>,
    pub(crate) session_affinity_mode: SessionAffinityMode,
}

/// The routing settings the prefill hop runs with.
#[derive(Debug)]
pub(crate) struct PrefillRouting {
    pub(crate) router_mode: RouterMode,
    pub(crate) kv_router_config: Option<KvRouterConfig>,
    pub(crate) session_affinity_ttl: Option<Duration>,
    pub(crate) session_affinity_mode: SessionAffinityMode,
    /// Whether the prefill workers advertised their own `router_config`.
    pub(crate) is_advertised: bool,
}

/// Resolve the routing settings of the prefill hop.
///
/// Prefill workers that advertise a `router_config` govern the hop. Its mode, KV configuration
/// and session-affinity TTL are taken whole, so an advertisement with no TTL means no affinity,
/// not the decode set's TTL. Workers that advertise nothing inherit the decode set's settings.
/// That is what lets a deployment run KV-routed prefill in front of round-robin decode. The
/// session-affinity mode is always the decode set's, which is the frontend's.
///
/// One part of the decode set's configuration reaches an advertised hop: its policy file, when
/// the advertisement names none. The request classifier runs on this hop and resolves the
/// classes it selects there, so the file's policy classes must be this hop's too; its worker
/// selection and classifier settings come with it. The file's `router` section does not: it is
/// tuning, which the advertisement replaces.
///
/// Whichever KV configuration the hop gets, it tracks neither active nor output blocks: prefill
/// routing is prompt-side, and crediting decode blocks here would double-count load. The policy
/// file's `router` settings are finalized first, because the KV router applies them again and
/// would turn both back on. An unreadable policy file is the error.
pub(crate) fn prefill_routing(
    advertised: Option<RouterConfig>,
    decode: DecodeRouting,
) -> Result<PrefillRouting, String> {
    let Some(advertised) = advertised else {
        return Ok(PrefillRouting {
            router_mode: decode.router_mode,
            kv_router_config: decode
                .kv_router_config
                .map(without_block_tracking)
                .transpose()?,
            session_affinity_ttl: decode.session_affinity_ttl,
            session_affinity_mode: decode.session_affinity_mode,
            is_advertised: false,
        });
    };

    let mut advertised_kv = advertised.kv_router_config;
    if advertised_kv.router_policy_config.is_none()
        && let Some(mut decode_kv) = decode.kv_router_config
        && decode_kv.router_policy_config.is_some()
    {
        // Finalizing applies the file's `router` section to the decode set's copy and drops
        // it from the parsed file, so it is not applied over the advertised settings below.
        decode_kv.finalize_policy_config()?;
        advertised_kv.router_policy_config = decode_kv.router_policy_config;
        if let Some(cached) = decode_kv.policy_config_cache.into_inner() {
            let _ = advertised_kv.policy_config_cache.set(cached);
        }
    }
    Ok(PrefillRouting {
        router_mode: advertised.router_mode,
        kv_router_config: Some(without_block_tracking(advertised_kv)?),
        session_affinity_ttl: advertised
            .session_affinity_ttl_secs
            .map(Duration::from_secs),
        session_affinity_mode: decode.session_affinity_mode,
        is_advertised: true,
    })
}

fn without_block_tracking(mut config: KvRouterConfig) -> Result<KvRouterConfig, String> {
    config.finalize_policy_config()?;
    config.router_track_active_blocks = false;
    config.router_track_output_blocks = false;
    Ok(config)
}

/// Log the settings a serving worker set routes with, each time its pipeline is built.
///
/// These are the resolved values, not what a card or a flag asked for: an advertisement
/// replaces the frontend's configuration whole, so a worker set that names a mode without
/// restating its tuning runs on defaults, and this line is what shows it.
pub fn log_serving_set_routing(
    model_name: &str,
    group: &str,
    worker_type: WorkerType,
    advertised: bool,
    routing: &RouterConfig,
) {
    let session_affinity = serving_set_session_affinity(routing, worker_type);
    tracing::info!(
        model_name,
        group = %group,
        ?worker_type,
        router_mode = ?routing.router_mode,
        advertised,
        session_affinity_ttl = ?session_affinity.map(|(ttl, _)| Duration::from_secs(ttl)),
        session_affinity_mode = ?session_affinity.map(|(_, mode)| mode),
        busy_thresholds = ?routing.load_threshold_config,
        kv_tuning = ?routing
            .router_mode
            .is_kv_routing()
            .then_some(&routing.kv_router_config),
        "Activating router"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(router_mode: RouterMode, session_affinity_ttl: Option<Duration>) -> DecodeRouting {
        DecodeRouting {
            router_mode,
            kv_router_config: None,
            session_affinity_ttl,
            session_affinity_mode: SessionAffinityMode::Hard,
        }
    }

    #[test]
    fn advertised_prefill_config_takes_the_policy_file_without_its_router_section() {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            r#"
router:
  host_cache_hit_weight: 0.9
default_policy_class: interactive
policy_classes:
  - name: interactive
    quantum: 1
    queue_policy: fcfs
  - name: batch
    quantum: 1
    queue_policy: fcfs
"#,
        )
        .unwrap();
        let frontend = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        let advertised = KvRouterConfig {
            host_cache_hit_weight: 0.25,
            ..Default::default()
        };

        let routing = prefill_routing(
            Some(RouterConfig::new(RouterMode::KV, advertised)),
            DecodeRouting {
                kv_router_config: Some(frontend),
                ..decode(RouterMode::KV, None)
            },
        )
        .unwrap();
        let config = routing.kv_router_config.unwrap();
        // The classes the classifier selects resolve on the advertised hop.
        let profile = config.policy_profile(None).unwrap();
        assert_eq!(profile.resolve_class_index(Some("batch")), Ok(1));
        // The file's tuning does not replace what the card advertised.
        assert_eq!(config.host_cache_hit_weight, 0.25);
    }

    #[test]
    fn worker_router_config_preserves_frontend_policy_selections() {
        let mut frontend = RouterConfig {
            session_affinity_mode: SessionAffinityMode::Soft,
            ..Default::default()
        };
        frontend.kv_router_config.router_prefill_policy = Some("frontend-prefill".to_string());
        frontend.kv_router_config.router_decode_policy = Some("frontend-decode".to_string());

        let mut worker = RouterConfig::default();
        worker.kv_router_config.router_temperature = 0.75;
        worker.kv_router_config.router_policy_config = Some("worker-policy.yaml".to_string());

        let effective = serving_set_routing(Some(&worker), &frontend);
        assert_eq!(effective.kv_router_config.router_temperature, 0.75);
        assert_eq!(
            effective.kv_router_config.router_policy_config.as_deref(),
            Some("worker-policy.yaml")
        );
        assert_eq!(
            effective.kv_router_config.router_prefill_policy.as_deref(),
            Some("frontend-prefill")
        );
        assert_eq!(
            effective.kv_router_config.router_decode_policy.as_deref(),
            Some("frontend-decode")
        );
        assert_eq!(effective.session_affinity_mode, SessionAffinityMode::Soft);
        assert!(worker.kv_router_config.router_prefill_policy.is_none());
        assert!(worker.kv_router_config.router_decode_policy.is_none());
    }

    #[test]
    fn silent_prefill_pool_inherits_the_decode_set() {
        let mut decode = decode(RouterMode::RoundRobin, None);
        decode.kv_router_config = Some(KvRouterConfig {
            router_temperature: 0.5,
            router_track_active_blocks: true,
            ..Default::default()
        });

        let resolved = prefill_routing(None, decode).unwrap();

        assert_eq!(resolved.router_mode, RouterMode::RoundRobin);
        let kv_router_config = resolved.kv_router_config.expect("decode KV config");
        assert_eq!(kv_router_config.router_temperature, 0.5);
        assert!(!kv_router_config.router_track_active_blocks);
        assert!(!resolved.is_advertised);
    }

    #[test]
    fn session_affinity_ttl_is_taken_whole_or_not_at_all() {
        // An advertisement replaces the decode set's configuration rather than merging, so a
        // card that advertises without a TTL means "no affinity", not "inherit the
        // frontend's". A card advertising nothing means inherit.
        let decode_ttl = Some(Duration::from_secs(300));
        let advertised = RouterConfig::new(RouterMode::KV, KvRouterConfig::default());
        assert_eq!(
            prefill_routing(Some(advertised), decode(RouterMode::KV, decode_ttl))
                .unwrap()
                .session_affinity_ttl,
            None,
        );
        assert_eq!(
            prefill_routing(None, decode(RouterMode::KV, decode_ttl))
                .unwrap()
                .session_affinity_ttl,
            decode_ttl,
        );
    }

    #[test]
    fn advertised_prefill_kv_config_never_tracks_active_blocks() {
        let mut advertised = RouterConfig::new(RouterMode::KV, KvRouterConfig::default());
        advertised.kv_router_config.router_track_active_blocks = true;
        advertised.kv_router_config.router_temperature = 0.5;

        let resolved =
            prefill_routing(Some(advertised), decode(RouterMode::RoundRobin, None)).unwrap();

        assert_eq!(resolved.router_mode, RouterMode::KV);
        let kv_router_config = resolved.kv_router_config.expect("advertised KV config");
        assert!(!kv_router_config.router_track_active_blocks);
        assert_eq!(kv_router_config.router_temperature, 0.5);
    }

    #[test]
    fn prefill_hop_never_tracks_output_blocks() {
        let by_flag = KvRouterConfig {
            router_track_output_blocks: true,
            ..Default::default()
        };
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            "router:\n  router_track_output_blocks: true\n",
        )
        .unwrap();
        let mut by_policy_file = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        by_policy_file.apply_policy_config().unwrap();
        // A silent pool gets the frontend's config with active blocks already off.
        let handed_down = |frontend: &KvRouterConfig| KvRouterConfig {
            router_track_active_blocks: false,
            ..frontend.clone()
        };
        for (case, advertised, inherited) in [
            ("inherited, set by flag", None, Some(handed_down(&by_flag))),
            (
                "inherited, set in the policy file",
                None,
                Some(handed_down(&by_policy_file)),
            ),
            (
                "advertised",
                Some(RouterConfig::new(RouterMode::KV, by_flag)),
                None,
            ),
        ] {
            let mut decode = decode(RouterMode::KV, None);
            decode.kv_router_config = inherited;
            let mut resolved = prefill_routing(advertised, decode)
                .unwrap()
                .kv_router_config
                .expect("KV config");
            // The KV router applies the policy file again, then validates. An
            // invalid config keeps the hop from ever activating.
            resolved.apply_policy_config().unwrap();
            assert_eq!(resolved.validate(), Ok(()), "{case}");
            assert!(!resolved.router_track_active_blocks, "{case}");
            assert!(!resolved.router_track_output_blocks, "{case}");
        }
    }

    #[test]
    fn decode_session_affinity_none_decouples_decode_from_prefill_hard_affinity() {
        let mut frontend = RouterConfig {
            router_mode: RouterMode::KV,
            session_affinity_ttl_secs: Some(14_400),
            session_affinity_mode: SessionAffinityMode::Hard,
            decode_session_affinity_mode: Some(DecodeSessionAffinityMode::None),
            ..Default::default()
        };
        frontend.kv_router_config.router_decode_policy = Some("least-loaded".to_string());

        let worker = RouterConfig {
            router_mode: RouterMode::KV,
            session_affinity_ttl_secs: Some(14_400),
            ..Default::default()
        };
        let effective = serving_set_routing(Some(&worker), &frontend);

        assert_eq!(
            effective.kv_router_config.router_decode_policy.as_deref(),
            Some("least-loaded")
        );
        // Decode disables session affinity completely so least-loaded is never masked.
        assert_eq!(
            serving_set_session_affinity(&effective, WorkerType::Decode),
            None
        );
        assert_eq!(
            serving_set_session_affinity(&effective, WorkerType::Aggregated),
            Some((14_400, SessionAffinityMode::Hard))
        );
        let prefill = prefill_routing(
            None,
            DecodeRouting {
                router_mode: effective.router_mode,
                kv_router_config: Some(effective.kv_router_config.clone()),
                session_affinity_ttl: effective.session_affinity_ttl_secs.map(Duration::from_secs),
                session_affinity_mode: effective.session_affinity_mode,
            },
        )
        .unwrap();
        assert_eq!(
            prefill.session_affinity_ttl,
            Some(Duration::from_secs(14_400))
        );
        assert_eq!(prefill.session_affinity_mode, SessionAffinityMode::Hard);

        let mut soft_decode = effective.into_owned();
        soft_decode.decode_session_affinity_mode = Some(DecodeSessionAffinityMode::Soft);
        assert_eq!(
            serving_set_session_affinity(&soft_decode, WorkerType::Decode),
            Some((14_400, SessionAffinityMode::Soft))
        );

        // Hard/Soft override stays disabled when global session affinity TTL is unset.
        soft_decode.session_affinity_ttl_secs = None;
        assert_eq!(
            serving_set_session_affinity(&soft_decode, WorkerType::Decode),
            None
        );
    }
}
