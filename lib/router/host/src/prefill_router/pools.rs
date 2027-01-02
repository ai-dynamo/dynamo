// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare compatible prefill groups after tokenization. The decode leg travels
//! with the winning binding, never with the pipeline that supplied the tokenizer.

use super::*;
use crate::plugins::RouterPluginBuilder;
use dynamo_scheduler::host::PromptView;
use dynamo_worker_selection::{SelectionConfig, WorkerSelectionPolicy};

// Scratch belongs to a synchronous walk. Never hold it across an await or
// borrow the policy used by any queue actor. Keep at most one policy per thread.
thread_local! {
    static POLICY: std::cell::RefCell<Option<(SelectionConfig, WorkerSelectionPolicy)>> =
        const { std::cell::RefCell::new(None) };
}

fn choose_pool(
    config: SelectionConfig,
    pools: Vec<PrefillLookup>,
    id: &str,
) -> Option<(usize, Box<PrefillLookup>)> {
    POLICY.with_borrow_mut(|cached| {
        if cached.as_ref().is_none_or(|(last, _)| last != &config) {
            let policy = dynamo_router_policies::default_policy(config.clone(), "prefill");
            *cached = Some((config, policy));
        }
        PrefillLookup::choose(pools, id, &cached.as_ref()?.1)
    })
}

/// A decode host and the exact prefill binding validated against discovery.
pub struct PrefillGroup {
    pub(super) router: Arc<PrefillRouter>,
    pub(super) binding: Arc<PrefillBinding>,
    pub(super) decode: Arc<RoutingHost>,
}

impl PrefillGroup {
    pub(super) fn snapshot(
        router: Arc<PrefillRouter>,
        group: &str,
        generation: u64,
    ) -> Option<Self> {
        // The frontend's resolved plugins carry the built-in default as a factory.
        let builtin_policy = matches!(
            router.selection_policy,
            Some(SelectionPolicySource::Registry)
        ) || router
            .plugins
            .as_ref()
            .is_some_and(RouterPluginBuilder::uses_host_default_worker_selection);
        if router.cancel_token.is_cancelled()
            || router.conditional_disagg_enabled()
            || !builtin_policy
        {
            return None;
        }
        let decode = router.decode_routing_host.get()?.clone();
        let binding = router.binding()?;
        let WorkerSetTargetId::Committed {
            group: bound_group,
            generation: bound_generation,
        } = &binding.target_id
        else {
            return None;
        };
        if bound_group != group
            || *bound_generation != generation
            || binding.owns_request_classifier
            || binding.encoder_result_requires_prefill
        {
            return None;
        }
        let kv = binding.router.kv_router_if_enabled()?;
        let cfg = kv.kv_router_config();
        if !cfg.use_kv_events
            || cfg.use_remote_indexer
            || !cfg.router_track_prefill_tokens
            || cfg.router_prefill_load_model.is_enabled()
            || !kv.default_prefill_policy
        {
            return None;
        }
        Some(Self {
            router,
            binding,
            decode,
        })
    }

    fn ready(&self) -> bool {
        self.decode.has_free_workers()
            && self.binding.router.has_free_workers()
            && !self.router.cancel_token.is_cancelled()
            && self.router.lifecycle_state() == PrefillLifecycleState::Active
            && self
                .router
                .binding()
                .is_some_and(|b| Arc::ptr_eq(&b, &self.binding))
    }
}

fn unbound_tokens(req: &PreprocessedRequest) -> bool {
    !req.token_ids.is_empty()
        && !req.preserve_selected_worker_set
        && req.prompt_embeds.is_none()
        && req.multi_modal_data.is_none()
        && req.multi_modal_uuids.is_none()
        && req.mm_routing_info.is_none()
        && req.encoder_result.is_none()
        && req.bootstrap_info.is_none()
        && req.prefill_result.is_none()
        && !req.staged_kv_cleanup
        && req.kv_hint.is_none()
        && req.agent_context.is_none()
        && req.router_config_override.is_none()
        && req
            .migration_state
            .as_ref()
            .is_none_or(|state| state.excluded_worker_ids().is_empty())
        && !crate::lora_routing::requires_policy(req)
        && req.routing.as_ref().is_none_or(|h| {
            h.backend_instance_id.is_none()
                && h.prefill_worker_id.is_none()
                && h.decode_worker_id.is_none()
                && h.dp_rank.is_none()
                && h.prefill_dp_rank.is_none()
                && h.lora_name.is_none()
                && h.allowed_worker_ids.is_none()
                && h.routing_constraints.is_none()
        })
}

impl PrefillRouter {
    pub(super) async fn choose_pair(
        &self,
        req: &PreprocessedRequest,
        id: &str,
    ) -> Option<(PrefillGroup, Option<Box<PrefillLookup>>)> {
        let mut pairs = self.provider.prefill_groups(&self.model_name);
        // A retained processor from a retired generation cannot join its successor.
        if pairs.len() < 2 || !pairs.iter().any(|p| std::ptr::eq(self, p.router.as_ref())) {
            return None;
        }
        pairs.retain(PrefillGroup::ready);
        let first = pairs.first()?.binding.router.kv_router().kv_router_config();
        let config = SelectionConfig::from(first);
        if pairs.iter().any(|p| {
            let cfg = p.binding.router.kv_router().kv_router_config();
            SelectionConfig::from(cfg) != config
                || cfg.router_track_active_blocks != first.router_track_active_blocks
                || cfg.router_assume_kv_reuse != first.router_assume_kv_reuse
        }) {
            return None;
        }
        if pairs.len() == 1 {
            return Some((pairs.pop()?, None));
        }
        let prompt = PromptView {
            token_ids: Some(&req.token_ids),
            cache_namespace: req
                .routing
                .as_ref()
                .and_then(|h| h.cache_namespace.as_deref()),
            lora_name: None,
            mm_routing_info: None,
            block_mm_infos: None,
            block_hashes: None,
            sequence_hashes: None,
            isl_tokens: None,
            lookahead_tokens: None,
        };
        let pools = futures::future::join_all(pairs.iter().map(|pair| {
            let kv = pair.binding.router.kv_router();
            kv.selection.prefill_pool(
                PromptView {
                    lookahead_tokens: Some(kv.lookahead_tokens),
                    ..prompt
                },
                first.router_track_active_blocks,
            )
        }))
        .await
        .into_iter()
        .collect::<Option<Vec<_>>>()?;
        let (index, lookup) = choose_pool(config, pools, id)?;
        let winner = pairs.swap_remove(index);
        winner.ready().then_some((winner, Some(lookup)))
    }

    pub(super) fn compare_groups(&self, req: &PreprocessedRequest) -> bool {
        self.decode_routing_host.get().is_some()
            && !self.conditional_disagg_enabled()
            && unbound_tokens(req)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::inference_request;
    use super::*;
    use crate::{KvRouter, tests::make_test_component};
    use dynamo_kv_router::{config::KvRouterConfig, plugins::host::RouterPluginRegistryHostExt};
    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
    use dynamo_router_protocol::{worker::WorkerWithDpRank, worker_type::WorkerType};
    use dynamo_runtime::{component::Client, prelude::DistributedRuntimeProvider};
    use dynamo_state_sync::load::SchedulerLoadSender;
    use std::collections::HashMap;
    use std::time::Duration;

    #[test]
    fn prefill_pools_preserve_explicit_targets() {
        let mut request = inference_request();
        request.routing_mut().cache_namespace = Some("tenant".into());
        assert!(unbound_tokens(&request));
        request.routing_mut().prefill_worker_id = Some(0);
        assert!(!unbound_tokens(&request));
        request.routing_mut().prefill_worker_id = None;
        request.routing_mut().decode_worker_id = Some(9);
        assert!(!unbound_tokens(&request));
    }

    #[test]
    fn prefill_pools_skip_retries_with_excluded_workers() {
        let mut request = inference_request();
        let migration = MigrationState::default();
        request.migration_state = Some(migration.clone());
        assert!(unbound_tokens(&request));
        migration.record_failure(7, None);
        assert!(!unbound_tokens(&request));
    }

    struct Group {
        kv: Arc<KvRouter>,
        _workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
        router: Arc<PrefillRouter>,
        decode: Client,
        host: Arc<RoutingHost>,
    }

    async fn build(provider: &Arc<provider::TestEndpointProvider>, name: &str) -> Group {
        build_with_plugins(provider, name, RouterPluginBuilder::default()).await
    }

    async fn build_with_plugins(
        provider: &Arc<provider::TestEndpointProvider>,
        name: &str,
        plugins: RouterPluginBuilder,
    ) -> Group {
        let config = KvRouterConfig {
            router_queue_threshold: Some(0.0),
            router_temperature: 0.0,
            router_track_prefill_tokens: true,
            router_event_threads: 1,
            use_kv_events: true,
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let component = make_test_component(name).await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await.unwrap();
        let (tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
        let token = component.drt().child_token();
        let router = KvRouter::new_with_worker_role_and_scheduler_load(
            endpoint.clone(),
            client.clone(),
            workers,
            None,
            2,
            plugins.selection_policy(),
            Some(config),
            None,
            Some(WorkerType::Prefill),
            "prefill",
            None,
            0,
            None,
            None,
            SchedulerLoadSender::disabled(token.child_token()),
            token,
            true,
        )
        .await
        .unwrap();
        let kv = Arc::new(router);
        let p = Arc::new(
            RoutingHost::builder(client.clone(), RouterMode::KV)
                .kv_router(kv.clone())
                .build()
                .await
                .unwrap(),
        );
        let decode = component.endpoint("decode").client().await.unwrap();
        let d = Arc::new(
            RoutingHost::builder(decode.clone(), RouterMode::KV)
                .kv_router(kv.clone())
                .build()
                .await
                .unwrap(),
        );
        let (_tx, rx) = tokio::sync::oneshot::channel();
        let router = PrefillRouter::new_with_plugins(
            Some(rx),
            provider.clone(),
            RouterMode::KV,
            false,
            2,
            None,
            plugins,
            None,
            None,
            SessionAffinityMode::Hard,
            "test".into(),
            name.into(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            CancellationToken::new(),
            None,
        );
        router.set_decode_routing_host(d.clone()).unwrap();
        router.set_test_binding(Some(Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Committed {
                group: name.into(),
                generation: 1,
            },
            endpoint_id: endpoint.id(),
            router: p,
            prefill_router_mode: RouterMode::KV,
            encoder_result_requires_prefill: false,
            owns_request_classifier: false,
        })));
        provider.groups.lock().push(Arc::downgrade(&router));

        tokio::time::timeout(Duration::from_secs(5), async {
            while kv
                .get_potential_loads(&[1, 2], None, None, None, None)
                .await
                .unwrap()
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        kv.client.override_discovered_instances(vec![7]);
        kv.client.override_instance_avail(vec![7]);
        decode.override_discovered_instances(vec![9]);
        decode.override_instance_avail(vec![9]);
        Group {
            kv,
            _workers: tx,
            router,
            decode,
            host: d,
        }
    }

    #[tokio::test]
    async fn prefill_pools_only_allow_the_implicit_builtin_factory() {
        let provider = Arc::new(provider::TestEndpointProvider::default());
        let registry = crate::plugins::router_plugin_registry();
        let config = KvRouterConfig::default();
        let builtin = registry.resolve_plugins(&config).unwrap();
        let explicit = builtin
            .clone()
            .with_worker_selection(builtin.worker_selection().unwrap().clone());
        let overridden = registry
            .with_default_factory(dynamo_router_policies::default_factory())
            .resolve_plugins(&config)
            .unwrap();
        assert!(overridden.worker_selection().is_some());
        assert!(!overridden.has_custom_worker_selection());

        let builtin =
            build_with_plugins(&provider, "pool-builtin", RouterPluginBuilder::new(builtin)).await;
        let explicit = build_with_plugins(
            &provider,
            "pool-explicit",
            RouterPluginBuilder::new(explicit),
        )
        .await;
        let overridden = build_with_plugins(
            &provider,
            "pool-overridden",
            RouterPluginBuilder::new(overridden),
        )
        .await;

        assert!(builtin.router.routing_group("pool-builtin", 1).is_some());
        assert!(explicit.router.routing_group("pool-explicit", 1).is_none());
        assert!(
            overridden
                .router
                .routing_group("pool-overridden", 1)
                .is_none()
        );
    }

    #[tokio::test]
    async fn prefill_pools_require_the_committed_group_and_generation() {
        let provider = Arc::new(provider::TestEndpointProvider::default());
        let group = build(&provider, "pool-a").await;
        let router = group.router;
        assert!(router.clone().routing_group("pool-a", 1).unwrap().ready());
        assert!(router.clone().routing_group("pool-b", 1).is_none());
        assert!(router.routing_group("pool-a", 2).is_none());
    }

    #[tokio::test]
    async fn prefill_pools_reject_replaced_binding_after_queueing() {
        let provider = Arc::new(provider::TestEndpointProvider::default());
        let a = build(&provider, "pool-a").await;
        let b = build(&provider, "pool-b").await;
        // Enter through A. Only B has decode capacity, but its prefill queue is busy.
        a.decode.set_overloaded_instances(&[9]);
        b.kv.add_request(
            "busy".into(),
            &[42; 128],
            None,
            0,
            None,
            WorkerWithDpRank::new(7, 0),
            None,
            None,
            None,
        )
        .await;
        let request = SingleIn::new(inference_request());
        let id = request.context().id().to_owned();
        let queued = a.router.generate(request, a.host.clone());
        tokio::pin!(queued);
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut queued => panic!("expected a queued request, got {:?}", result.err()),
                _ = async {
                    while b.kv.pending_count() != 1 { tokio::task::yield_now().await; }
                } => {}
            }
            assert_eq!(a.kv.pending_count(), 0);
            let previous = b.router.binding().unwrap();
            b.router.set_test_binding(Some(Arc::new(PrefillBinding {
                target_id: WorkerSetTargetId::Committed {
                    group: "pool-b".into(),
                    generation: 2,
                },
                endpoint_id: previous.endpoint_id.clone(),
                router: previous.router.clone(),
                prefill_router_mode: RouterMode::KV,
                encoder_result_requires_prefill: false,
                owns_request_classifier: false,
            })));
            assert!(provider.prefill_groups("test").is_empty());
            b.kv.free("busy").await.unwrap();
            let err = queued
                .await
                .expect_err("must not send to the retired binding");
            assert_eq!(
                err.downcast_ref::<DynamoError>().unwrap().message(),
                "Prefill target changed during route planning"
            );
            while b.kv.selection.scheduler().has_request(&id) {
                tokio::task::yield_now().await;
            }
            assert!(!a.kv.selection.scheduler().has_request(&id));
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn prefill_pools_compare_prefix_and_load_with_colliding_worker_ids() {
        use dynamo_kv_events::residency::StorageTier;
        use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
        use dynamo_state_sync::indexer;
        let provider = Arc::new(provider::TestEndpointProvider::default());
        let first = build(&provider, "pool-a").await;
        let second = build(&provider, "pool-b").await;
        let (a, b) = (&first.kv, &second.kv);
        let (entry, peer) = (&first.router, &second.router);
        let mut structured = inference_request();
        structured.preserve_selected_worker_set = true;
        assert!(!entry.compare_groups(&structured));
        assert!(!peer.compare_groups(&structured));
        let left = [11, 12, 13, 14, 15];
        let right = [21, 22, 23, 24, 25];
        for (router, tokens) in [(a, &left), (b, &right)] {
            let hashes = compute_block_hash_for_seq(tokens, 2, BlockHashOptions::default());
            router
                .indexer
                .try_apply_event(indexer::test_util::store_event(
                    7,
                    0,
                    1,
                    &[],
                    &hashes.iter().map(|h| h.0).collect::<Vec<_>>(),
                    StorageTier::Device,
                ))
                .await
                .unwrap();
        }
        let pick = async |tokens: &[u32]| {
            let mut request = inference_request();
            request.token_ids = tokens.to_vec().into();
            assert!(entry.compare_groups(&request));
            let (pair, _) = entry
                .choose_pair(&request, "probe")
                .await
                .expect("eligible group");
            if Arc::ptr_eq(&pair.router, entry) {
                assert!(Arc::ptr_eq(&pair.decode, &first.host));
                0
            } else {
                assert!(Arc::ptr_eq(&pair.router, peer));
                assert!(Arc::ptr_eq(&pair.decode, &second.host));
                1
            }
        };
        // Events and catalog updates reach independent indexes asynchronously.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for (router, tokens) in [(a, &left), (b, &right)] {
                let hashes = compute_block_hash_for_seq(tokens, 2, BlockHashOptions::default());
                while router
                    .find_matches_by_tier_for_prompt(hashes.clone(), tokens.len())
                    .await
                    .unwrap()
                    .device
                    .overlap_scores
                    .scores
                    .is_empty()
                {
                    tokio::task::yield_now().await;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(pick(&left).await, 0);
        assert_eq!(pick(&right).await, 1);
        b.add_request(
            "load".into(),
            &[42; 128],
            None,
            0,
            None,
            WorkerWithDpRank::new(7, 0),
            None,
            None,
            None,
        )
        .await;
        assert_eq!(pick(&right).await, 0);
        b.free("load").await.unwrap();
        assert_eq!(pick(&right).await, 1);
        second.decode.set_overloaded_instances(&[9]);
        assert_eq!(pick(&right).await, 0);
        let stale = peer.clone().routing_group("pool-b", 1).unwrap();
        second.decode.set_overloaded_instances(&[]);
        assert!(stale.ready());
        peer.set_test_binding(None);
        assert!(!stale.ready());
    }
}
