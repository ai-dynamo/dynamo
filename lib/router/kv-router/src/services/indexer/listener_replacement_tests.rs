// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_indexer::LowerTierQueryOptions;

async fn matched_chain(index: &Indexer, tokens: &[u32]) -> Vec<ExternalSequenceBlockHash> {
    index.dump_events().await.unwrap();
    let hashes = compute_block_hash_for_seq(
        tokens,
        4,
        BlockHashOptions {
            cache_namespace: Some("tenant"),
            ..Default::default()
        },
    );
    index
        .find_tiered_matches_ref_with_options(
            &hashes,
            LowerTierQueryOptions {
                retain_kv_transfer_chain: true,
            },
        )
        .await
        .unwrap()
        .kv_transfer_candidates()
        .unwrap()
        .block_hashes
        .clone()
}

fn hint(index: &Indexer, worker: u64, chain: &[ExternalSequenceBlockHash]) -> Option<Vec<u64>> {
    index
        .transfer_block_hashes(WorkerWithDpRank::new(worker, 0).into(), chain)
        .map(|ids| ids.iter().map(|hash| hash.0).collect())
}

#[rstest::rstest]
#[tokio::test]
async fn replacing_translated_source_restores_native_hints(
    #[values(1, 2)] threads: usize,
    #[values(false, true)] recover_before_registration: bool,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (_publisher, endpoint, cancel) = setup();
        let mut state = Arc::new(AppState::new_with_cancel_token(threads, cancel.clone()).unwrap());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let store = |ids: [u64; 2]| wire(stored_on(&ids, None, &tokens, None));
        for (worker, ids) in [(1, [101, 102]), (2, [201, 202])] {
            register(&state.registry, &endpoint, TestSource::new(worker, true)).await;
            registered_listener(&state.registry, &endpoint, worker, 0)
                .apply_live_batch(0, &store(ids))
                .await
                .unwrap();
        }
        let previous = registered_listener(&state.registry, &endpoint, 1, 0);
        let old_chain = matched_chain(&previous.indexer, &tokens).await;
        assert_eq!(hint(&previous.indexer, 1, &old_chain), Some(vec![101, 102]));
        for worker in [1, 2] {
            previous
                .indexer
                .declare_recurrent_layout(WorkerWithDpRank::new(worker, 0));
        }
        if recover_before_registration {
            state = recover(state, threads, &cancel).await;
            register(&state.registry, &endpoint, TestSource::new(2, true)).await;
        } else {
            state
                .registry
                .deregister(1, "model", "default")
                .await
                .unwrap();
        }
        register(&state.registry, &endpoint, TestSource::new(1, false)).await;
        let mut replacement = registered_listener(&state.registry, &endpoint, 1, 0);
        // Worker 1 changed source. Worker 2 resumed its original listener.
        let dump = replacement.indexer.dump_events().await.unwrap();
        let recurrent = dump
            .iter()
            .filter(|event| event.kv_cache_group.is_some())
            .map(|event| event.worker_id)
            .collect::<Vec<_>>();
        assert_eq!(recurrent, [2]);
        assert_eq!(hint(&replacement.indexer, 1, &old_chain), None);
        assert_eq!(
            hint(&replacement.indexer, 2, &old_chain),
            Some(vec![201, 202])
        );
        replacement
            .apply_live_batch(0, &store([601, 602]))
            .await
            .unwrap();
        let chain = matched_chain(&replacement.indexer, &tokens).await;
        assert_eq!(hint(&replacement.indexer, 1, &chain), Some(vec![601, 602]));

        // A second peer must be able to resume the native replacement and its evictions.
        state = recover(state, threads, &cancel).await;
        register(&state.registry, &endpoint, TestSource::new(1, false)).await;
        let mut live = registered_listener(&state.registry, &endpoint, 1, 0);
        let chain = matched_chain(&live.indexer, &tokens).await;
        assert_eq!(hint(&live.indexer, 1, &chain), Some(vec![601, 602]));
        live.apply_live_batch(1, &wire(json!(["BlockRemoved", [602, 601], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, 1, 0, &tokens).await, None);
        assert_eq!(hint(&live.indexer, 1, &chain), None);
        assert_eq!(hint(&live.indexer, 2, &chain), Some(vec![201, 202]));
        cancel.cancel();
    })
    .await
    .expect("worker replacement and peer recovery complete");
}

#[rstest::rstest]
#[case::registered_together(false, false)]
#[case::populated_partition(true, false)]
#[case::native_registered_first(false, true)]
#[tokio::test]
async fn native_worker_joining_a_scoped_partition_uses_its_own_ids(
    #[values(1, 2)] threads: usize,
    #[case] store_before_registration: bool,
    #[case] native_first: bool,
) {
    let (_publisher, endpoint, cancel) = setup();
    let registry = WorkerRegistry::new_with_cancel_token(threads, cancel.clone());
    if native_first {
        register(&registry, &endpoint, TestSource::new(2, false)).await;
    }
    register(&registry, &endpoint, TestSource::new(1, true)).await;
    let mut scoped = registered_listener(&registry, &endpoint, 1, 0);
    let store = |block| wire(stored(block));
    if store_before_registration {
        scoped.apply_live_batch(0, &store(101)).await.unwrap();
    }
    if !native_first {
        register(&registry, &endpoint, TestSource::new(2, false)).await;
    }
    if !store_before_registration {
        scoped.apply_live_batch(0, &store(101)).await.unwrap();
    }
    let mut native = registered_listener(&registry, &endpoint, 2, 0);
    let chain = matched_chain(&scoped.indexer, &[1; 4]).await;
    assert_eq!(hint(&native.indexer, 2, &chain), None);
    native.apply_live_batch(0, &store(701)).await.unwrap();
    let chain = matched_chain(&native.indexer, &[1; 4]).await;
    assert_eq!(hint(&native.indexer, 2, &chain), Some(vec![701]));
    assert_eq!(hint(&native.indexer, 1, &chain), Some(vec![101]));
    cancel.cancel();
}

#[rstest::rstest]
#[tokio::test]
async fn enabling_scoped_ids_in_a_live_native_partition_requires_draining_it(
    #[values(1, 2)] threads: usize,
) {
    let (_publisher, endpoint, cancel) = setup();
    let registry = WorkerRegistry::new_with_cancel_token(threads, cancel.clone());
    register(&registry, &endpoint, TestSource::new(1, false)).await;
    // This fresh source keeps the same physical index alive after worker 1 leaves.
    register(&registry, &endpoint, TestSource::new(3, false)).await;
    let mut native = registered_listener(&registry, &endpoint, 1, 0);
    let store = |block| wire(stored(block));
    native.apply_live_batch(0, &store(101)).await.unwrap();
    let add_scoped = |id, group| {
        let source = TestSource {
            group,
            ..TestSource::new(id, true)
        };
        registry.register_test_source(&endpoint, source)
    };
    let error = add_scoped(2, "default").await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Drain them or use a separate routing_group")
    );
    assert!(!registry.has_worker(2));
    let chain = matched_chain(&native.indexer, &[1; 4]).await;
    assert_eq!(hint(&native.indexer, 1, &chain), Some(vec![101]));
    add_scoped(4, "scoped").await.unwrap();
    let mut other = registered_listener(&registry, &endpoint, 4, 0);
    other.apply_live_batch(0, &store(401)).await.unwrap();
    if let Indexer::Single { primary, .. } = &native.indexer {
        let permits = primary.saturate_mutation_queue_for_test().await;
        let mut retiring = Box::pin(registry.deregister(1, "model", "default"));
        assert!(poll_once(retiring.as_mut()).is_pending());
        assert!(!registry.has_worker(1));
        assert!(
            add_scoped(2, "default")
                .await
                .unwrap_err()
                .to_string()
                .contains("native sources share the index")
        );
        drop(permits);
        retiring.await.unwrap();
    } else {
        registry.deregister(1, "model", "default").await.unwrap();
    }
    add_scoped(2, "default").await.unwrap();
    let mut scoped = registered_listener(&registry, &endpoint, 2, 0);
    scoped.apply_live_batch(0, &store(201)).await.unwrap();
    let chain = matched_chain(&scoped.indexer, &[1; 4]).await;
    assert_eq!(hint(&scoped.indexer, 2, &chain), Some(vec![201]));
    assert_eq!(
        hint(
            &other.indexer,
            4,
            &matched_chain(&other.indexer, &[1; 4]).await
        ),
        Some(vec![401])
    );
    cancel.cancel();
}

#[rstest::rstest]
#[tokio::test]
async fn scoped_registration_retires_orphaned_native_ranks(#[values(1, 2)] threads: usize) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (_publisher, endpoint, cancel) = setup();
        let donor = Arc::new(AppState::new_with_cancel_token(threads, cancel.clone()).unwrap());
        let store = |native, medium, rank| {
            wire_rank(stored_on(&[native], None, &[1; 4], Some(medium)), rank)
        };
        for id in [1, 2, 3] {
            register(&donor.registry, &endpoint, TestSource::new(id, false)).await;
            let mut native = registered_listener(&donor.registry, &endpoint, id, 0);
            native
                .apply_live_batch(0, &store(101, "GPU", 0))
                .await
                .unwrap();
            native
                .apply_live_batch(1, &store(101, "CPU", 0))
                .await
                .unwrap();
        }
        registered_listener(&donor.registry, &endpoint, 3, 0)
            .indexer
            .declare_recurrent_layout(WorkerWithDpRank::new(3, 0));
        let state = recover(donor, threads, &cancel).await;
        let registry = &state.registry;
        let key = RoutingPartitionId::new("model", "default");
        let index = registry.index().indexer(&key).unwrap();
        let native_chain = matched_chain(&index, &[1; 4]).await;
        assert_eq!(hint(&index, 1, &native_chain), Some(vec![101]));
        // Worker 1's other rank is fresh. Worker 2 still uses its recovered native
        // rows without a cursor. Worker 3 will register again with scoped IDs.
        let fresh_rank = TestSource {
            dp_rank: 1,
            ..TestSource::new(1, false)
        };
        register(registry, &endpoint, fresh_rank).await;
        register(registry, &endpoint, TestSource::new(2, false)).await;
        let add_scoped = || registry.register_test_source(&endpoint, TestSource::new(3, true));
        assert!(
            add_scoped()
                .await
                .unwrap_err()
                .to_string()
                .contains("native sources share the index")
        );
        let events = index.dump_events().await.unwrap();
        assert!(
            events
                .iter()
                .any(|event| event.worker_id == 3 && event.kv_cache_group.is_some())
        );
        for tier in [StorageTier::Device, StorageTier::HostPinned] {
            for worker in [1, 2, 3] {
                assert!(
                    events
                        .iter()
                        .any(|e| e.worker_id == worker && e.storage_tier == tier)
                );
            }
        }
        registry.deregister(2, "model", "default").await.unwrap();

        if let Indexer::Single { primary, .. } = &index {
            let permits = primary.saturate_mutation_queue_for_test().await;
            {
                let registration = add_scoped();
                tokio::pin!(registration);
                assert!(poll_once(registration.as_mut()).is_pending());
            }
            assert_eq!(registry.legacy_recovered.lock().len(), 2);
            assert!(!index.has_routing_block_ids());
            drop(permits);
        }
        add_scoped().await.unwrap();
        assert!(index.dump_events().await.unwrap().is_empty());
        assert!(registry.legacy_recovered.lock().is_empty());
        assert_eq!(hint(&index, 1, &native_chain), None);

        let mut fresh = registered_listener(registry, &endpoint, 1, 1);
        fresh
            .apply_live_batch(0, &store(601, "GPU", 1))
            .await
            .unwrap();
        let mut scoped = registered_listener(registry, &endpoint, 3, 0);
        scoped
            .apply_live_batch(0, &store(501, "GPU", 0))
            .await
            .unwrap();
        let chain = matched_chain(&index, &[1; 4]).await;
        assert_eq!(hint(&index, 3, &chain), Some(vec![501]));
        assert_eq!(
            index
                .transfer_block_hashes(WorkerWithDpRank::new(1, 1).into(), &chain)
                .as_deref(),
            Some([ExternalSequenceBlockHash(601)].as_slice()),
        );
        cancel.cancel();
    })
    .await
    .expect("a scoped registration retires native peer rows before switching IDs");
}

#[tokio::test]
async fn cancelling_registration_preserves_the_checkpoint_for_retry() {
    let (_publisher, endpoint, cancel) = setup();
    let donor = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
    register(&donor.registry, &endpoint, TestSource::new(1, true)).await;
    let mut live = registered_listener(&donor.registry, &endpoint, 1, 0);
    live.apply_live_batch(0, &wire(stored(101))).await.unwrap();
    let chain = matched_chain(&live.indexer, &[1; 4]).await;
    let state = recover(donor, 1, &cancel).await;
    let key = RoutingPartitionId::new("model", "default");
    let index = state.registry.index().indexer(&key).unwrap();
    // A Rattle primary's lanes are unbounded: it has no mutation queue to fill.
    if matches!(index, Indexer::Rattle { .. }) {
        cancel.cancel();
        return;
    }
    let Indexer::Single { primary, .. } = &index else {
        unreachable!()
    };
    let permits = primary.saturate_mutation_queue_for_test().await;
    {
        let registration = register(&state.registry, &endpoint, TestSource::new(1, false));
        tokio::pin!(registration);
        tokio::select! {
            biased;
            () = &mut registration => panic!("the reset must wait for the mutation queue"),
            () = tokio::task::yield_now() => {}
        }
    }
    assert!(
        state
            .registry
            .recovered
            .lock()
            .contains_key(&(key, WorkerWithDpRank::new(1, 0)))
    );
    drop(permits);
    register(&state.registry, &endpoint, TestSource::new(1, false)).await;
    assert_eq!(hint(&index, 1, &chain), None);
    cancel.cancel();
}
