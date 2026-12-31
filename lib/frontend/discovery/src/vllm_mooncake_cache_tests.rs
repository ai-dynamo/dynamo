// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn key(prefix: &str, rank: u32, group: u32, block: u64) -> String {
    // The low 64 bits of a 32-byte hash are the block hash in vLLM's KV events.
    format!("{prefix}@tp_rank:{rank}@pcp0@dcp0@pp_rank:0@group:{group}@{block:064x}")
}

fn event(event_type: &str, key: &str, medium: &str) -> MooncakeObjectEvent {
    MooncakeObjectEvent {
        event_type: event_type.to_owned(),
        object_key: Some(key.to_owned()),
        medium: Some(medium.to_owned()),
        ..Default::default()
    }
}

fn stored(block: u64) -> MooncakeObjectEvent {
    event("stored", &key("model", 0, 0, block), "cpu")
}

fn learn(index: &PoolIndex, parent: Option<u64>, blocks: &[(u64, u64)]) {
    index.learn(
        parent.map(ExternalSequenceBlockHash),
        blocks
            .iter()
            .map(|&(tokens, block)| (LocalBlockHash(tokens), ExternalSequenceBlockHash(block))),
    );
}

fn hits(index: &PoolIndex, tokens: &[u64]) -> Vec<(u32, u32)> {
    let tokens: Vec<_> = tokens.iter().copied().map(LocalBlockHash).collect();
    let hits = index.hits(&tokens);
    hits.into_iter().map(|run| (run.start, run.end)).collect()
}

/// The objects and the blocks in the pool that `index` tracks.
fn tracked(index: &PoolIndex) -> (usize, usize) {
    let objects = index.objects.0.iter().map(|s| s.read().len()).sum();
    let blocks = index.blocks.0.iter().map(|s| s.read().len()).sum();
    assert_eq!(index.stream.lock().objects, objects);
    (objects, blocks)
}

/// Token hashes 10 to 13 are vLLM's blocks 100 to 103, one after the other.
fn learned() -> PoolIndex {
    let index = PoolIndex::default();
    learn(&index, None, &[(10, 100), (11, 101)]);
    learn(&index, Some(101), &[(12, 102), (13, 103)]);
    index
}

#[test]
fn object_keys_of_both_vllm_layouts_are_read_and_others_are_not() {
    let hash = "11".repeat(24) + "00000000000000aa";
    for layout in ["pp_rank:0", "layers:0-43"] {
        let key = format!("team@org/model@tp_rank:3@pcp0@dcp0@{layout}@group:0@{hash}");
        assert_eq!(parse_object_key(&key), Some(("team@org/model", 0xaa)));
    }
    for key in [
        String::new(),
        // A sliding-window group, SGLang's layout, and hashes that are not one.
        format!("model@tp_rank:0@pcp0@dcp0@pp_rank:0@group:1@{hash}"),
        format!("model_{hash}_0_k"),
        "model@tp_rank:0@group:0@00aa".to_owned(),
        "model@tp_rank:0@group:0@zz000000000000000000".to_owned(),
        "model@tp_rank:0@group:0@\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}".to_owned(),
    ] {
        assert_eq!(parse_object_key(&key), None, "{key}");
    }
}

#[test]
fn stored_objects_are_hits_at_the_positions_of_the_learned_blocks() {
    let index = learned();
    index.apply(None, 1, &[stored(100), stored(101), stored(103)]);
    assert_eq!(hits(&index, &[10, 11, 12, 13, 14]), [(0, 2), (3, 4)]);
    // The same tokens after another prefix are another block.
    assert_eq!(hits(&index, &[99, 11]), []);
    assert_eq!(hits(&index, &[10, 77, 12, 13]), [(0, 1)]);
}

#[test]
fn a_block_is_a_hit_while_any_object_of_it_is_on_any_medium() {
    let index = learned();
    let (first, second) = (key("model", 0, 0, 100), key("model", 1, 0, 100));
    let one = [
        event("stored", &first, "cpu"),
        event("stored", &first, "cpu"),
        event("stored", &first, "disk"),
        event("stored", &second, "cpu"),
    ];
    index.apply(None, 1, &one);
    index.apply(None, 2, &[event("removed", &first, "cpu")]);
    index.apply(None, 3, &[event("removed", &second, "cpu")]);
    assert_eq!(hits(&index, &[10]), [(0, 1)], "still on disk");
    // The master can repeat a removal.
    index.apply(
        None,
        4,
        &[
            event("removed", &first, "disk"),
            event("removed", &first, "disk"),
        ],
    );
    assert_eq!(hits(&index, &[10]), []);
    assert_eq!(tracked(&index), (0, 0));

    index.apply(None, 5, &[stored(100)]);
    index.apply(
        None,
        6,
        &[MooncakeObjectEvent {
            event_type: "cleared".into(),
            ..Default::default()
        }],
    );
    assert_eq!(hits(&index, &[10]), []);
    // What was learned about the blocks stays.
    index.apply(None, 7, &[stored(100)]);
    assert_eq!(hits(&index, &[10]), [(0, 1)]);
}

#[test]
fn a_missed_batch_forgets_the_pool_and_a_repeated_one_is_ignored() {
    let index = learned();
    let removed = event("removed", &key("model", 0, 0, 100), "cpu");
    assert!(!index.apply(None, 10, &[stored(100)]).missed);
    assert!(!index.apply(None, 10, &[removed]).missed);
    assert_eq!(hits(&index, &[10, 11]), [(0, 1)]);
    assert!(index.apply(None, 12, &[stored(101)]).missed);
    assert_eq!(hits(&index, &[10, 11]), [(1, 2)]);
}

#[test]
fn objects_of_another_deployment_or_tenant_are_ignored() {
    let index = learned();
    let mut other_tenant = stored(100);
    other_tenant.tenant_id = "other".into();
    let events = [
        other_tenant,
        event("stored", &key("test@model", 0, 0, 101), "cpu"),
        event("stored", &key("prod@model", 0, 0, 102), "cpu"),
    ];
    index.apply(Some("prod@model"), 1, &events);
    assert_eq!(hits(&index, &[10, 11, 12]), [(2, 3)]);
}

/// The setting takes the connector's `cache_prefix`, with or without the model.
#[test]
fn a_key_prefix_is_a_cache_prefix_or_one_model_of_it() {
    let objects = ["team@model", "team2@model", "model", "team@model-b"];
    let counted = |key_prefix: &str| {
        let index = learned();
        let stored = |(prefix, block)| event("stored", &key(prefix, 0, 0, block), "cpu");
        let events: Vec<_> = objects.into_iter().zip(100..).map(stored).collect();
        index.apply(Some(key_prefix), 1, &events);
        let known = objects.into_iter().zip(100..);
        let counted = known.filter(|&(_, block)| index.in_pool(block));
        counted.map(|(prefix, _)| prefix).collect::<Vec<_>>()
    };
    assert_eq!(counted("team"), ["team@model", "team@model-b"]);
    assert_eq!(counted("team@"), ["team@model", "team@model-b"]);
    assert_eq!(counted("team@model"), ["team@model"]);
    assert_eq!(counted("model"), ["model"]);
    assert!(counted("tea").is_empty());
}

/// A key prefix that most objects do not have is warned of once.
#[test]
fn a_key_prefix_that_most_objects_lack_is_warned_of() {
    let warned = |skipped: u64, counted: u64| {
        let index = PoolIndex::default();
        let object = |prefix, block| event("stored", &key(prefix, 0, 0, block), "cpu");
        let others = (0..skipped).map(|block| object("other@model", block));
        let own = (0..counted).map(|block| object("team@model", block));
        let events: Vec<_> = own.chain(others).collect();
        index.apply(Some("team"), 1, &events);
        index.stream.lock().warned_skipped
    };
    assert!(!warned(PREFIX_SAMPLE - 1, 0), "too few to tell");
    assert!(warned(PREFIX_SAMPLE, 0));
    assert!(warned(600, 500));
    assert!(!warned(500, 600));
}

#[test]
fn an_old_block_is_forgotten_unless_the_pool_holds_it() {
    let index = PoolIndex::default();
    learn(&index, None, &[(1, 100), (2, 200), (3, 300)]);
    index.apply(None, 1, &[stored(100)]);
    let others = |first: u64, count: u64| {
        let blocks: Vec<_> = (first..first + count).map(|n| (n, n)).collect();
        learn(&index, None, &blocks);
    };
    others(10_000, KEEP_LEARNED - 10);
    // Heard of again, so it is not old.
    learn(&index, Some(200), &[(3, 300)]);
    others(20_000, KEEP_LEARNED - 10);

    index.apply(None, 2, &[stored(200), stored(300)]);
    assert_eq!(hits(&index, &[1]), [(0, 1)], "in the pool all along");
    let known = |parent: Option<u64>, tokens: u64| {
        let key = (parent, LocalBlockHash(tokens));
        index.learned_shard(&key).read().blocks.contains_key(&key)
    };
    assert!(!known(Some(100), 2));
    assert!(known(Some(200), 3));
}

/// The object of a block is stored a little after the block is learned.
#[test]
fn a_block_just_learned_is_kept_until_its_object_is_stored() {
    let index = PoolIndex::default();
    let blocks: Vec<_> = (0..10 * KEEP_LEARNED).map(|n| (n, n)).collect();
    let mut stored_until = 0;
    for (sequence, learned) in (1..).zip(blocks.chunks(100)) {
        for &(tokens, block) in learned {
            learn(&index, None, &[(tokens, block)]);
        }
        let late = learned[0].0.saturating_sub(KEEP_LEARNED - 200);
        let objects: Vec<_> = (stored_until..late).map(stored).collect();
        index.apply(None, sequence, &objects);
        stored_until = late;
    }
    assert!(stored_until > 8 * KEEP_LEARNED);
    for block in 0..stored_until {
        assert_eq!(hits(&index, &[block]), [(0, 1)], "{block}");
    }
}

/// Learning a block costs the same however many blocks the pool holds, and blocks that are not
/// in the pool do not pile up beside them.
#[test]
fn learning_a_block_looks_at_few_others_however_many_the_pool_holds() {
    let index = PoolIndex::default();
    let stream = &mut StreamState::default();
    let in_pool = 5 * KEEP_LEARNED;
    for n in 0..in_pool {
        index.store(stream, &key("model", 0, 0, n), n, 1);
        learn(&index, None, &[(n, n)]);
    }
    for n in 0..20 * KEEP_LEARNED {
        learn(&index, None, &[(in_pool + n, in_pool + n)]);
    }
    assert!(index.most_swept.load(Ordering::Relaxed) <= SWEEP_STEPS);
    for block in 0..in_pool {
        assert_eq!(hits(&index, &[block]), [(0, 1)], "{block}");
    }
    let learned = index.learned.0.iter().map(|s| s.read().blocks.len() as u64);
    let learned: u64 = learned.sum();
    assert!(
        learned <= (in_pool + KEEP_LEARNED) * 3 / 2,
        "{learned} blocks known for {in_pool} in the pool"
    );
}

#[test]
fn a_full_index_keeps_what_it_has_and_takes_more_when_objects_go() {
    let index = PoolIndex::default();
    learn(&index, None, &[(1, 1), (2, 2)]);
    learn(&index, None, &[(9, 9_000_000)]);
    let objects: Vec<_> = (1..=MAX_OBJECTS as u64).map(stored).collect();
    assert_eq!(index.apply(None, 1, &objects), Applied::default());

    let extra = [stored(9_000_000), stored(1)];
    let applied = index.apply(None, 2, &extra);
    assert_eq!(
        applied.untracked, 1,
        "an object already tracked is no extra one"
    );
    assert_eq!(hits(&index, &[1, 9]), [(0, 1)]);
    assert_eq!(hits(&index, &[9]), []);

    let removed = event("removed", &key("model", 0, 0, 7), "cpu");
    let applied = index.apply(None, 3, &[removed, stored(9_000_000)]);
    assert_eq!(applied, Applied::default());
    assert_eq!(hits(&index, &[9]), [(0, 1)]);
    assert_eq!(tracked(&index), (MAX_OBJECTS, MAX_OBJECTS));
}

/// In a pool with more blocks than are kept for their age alone, a prompt's blocks count
/// whether their objects are stored a little after the blocks are learned, or before.
#[test]
fn a_prompt_is_found_in_a_large_pool_whichever_event_comes_first() {
    let index = PoolIndex::default();
    let mut sequence = 0;
    let mut store = |index: &PoolIndex, blocks: std::ops::Range<u64>| {
        sequence += 1;
        index.apply(None, sequence, &blocks.map(stored).collect::<Vec<_>>());
    };
    for n in 0..5 * KEEP_LEARNED {
        learn(&index, None, &[(n, n)]);
        store(&index, n..n + 1);
    }

    let prompt = |first: u64| (first..first + 50).map(|n| (n, n)).collect::<Vec<_>>();
    let tokens = |first: u64| (first..first + 50).collect::<Vec<_>>();
    let (late, early) = (100_000, 200_000);
    let mut others = 300_000..;
    let mut learn_prompt = |index: &PoolIndex, first: u64| {
        let mut parent = None;
        for part in prompt(first).chunks(5) {
            learn(index, parent, part);
            parent = Some(part[4].1);
            // Other workers report blocks in between.
            for n in others.by_ref().take(10) {
                learn(index, None, &[(n, n)]);
            }
        }
    };

    learn_prompt(&index, late);
    store(&index, late..late + 50);
    assert_eq!(
        hits(&index, &tokens(late)),
        [(0, 50)],
        "learned, then stored"
    );

    store(&index, early..early + 50);
    learn_prompt(&index, early);
    assert_eq!(
        hits(&index, &tokens(early)),
        [(0, 50)],
        "stored, then learned"
    );
}

/// From the frames of the master's ZMQ stream and the events of the router's KV index to the
/// hits of a request.
#[tokio::test]
async fn a_request_finds_the_pool_blocks_from_event_frames() {
    let cache = VllmMooncakeSharedKvCache::new(&CancellationToken::new());
    let subscriber = Subscriber {
        index: Arc::clone(&cache.index),
        key_prefix: None,
    };
    let blocks = [(10, 100), (11, 101)];
    cache.stored_block_observer().unwrap().stored(
        None,
        &mut blocks
            .iter()
            .map(|&(tokens, block)| (LocalBlockHash(tokens), ExternalSequenceBlockHash(block))),
    );
    let frames = |sequence: u64, events: Vec<MooncakeObjectEvent>| {
        let payload = rmp_serde::to_vec(&(0i64, events, 0u32)).unwrap();
        vec![vec![], sequence.to_be_bytes().to_vec(), payload]
    };
    let hits = async || {
        let request = [LocalBlockHash(10), LocalBlockHash(11)];
        let hits = cache.check_blocks(&[], 16, None, &request).await.unwrap();
        let ranges = hits.ranges().iter();
        ranges.map(|r| (r.start, r.end)).collect::<Vec<_>>()
    };
    subscriber.apply_frames(&frames(1, vec![stored(100), stored(101)]));
    assert_eq!(hits().await, [(0, 2)]);
    // An unreadable batch is lost, which shows at the next one.
    subscriber.apply_frames(&[vec![], 2u64.to_be_bytes().to_vec(), vec![0xc1]]);
    subscriber.apply_frames(&frames(3, vec![stored(101)]));
    assert_eq!(hits().await, [(1, 2)]);
}

fn endpoint(name: &str) -> EndpointId {
    EndpointId {
        namespace: "ns".to_owned(),
        component: "worker".to_owned(),
        name: name.to_owned(),
    }
}

/// The routers of an endpoint go and come back: within the time it is kept they find the index
/// they had, and after it a new one. The old index is freed, with its subscriber.
#[tokio::test(start_paused = true)]
async fn an_index_is_kept_for_workers_that_restart_and_then_dropped() {
    let caches = VllmMooncakeCaches::default();
    let stop = CancellationToken::new();
    let router = |name: &str| {
        let events = "tcp://127.0.0.1:9".to_owned();
        caches.get_or_start(endpoint(name), events, None, &stop)
    };
    let first = router("a");
    let index = Arc::downgrade(&first.index);
    let is_first =
        |cache: &VllmMooncakeSharedKvCache| std::ptr::eq(Arc::as_ptr(&cache.index), index.as_ptr());
    assert!(is_first(&router("a")), "routers of an endpoint share it");
    assert!(!is_first(&router("b")));
    // One router stays: it is in use, however long.
    let second = router("a");
    drop(first);
    tokio::time::sleep(KEEP_UNUSED * 2).await;
    assert!(is_first(&second));
    let observer = second.stored_block_observer().unwrap();
    drop((second, observer));
    tokio::time::sleep(KEEP_UNUSED - CHECK_UNUSED).await;
    let back = router("a");
    assert!(is_first(&back), "the workers came back in time");
    // The time starts anew.
    tokio::time::sleep(CHECK_UNUSED * 2).await;
    drop(back);
    tokio::time::sleep(KEEP_UNUSED - CHECK_UNUSED).await;
    assert!(index.strong_count() > 0);
    tokio::time::sleep(CHECK_UNUSED * 3).await;
    assert_eq!(index.strong_count(), 0, "the index and its subscriber went");
    assert!(caches.0.is_empty(), "and so did the one of endpoint b");
    router("a");
    assert_eq!(caches.0.len(), 1);
}
