// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
fn documented_compatibility_excludes_removed_paths() {
    let readme = include_str!("../README.md");
    let releases =
        include_str!("../../../../docs/fern/pages/reference/general/releases/deprecations.mdx");
    let rustdoc = include_str!("../src/lib.rs");

    for (name, text) in [
        ("router README", readme),
        ("deprecations page", releases),
        ("router rustdoc", rustdoc),
    ] {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            text.contains("supported public 1.7 Rust API"),
            "{name} must limit the compatibility promise to the supported API"
        );
        for removed in [
            "RouterRequest",
            "RouterResponse",
            "indexer::KvIndexerBuilder",
        ] {
            assert!(
                text.contains(removed),
                "{name} must name {removed} as removed"
            );
        }
        assert!(
            text.contains("**Removed**"),
            "{name} must point readers to the removed paths"
        );
    }

    let indexer_readme = include_str!("../../kv-indexer/README.md");
    assert!(indexer_readme.contains("`dynamo_kv_indexer::HashInput` is its only import path"));
    assert!(indexer_readme.contains("whether it stays after v1.10.0 is undecided"));

    let indexer_rustdoc = include_str!("../../kv-indexer/src/lib.rs");
    assert!(indexer_rustdoc.contains("supported public 1.7 Rust API"));
    assert!(indexer_rustdoc.contains("**Removed**"));
}

#[test]
#[allow(deprecated)]
fn retained_imports_and_indexer_replacements_compile() {
    let indexer: Option<dynamo_kv_router::indexer::KvIndexer> = None;
    let _: Option<dynamo_kv_indexer::KvIndexer> = indexer;
    let worker: Option<dynamo_kv_router::protocols::WorkerId> = None;
    let _: Option<dynamo_router_protocol::worker::WorkerId> = worker;
    let event: Option<dynamo_kv_router::protocols::RouterEvent> = None;
    let _: Option<dynamo_kv_events::event::RouterEvent> = event;

    let _: Option<dynamo_kv_indexer::HashInput<'_>> = None;
    let _: Option<dynamo_kv_indexer::host::ApproximateRequestLease> = None;
    let _: Option<dynamo_kv_indexer::host::SessionUpdateSender> = None;
}
