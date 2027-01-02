<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-router-policies

`dynamo-router-policies` holds the router plugins Dynamo ships. Each one is written against the same public plugin API a custom policy uses (`dynamo_kv_router::plugins::worker_selection` and `dynamo_kv_router::plugins::request_classifier`), so the crate also serves as a set of worked examples.

| Kind | Type name | Source |
|---|---|---|
| Worker selection | `default`, `dynamo-two-tier-cost-fn` | `src/two_tier_cost_fn.rs` |
| Worker selection | `dynamo-linear-cost-fn`, `dynamo-default-cost-fn` (deprecated), `kvcr` | `src/linear/` |
| Worker selection | `dynamo-sita` | `src/sita.rs` |
| Worker selection | `dynamo-sticky-min-load` | `src/sticky_min_load.rs` |
| Worker selection | `random`, `round-robin`, `least-loaded`, `device-aware-weighted` | `src/router_modes/` |
| Worker selection and request classifier | `thunderagent` | `src/thunderagent/` |
| Worker selection and request classifier | `duru` | `src/duru/` |
| Request classifier | `output_length_prediction` | `src/output_length/` |

The factory exports in `src/lib.rs` choose the default for live selection and seeded replay, and `startup_policy_parameters` reports the parameters that default starts with without going through the factory. Keep `default_factory`, `default_factory_with_rng` and `startup_policy_parameters` on the same implementation when changing the default. The host registry adds the routing modes and the linear policy, so every host can select `dynamo-linear-cost-fn`; `register` adds the other named policies. A seeded replay resolves a role that names the two-tier policy, the linear policy or `kvcr` from `seeded_registry`, so that role breaks ties on the replay's random stream as the default does.

To write your own policy, see [Custom worker selection](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx). The router's design is in [`lib/router/README.md`](../../README.md).
