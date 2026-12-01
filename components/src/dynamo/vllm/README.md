<!-- # SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 -->

# vLLM

See [docs/backends/vllm/](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/vllm/overview.md) for documentation.

## Recurrent checkpoint events

For hybrid models, `DYN_VLLM_RECURRENT_KV_EVENTS=1` enables recurrent checkpoint
publication through the direct KV event publisher. Enable it only after all
routers, indexers, and event consumers have been upgraded to support
`kv_cache_group` events. The default remains attention-only publication.

vLLM reports each recurrent cache group on its own, at the same block hash. The
worker joins them and publishes one event per checkpoint: a store when the last
group's state arrives in a storage tier, and a removal when the first group's
state leaves it. A router therefore sees only checkpoints the engine can
resume from, and keeps no per-group state. A model with three recurrent groups
publishes one store and one removal per checkpoint instead of three of each.

This mode requires engine cache-group metadata and an enabled local indexer
(`enable_local_indexer=True`, the default for Dynamo vLLM workers).
The supported resume contract is deliberately limited to full-attention and
Mamba groups that all use the same positive block size as the indexer, with
prefix caching in `align` mode, no context parallelism, and no speculative
decoding. `prefix_match_unit` must be unset or equal that common block size.
Sliding-window, chunked-local, mixed-size, and finer-than-indexer layouts fail
at startup when recurrent publication is enabled. So does a hybrid worker that
publishes no KV events (no `--kv-events-config`, or
`enable_kv_cache_events=false`): a router would wait for checkpoints that never
arrive. Dense workers and publication with the option disabled keep the existing
attention-only behavior.

The engine group utility reports physical sizes, not the effective hash or hit
granularity. Dynamo derives equal hash, scheduler, and hit units only after
validating the fixed-common-unit restrictions above; it does not infer general
hybrid resume behavior from a physical block-size LCM. A worker that publishes
checkpoint events advertises its recurrent groups and the block alignment of
its checkpoints in its runtime metadata (`kv_cache_group_layout_v1`). Engine
versions without the required configuration capability fields cannot enable
this mode.

An optional CPU offload connector must be `OffloadingConnector` with
`self_describing_kv_events=true`, explicit `blocks_per_chunk=1`, and the default
CPU offloading spec. Other connectors and chunk geometries require separate
resume support.

The publisher announces itself with one empty checkpoint event before any
attention event, and a recovery dump repeats it for a worker that holds no
checkpoint. If its recovery endpoint cannot start, the source is not advertised.
State-agent publication does not yet negotiate this capability and rejects the
option explicitly.

The upstream vLLM checkpoint payload stays small: one checkpoint hash and no
copied token range. Dynamo adds the block alignment to its internal event tag.
GPU reuse requires GPU checkpoints; offload reuse requires a checkpoint in the
restoring tier, which the worker publishes only once all recurrent groups hold
their state there.
Only published checkpoint events create presence: reaching an attention boundary
does not imply an SSM checkpoint was retained, including during decode under
sparse checkpoint-retention policies.

Predict-on-route is the one place where the router assumes a checkpoint before
its event arrives. With `--router-predicted-ttl-secs` set, a routing decision
predicts that the chosen hybrid worker will keep a checkpoint at the last full
block of the prompt it was routed, for that TTL. A repeat or a continuation of
that prompt is then credited up to that block. A request that shares only a
shorter prefix is not, and neither is a query answered by a remote indexer.

The router records checkpoint membership when events arrive. During an
attention lookup it checks those memberships at each matched logical block; it
does not scan backward through every boundary for each worker. The original
attention matches remain available while a feasible GPU checkpoint seeds the
continuous host, disk, and external-tier walks. After those walks and prediction
merges, one evaluator selects the final resume boundary and splits credit across
the tiers. Transfer hints also require a checkpoint belonging to their exact
source and restoring tier. Remote replies carry device resume caps so a caller's
prediction overlay cannot restore rejected hybrid credit.
