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
Chunked-local, mixed-size, and finer-than-indexer layouts fail at startup when
recurrent publication is enabled, and so do sliding-window layouts unless
`DYN_VLLM_SWA_KV_EVENTS=1` is also set (see below). So does a hybrid worker whose
role publishes KV events but has them off (no `--kv-events-config`, or
`enable_kv_cache_events=false`): a router would wait for checkpoints that never
arrive. Roles that publish no KV events at all (realtime, embedding,
transcription, classification) ignore the option and advertise nothing. Dense
workers and publication with the option disabled keep the existing
attention-only behavior.

The engine group utility reports physical sizes, not the effective hash or hit
granularity. Dynamo derives equal hash, scheduler, and hit units only after
validating the fixed-common-unit restrictions above; it does not infer general
hybrid resume behavior from a physical block-size LCM. A worker that publishes
checkpoint events advertises its recurrent groups in its runtime metadata
(`kv_cache_group_layout_v1`). Engine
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
copied token range.
GPU reuse requires GPU checkpoints; offload reuse requires a checkpoint in the
restoring tier, which the worker publishes only once all recurrent groups hold
their state there.
Only published checkpoint events create presence: reaching an attention boundary
does not imply an SSM checkpoint was retained, including during decode under
sparse checkpoint-retention policies.

Predict-on-route is the one place where the router assumes a checkpoint before
its event arrives. With `--router-predicted-ttl-secs` set, a routing decision
predicts that the chosen hybrid worker will keep a checkpoint at the last full
block of the prompt it was routed, for that TTL. A continuation of that prompt
is then credited up to that block. So is a repeat of it, unless the prompt ends
exactly at a block boundary: vLLM's prefix lookup leaves out the final prompt
token, so that repeat can reuse one block less, and it gets no predicted
credit. A request that shares only a shorter prefix gets none either, and
neither does a query answered by a remote indexer.

The router cuts a hybrid worker's attention match at its deepest checkpoint on
the matched path, in the tier that restores it. Transfer hints also require a
checkpoint belonging to their exact source and restoring tier. The lookup is
described in the indexer's
[README](../../../../lib/router/kv-indexer/src/README.md#hybrid-workers-recurrent-checkpoints).

## Sliding-window checkpoint events

A model with sliding-window attention groups, such as gpt-oss, can resume a
cached prefix only at a block where each window group still holds the window
ending there: vLLM needs the last `ceil((window - 1) / block_size)` blocks of
the group cached. Its other cached attention blocks are not resume points.
`DYN_VLLM_SWA_KV_EVENTS=1` publishes these points as checkpoints, with the same
upgrade requirement as recurrent checkpoints. It also requires
`--prefix-cache-retention-interval None`: under sparse retention, vLLM's
default, a window group's store can leave out blocks in the middle of its
range, and the event does not say which.

vLLM already reports each window group's blocks on its own, with the window
size. The worker's publisher keeps each block's parent and publishes a block as
a checkpoint once the group holds the `ceil(window / block_size)` blocks ending
there, or every block back to the start of the sequence; it withdraws the
checkpoint when one of those blocks leaves. It uses one block more than vLLM
when the window minus one is a multiple of the block size, so it never credits
a block vLLM cannot resume from. The router is unchanged: it sees one
checkpoint per hash and advertises the window groups in
`kv_cache_group_layout_v1` as checkpoint groups.

The same restrictions as recurrent checkpoints apply, except that a model
without recurrent groups does not need `mamba_cache_mode='align'`. Speculative
decoding is rejected: with EAGLE vLLM needs one more window block, which the
events do not say. A model with both recurrent and sliding-window groups needs
both options, since its checkpoints need both. Window checkpoints are published
in the GPU tier only; the cache group events of such a worker's CPU offload
tier are dropped, so offloaded prefixes are not credited. Sliding-window MLA and
chunked-local groups fail at startup.
