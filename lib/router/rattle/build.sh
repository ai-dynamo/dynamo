#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Proves and builds Dynamo's Rattle router stages, runs their tests, and copies the shared object to
# $OUT_DIR (default: ./out). RATTLE_DIR is the `rattle/` folder of an anthropics/rattle
# checkout whose compiler is built (it has build/rattle).
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_DIR:?set RATTLE_DIR to the rattle/ folder of a built anthropics/rattle checkout}"
OUT_DIR="${OUT_DIR:-$PWD/out}"
flags=(--override_module=rattle="$RATTLE_DIR")
bazel build "${flags[@]}" //block_hash //cache_hits //conditional_disagg //kv_indexer //lower_tier //queue_admission //router_modes //session_binding //slot_limits //worker_cost //worker_pick \
    //kv_indexer_ffi:librattle_kv_indexer.so
bazel test "${flags[@]}" //kv_indexer:tests
mkdir -p "$OUT_DIR"
install -m 0755 bazel-bin/kv_indexer_ffi/librattle_kv_indexer.so "$OUT_DIR/"
echo "Built $OUT_DIR/librattle_kv_indexer.so"
