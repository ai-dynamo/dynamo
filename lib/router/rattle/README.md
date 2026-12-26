<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# fang: the KV indexer in Rattle

fang is Dynamo's KV indexer written in [Rattle](https://github.com/anthropics/rattle), a Rust-like
language whose contracts are proved in AnTT. It replaces the primary radix tree: stores, removes,
clears, matches and dumps per worker rank. `kv_indexer_ffi` exports it as one shared object,
`librattle_kv_indexer.so`, with a C ABI.

| Crate | What it is |
|---|---|
| `kv_indexer` | the indexer's tree, one per event lane, with a lookup-free mirror for reads |
| `kv_indexer_ffi` | the exported C functions; foreign code calls it, so its own body is not proved |
| `sys` | `dynamo-rattle-sys`, the Cargo crate that links the shared object |

## Build

Build the Rattle compiler first, at the commit in `RATTLE_COMMIT`, as its README says; it has
`rattle/build/rattle` once done. CI's `rust-rattle` job caches it under that commit. Then:

```bash
RATTLE_DIR=/path/to/rattle/rattle lib/router/rattle/build.sh
```

This proves `kv_indexer`, runs `//kv_indexer:tests`, and copies the shared object to
`lib/router/rattle/out/` (set `OUT_DIR` to change it).

## Use from Dynamo

The `rattle` Cargo feature of `dynamo-kv-indexer`, `dynamo-kv-router` and the Python bindings
links the shared object and makes fang the primary KV indexer, and the approximate
(predict-on-route) indexer too. That covers the frontend's router and the standalone indexer
(`python3 -m dynamo.indexer`), which keeps its CLI and its HTTP and ZMQ API.
`DYNAMO_RATTLE_KV_INDEXER_DIR` names the shared object's folder if it isn't `out/`, and tests in
dependent crates need it on `LD_LIBRARY_PATH`.

`DYN_ROUTER_KV_INDEXER_BACKEND=default` switches back to the Rust indexer. Without the feature,
`rattle` there logs a warning and keeps the Rust indexer. The lower tier stays in Rust.

Build the Python extension in release for end-to-end tests. A debug build overflows a tokio
worker's 2 MiB stack on the frontend's disaggregated prefill path, so the frontend crashes and
the disaggregated tests time out, with either indexer.

```bash
(cd lib/bindings/python && maturin develop --release --uv --features kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,rattle)
ldd lib/bindings/python/src/dynamo/_core.abi3.so | grep rattle   # the RPATH wins over LD_LIBRARY_PATH
python3 -m pytest tests/router/test_router_e2e_with_mockers.py -q   # includes test_indexers_sync, two standalone indexers
```

The extension's RPATH lists `$ORIGIN` first, so a wheel carries the shared object next to
`dynamo/_core.abi3.so`. `tests/wheels` rejects libraries that `auditwheel` grafts into
`ai_dynamo_runtime.libs/`, so exclude it from the repair:

```bash
cp lib/router/rattle/out/librattle_kv_indexer.so lib/bindings/python/src/dynamo/
export DYNAMO_RATTLE_KV_INDEXER_DIR=$PWD/lib/bindings/python/src/dynamo   # RPATH is then $ORIGIN only
(cd lib/bindings/python && maturin build --release --features kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,rattle --auditwheel skip --out target/wheels)
auditwheel repair --exclude librattle_kv_indexer.so --plat "$MANYLINUX_POLICY" lib/bindings/python/target/wheels/ai_dynamo_runtime-*.whl
```

The shared object must be linked in the wheel builder's image: one linked on glibc 2.35 needs
`pthread_*@GLIBC_2.34`, above the CUDA wheels' `manylinux_2_28` floor. `container/render.py
--enable-rattle` (linux/amd64 only) does all of this in the wheel builder, given a built
anthropics/rattle checkout as the `rattle` build context:

```bash
container/render.py --framework vllm --target runtime --enable-rattle --output-short-filename
docker build --build-context rattle=/path/to/anthropics/rattle -f container/rendered.Dockerfile .
```

The Rust indexers stay in place. With the feature on, `dynamo-kv-indexer`'s tests check fang
against them.
