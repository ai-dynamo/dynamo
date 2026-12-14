<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Inkling 2 Mini SGLang image on public SGLang

Runtime image for the Inkling 2 Mini model (looped checkpoint): the Dynamo SGLang nightly with **public SGLang** ([sgl-project/sglang#51926](https://github.com/sgl-project/sglang/pull/51926), "inkling2: Support Inkling-2-Mini") overlaid as Python. SGLang is pinned to the merge commit `48177212585eeaabca4db7e434c00a9c8a7ae604`, downloaded at build time and hash-checked, never vendored into git. No SGLang release contains the PR yet; drop the overlay once one does.

SGLang implements the model natively and runs the routed NVFP4 experts through DeepGEMM MegaMoE.

## What is in the image

| Piece | Source | Why |
| --- | --- | --- |
| Base | `sglang-runtime-nightly@sha256:73f34a17...` (torch 2.14.1, SGLang 0.5.23 engine, Dynamo 1.8.0.dev20261117) | Dynamo frontend/worker, torch, CUDA 13.0, flashinfer, NIXL and Mooncake |
| SGLang | `sgl-project/sglang` at `48177212` (PR #51926 merge commit), `python/` only, `/opt/inkling-2-mini/sglang/python`, first on `PYTHONPATH` | The model's native implementation |
| `sglang-kernel` 0.4.11, `sgl-deep-gemm` 0.2.9, `tml-renderers` 0.4.2, `blake3` 1.0.12 | `pip`; the first three are the pins in SGLang's `pyproject.toml` | The base ships older versions: DeepGEMM 0.2.3 rejects the model's activation, `tml-renderers` 0.1.0 lacks the Inkling 2 tokenizer. `blake3` is a new SGLang dependency imported by the OpenAI server path |
| Not installed | SGLang's other newer pins at that commit (`flashinfer_python` 0.7.4 against the base's 0.7.2, `humming-kernels`, `sgl-deep-ep`, `sgl-flash-mla`, `grpcio`, ...) | The overlay keeps the nightly's torch/flashinfer stack. If a launch fails on a missing or old package, add the pin here |
| `dynamo-guided-json-skip-special-tokens.diff` | this dir, applied to the image's `dynamo/frontend/sglang_prepost.py` | With a JSON `response_format` the frontend drops the parser but keeps special tokens visible, so `<|content_model_end_sampling|>` leaks into the JSON. Drop this patch once the equivalent fix is in the base |
| `dynamo-inkling-guided-json-reasoning.diff` | this dir | With `response_format` json the Dynamo frontend drops the reasoning parser, but the engine holds the grammar until thinking ends, so the thinking text lands in `content` before the JSON. Keeps the `inkling` reasoning parser: `reasoning_content` = thinking, `content` = the JSON only |
| `sglang-inkling2-image-placeholder.diff` | this dir, applied to the overlaid SGLang | SGLang's processor counts a -101 sentinel as the image placeholder, which cannot cross Dynamo's u32 token transport. The Dynamo frontend renders the checkpoint's chat template, which emits `<|unused_200054|>` for an image part; accept it. Not in upstream SGLang (not on `main` either); drop once it is. Image input works through Dynamo with `--enable-multimodal` |
| `dynamo-sglang-routed-dp-rank.diff` | this dir, applied to the image's Dynamo | The nightly's Dynamo passes `data_parallel_rank=` but the SGLang engine renamed it `routed_dp_rank` (every request 400s). Drop when Dynamo is built from current source |
| CUDA 13.4 toolkit (arm64 only) | `/opt/cuda134-home`, pip wheels | Vera Rubin sm_107a. Runtime env: `CUDA_HOME=/opt/cuda134-home`, `TRITON_PTXAS_BLACKWELL_PATH=/opt/cuda134/nvcc/nvidia/cu13/bin/ptxas` |
| Restricted FFmpeg 9.0.2 | Hash-pinned public source, built on the same nightly base | Replaces FFmpeg 9.0.1 while retaining VP8/VP9 decoding, VP9 encoding, PPM/rawvideo, and the `_dynamo` library names |
| Runtime package pruning | `uv` in `/opt/sglang` | Removes `easydict`, `sglang-router`, and `termplotlib`; retained Python packages and PyNvVideoCodec stay unchanged |
| Final attribution | Regenerated `/legal` after the SGLang and package overlays | Includes the SGLang/TML notices, ARM SDK packages, the architecture-specific clean CUDA baseline, and license/codec gate results |

`Dockerfile.base` is the engine-only variant for the two-stage CI path (the stock `lmsysorg/sglang` image plus the same overlay, no Dynamo, for `container/context.yaml` `sglang.<cuda>.runtime_image`). It is not built or published yet.
## Build and publish

SGLang is downloaded from `https://github.com/sgl-project/sglang/archive/<commit>.tar.gz` during the build and checked against the sha256 in the Dockerfile, so the build needs network access to GitHub and no credentials or build arguments. Run the runtime build from the repository root so the recipe can bind-mount the shared compliance code:

```bash
docker buildx build --file container/inkling-2-mini-rt/Dockerfile \
  --target final --platform linux/amd64,linux/arm64 \
  --output type=image,name=nvcr.io/<org>/<team>/sglang-inkling-2-mini-rt:<tag>,push=true .
```

The standard SGLang pipeline (`container/templates/sglang_runtime.Dockerfile` on the stock `lmsysorg/sglang` image) does not use this recipe. The workflow `.github/workflows/build-inkling-2-mini-rt-image.yml` builds it for both platforms on `copy-pr-bot` pushes (`pull-request/<N>`) that touch `container/inkling-2-mini-rt/**` or `container/compliance/**`, and on manual dispatch. It runs the helper tests, the in-build runtime checks and the license/codec gates, and uploads the per-platform `/legal` trees as an artifact. On `/ok to test` it also publishes the multi-arch image to the CI ACR as `ai-dynamo/dynamo:inkling-2-mini-rt-<sha>`; a manual dispatch with `push=true` publishes to the `image_ref` input instead, and any other run pushes nothing. Outside CI, publish with a manual build as above. The helper tests (`container/compliance/tests/test_inkling_2_mini_finalize.py` and `test_inkling_2_mini_runtime.py`) are `pre_merge` unit tests and run with the normal test jobs. The `compliance_artifact` target exports the regenerated `/legal` tree. To export attribution without publishing an image:

```bash
docker buildx build --file container/inkling-2-mini-rt/Dockerfile \
  --target compliance_artifact --platform linux/amd64 \
  --output type=local,dest=legal-linux-amd64 .
```

Repeat with `linux/arm64` and a separate destination for ARM. For a new SGLang revision, follow the checklist at the top of the Dockerfile (commit, tarball sha256, the two constants in `finalize_compliance.py` and `verify_runtime.py`, the version string), compare SGLang's `pyproject.toml` pins with this image, and use a new image tag.

## Compliance and runtime preservation

General CVE remediation is outside this experimental release. PyNvVideoCodec and retained Python packages stay unchanged; the licensing, attribution, and scoped codec checks remain required.

The FFmpeg builder reuses libvpx 1.14.1 from the pinned nightly with matching hash-pinned public headers. Only the installed FFmpeg prefix, source archive, configuration, and licenses enter the runtime; the old FFmpeg source/build tree is removed. Compiler tools and shared compliance code added for this patch stay in the builder or BuildKit mounts.

The runtime verifier records the Python 3.12 environment and protected native hashes before the targeted package updates, then checks them after the FFmpeg replacement. It checks Dynamo, TML rendering, AISim, image/audio imports and operations, the restricted FFmpeg surface, and ARM cuRAND links. AISim stays in the existing Python 3.12 environment. The container-specific AAC approval covers the retained runtime payloads; software H.264/H.265 codecs and GPL/nonfree FFmpeg remain prohibited.

Final attribution subtracts the clean CUDA `0230b7f2` baseline for the target architecture, includes all three ARM SDK wheel roots, and fails the build on license or codec findings. `/legal/inkling-2-mini-provenance.json` records the SGLang revision and license hash, patch hashes, baseline hash, and coverage limits. Removing `sglang-router` disables standalone upstream router examples; removing `easydict` narrows compatibility with remote models that require it.

## Using it

The routed NVFP4 expert kernel needs **expert parallelism**: run `--tp N --ep-size N` with N >= 2 (`ep_size=1` is rejected at the first forward pass). Example launch arguments:

```bash
--tp 2 --ep-size 2 --dtype bfloat16 --attention-backend fa4 --page-size 128 --grammar-backend xgrammar \
--mem-fraction-static 0.6 --reasoning-parser inkling --tool-call-parser inkling
```

## Provenance and validation status

This recipe has **not been built or validated** on public SGLang yet. It pins:

| Field | Value |
| --- | --- |
| SGLang | `sgl-project/sglang` `48177212585eeaabca4db7e434c00a9c8a7ae604` (merge of PR #51926); source tarball sha256 is checked in the Dockerfile |
| Base image | `nvcr.io/nvidia/ai-dynamo/sglang-runtime-nightly@sha256:73f34a17d6ae7b9fd04d2a372e1e533ee375d5c6c054ada6bd0c34a10bf7bb8c` |
| Stack | torch 2.14.1, sglang-kernel 0.4.11, sgl-deep-gemm 0.2.9, tml-renderers 0.4.2, blake3 1.0.12, flashinfer 0.7.2 (from the base, older than SGLang's pin of 0.7.4) |

Open questions for the first build: whether the overlay runs on the base's flashinfer 0.7.2 and the other older packages (see "Not installed" above), whether `blake3` passes the license and codec gates, and whether the AAC approval recorded in `finalize_compliance.py` applies to this SGLang revision.

The arm64 build needs the cuRAND header fix in the Dockerfile; without it the Vera Rubin worker crashes on `top_p`/`top_k`/`min_p`. A CI build for both architectures and hardware serving validation (functional, QA and perf suites, aggregated and disaggregated, with image input) are still required. GB300/B300 and the standard `sglang_runtime.Dockerfile` build on an engine-only base remain unvalidated.
