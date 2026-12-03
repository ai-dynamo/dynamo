<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Vendored OpenEngine protocol

This is an exact snapshot of [OpenEngine v0.2.0](https://github.com/ai-dynamo/openengine/tree/v0.2.0/proto/openengine/v1).
`REVISION` pins source commit `475dcf2e332c4f9975dcdf7f65838cbabd5acc31`.
`SCHEMA_RELEASE` pins the published BSR release `b7001e32713d4b8abc70d49dd1be6113` reported by
`GetServerInfo.schema_release`; EPD startup checks that runtime identity.
Matching TRT-LLM bindings are required.

The optional Encoder service provides unary Encode and idempotent output release,
separately from streaming Inference.Generate and Control. Framework-native
references stay opaque to the sidecar. It adds no encoder-specific capability
discovery. Tensor transfer remains engine-owned.

SHA-256:

| File | SHA-256 |
| --- | --- |
| `openengine/v1/encoded_media.proto` | `60e887d3e0afed080e36a4be113daa7346907485953f05d8065ea9b4fc07f3bb` |
| `openengine/v1/encoding.proto` | `77f31b967560b70ad1f7e1e0c70c43b61a41ee6b401a09ad6627ceb154aa3a96` |
| `openengine/v1/error.proto` | `b1c559a3b7847c55a247145f1493805b56b58491a320fb26e6ebcd7072b62fb3` |
| `openengine/v1/generation.proto` | `9808bad8bb20839a1efa18402f5694f89be7c05220e0028aba39875b9950ad21` |
| `openengine/v1/kv.proto` | `4f5c46a65a7998ecf34ea37117b325b0f0a5a70149702d6bca919726b40526cd` |
| `openengine/v1/lifecycle.proto` | `a0ce097480a929c6acf5e0e145bfdb1bb8998e4c7ee95ec316ce481e2558a379` |
| `openengine/v1/lora.proto` | `c1aa58fca3ab1b40f7c75dbbd17280b2b52ee295256479b6b0fc74f924047ef9` |
| `openengine/v1/model.proto` | `5166cdcdaa260b1f5de2fa8d170dacbab1595af9413e73f09c6902b25f553284` |
| `openengine/v1/openengine.proto` | `6a9fe99dfde89ccc1d3dbf5558ca1c067e2805c3f230b1d034c8ef8fe636f659` |
| `openengine/v1/server.proto` | `a6ce9934a3f4ff508ec7c9b8fefdb69bd8025a63812c42b2e1ac0d8765ce0db8` |

Update REVISION, SCHEMA_RELEASE, schema files and checksums together. Update build.rs's PROTOS
list when the file set changes.
