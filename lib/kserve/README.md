<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# `dynamo-kserve`

The KServe v2 gRPC inference protocol as generated Rust types: the `inference` package of [`proto/kserve.proto`](proto/kserve.proto) and the Triton [`model_config.proto`](proto/model_config.proto) it imports.

```rust
use dynamo_kserve::inference::ModelInferRequest;
use dynamo_kserve::inference::grpc_inference_service_client::GrpcInferenceServiceClient;
```

Without features the crate is the protocol alone and depends on `prost`, `serde` and `tonic` only. The `convert` feature adds `tensor` and `completions`, the conversions between the KServe messages and Dynamo's tensor and completion messages; it depends on `dynamo-frontend-protocols` and `dynamo-model-card`.

Dynamo's KServe frontend (`dynamo-llm`), its Triton integration (`dynamo-triton`) and the Triton mocker all take the protocol from here.
