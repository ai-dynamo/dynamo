// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-env-changed=PROTOC");
    tonic_prost_build::configure()
        .bytes(".dynamo.worker.v1.GenerateRequest.payload")
        .bytes(".dynamo.worker.v1.GenerateResponse.payload")
        .btree_map(".dynamo.worker.v1.GenerateRequest.context_metadata")
        .compile_protos(&["proto/worker_grpc.proto"], &["proto"])?;
    Ok(())
}
