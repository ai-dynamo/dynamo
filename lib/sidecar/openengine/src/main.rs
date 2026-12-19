// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use clap::Parser;
use dynamo_openengine::plugin::{Parameters, engine_factory};
use dynamo_sidecar_common::{SidecarArgs, engine_bootstrap, run_engine};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    sidecar: SidecarArgs,

    /// Local Hugging Face model directory or model ID for tokenizer and model card.
    #[arg(long)]
    model_path: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let parameters = Parameters {
        model_path: args.model_path,
        transport: args.sidecar.grpc.config(),
    };
    parameters.validate()?;
    let factory = engine_factory(parameters);
    let structural_tag = args.sidecar.common.structural_tag(false);
    let mut worker = args.sidecar.common.worker_config();
    worker.structural_tag = structural_tag;
    run_engine(engine_bootstrap(
        factory,
        args.sidecar.grpc_endpoint.as_str(),
        worker,
    ))
}
