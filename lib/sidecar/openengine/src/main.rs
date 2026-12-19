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

    /// Advertised OpenEngine model name to select when the server serves multiple models.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    served_model_name: Option<String>,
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
    worker.served_model_name = args.served_model_name;
    run_engine(engine_bootstrap(
        factory,
        args.sidecar.grpc_endpoint.as_str(),
        worker,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_served_model_name_separately_from_local_model_path() {
        let args = Args::try_parse_from([
            "dynamo-openengine-sidecar",
            "--grpc-endpoint",
            "127.0.0.1:50051",
            "--model-path",
            "/models/local",
            "--served-model-name",
            "org/model",
        ])
        .unwrap();
        assert_eq!(args.model_path, "/models/local");
        assert_eq!(args.served_model_name.as_deref(), Some("org/model"));
    }
}
