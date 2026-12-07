// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reads a `FleetSimConfig` as JSON on stdin and writes the
//! `FleetSimOutput` as JSON on stdout.

use std::io::{self, Read};

use anyhow::{Context, Result};
use dynamo_global_fleet_sim::{FleetSimConfig, run_simulation};

fn main() -> Result<()> {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .context("read config from stdin")?;
    let config: FleetSimConfig = serde_json::from_str(&input).context("parse config")?;
    let output = run_simulation(config)?;
    serde_json::to_writer(io::stdout().lock(), &output).context("write output")?;
    Ok(())
}
