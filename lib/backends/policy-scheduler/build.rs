// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tonic_build::configure()
        .server_mod_attribute(".", "#[cfg(test)]")
        .bytes(["."])
        .compile_protos(&["proto/policy.proto"], &["proto"])?;
    Ok(())
}
