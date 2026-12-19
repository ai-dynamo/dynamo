// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Links `librattle_kv_indexer.so`, which `lib/router/rattle/build.sh`
//! builds. `DYNAMO_RATTLE_KV_INDEXER_DIR` names its folder, by default that script's `out/`.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=DYNAMO_RATTLE_KV_INDEXER_DIR");
    let dir = std::env::var_os("DYNAMO_RATTLE_KV_INDEXER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../out")
        });
    let dir = dir.canonicalize().unwrap_or(dir);
    let library = dir.join("librattle_kv_indexer.so");
    println!("cargo:rerun-if-changed={}", library.display());
    // Workspace-wide builds (`cargo test --workspace`) build this crate without any `rattle`
    // feature, so without the library there is nothing to link. A dependent that calls into
    // it then fails to link, naming the missing symbols.
    if !library.exists() {
        println!(
            "cargo:warning=no {}; run lib/router/rattle/build.sh or set DYNAMO_RATTLE_KV_INDEXER_DIR",
            library.display()
        );
        return;
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=rattle_kv_indexer");
    // Dependents' tests need LD_LIBRARY_PATH: a link argument applies only to this crate.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
}
