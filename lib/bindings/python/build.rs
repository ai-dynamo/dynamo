// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Build script for dynamo-py3.
//!
//! On macOS, nixl-sys unconditionally links `-lstdc++` which doesn't exist
//! (macOS uses libc++). We create an empty static archive to satisfy the
//! linker since libc++ is already linked.

fn main() {
    // fang, the Rattle KV indexer (lib/router/rattle), is a shared object: look for it next to
    // the extension, then where it was linked from, unless that is the extension's own folder,
    // as in a wheel build, which must not carry the build machine's path.
    println!("cargo:rerun-if-env-changed=DYNAMO_RATTLE_KV_INDEXER_DIR");
    if std::env::var_os("CARGO_FEATURE_RATTLE").is_some() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        if let Some(dir) = std::env::var_os("DYNAMO_RATTLE_KV_INDEXER_DIR") {
            let dir = std::path::PathBuf::from(dir);
            let dir = dir.canonicalize().unwrap_or(dir);
            let package = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
                .join("src/dynamo");
            if package.canonicalize().ok().as_ref() != Some(&dir) {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let out_dir = std::env::var("OUT_DIR").unwrap();
        let lib_path = format!("{}/libstdc++.a", out_dir);

        // Write a minimal valid static archive (just the magic header).
        // macOS `ar` refuses to create an empty archive, so write it directly.
        std::fs::write(&lib_path, b"!<arch>\n").expect("failed to create empty libstdc++.a");

        println!("cargo:rustc-link-search=native={}", out_dir);
    }
}
