// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduler reads time only through `src/clock.rs`, so offline replay can drive it on a
//! virtual clock and repeat. Fails if any other module reads the system clock outside its tests.

use std::path::{Path, PathBuf};

/// The source files under `dir`, without the test modules' own files.
fn sources(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if path.is_dir() {
            if name != "tests" {
                sources(&path, found);
            }
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") && name != "clock.rs" {
            found.push(path);
        }
    }
}

/// The lines of `text` that read the system clock, numbered from 1. Comments and `#[cfg(test)]`
/// items are left out. Such an item ends with the first line at its own indent that closes it, as
/// `cargo fmt` writes it.
fn clock_reads(text: &str) -> Vec<(usize, &str)> {
    let mut reads = Vec::new();
    let mut test_item = None;
    for (n, line) in text.lines().enumerate() {
        let code = line.trim();
        let indent = line.len() - line.trim_start().len();
        if let Some(at) = test_item {
            if indent == at && code.ends_with([';', '}', ',']) {
                test_item = None;
            }
        } else if code == "#[cfg(test)]" {
            test_item = Some(indent);
        } else if !code.starts_with("//")
            && ["Instant::now", "SystemTime", "time::interval"]
                .iter()
                .any(|read| code.contains(read))
        {
            reads.push((n + 1, code));
        }
    }
    reads
}

#[test]
fn only_the_clock_module_reads_the_system_clock() {
    let mut files = Vec::new();
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    assert!(
        files.iter().any(|f| f.ends_with("scheduler/gate.rs")),
        "subfolders are read"
    );
    let mut offenders = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        for (n, line) in clock_reads(&text) {
            offenders.push(format!("{}:{n}: {line}", path.display()));
        }
    }
    assert!(
        offenders.is_empty(),
        "read time through crate::clock:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn code_after_a_test_item_is_checked() {
    let text = "\
#[cfg(test)]
mod test_access;

impl State {
    #[cfg(test)]
    fn for_test(&self) -> Instant {
        Instant::now()
    }

    fn live(&self) -> Instant {
        Instant::now()
    }
}

#[cfg(test)]
mod tests {
    fn now() -> Instant {
        Instant::now()
    }
}
";
    assert_eq!(clock_reads(text), [(11, "Instant::now()")]);
}
