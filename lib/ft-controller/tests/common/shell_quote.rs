// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One shell-quoting helper for every test that puts a temp path into an
//! escalation command. The unit tests in `src/escalate.rs` include this file
//! by path, so there is one implementation.

use std::path::Path;

/// `path` as one POSIX shell word, whatever characters it holds.
pub fn shell_quote(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', r"'\''"))
}
