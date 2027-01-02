# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the environment variable reference generator."""

from __future__ import annotations

import gen_env_reference
import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]

REGISTRY = """
/// Logging variables
pub mod logging {
    /// Log level | verbosity
    pub const DYN_LOG: &str = "DYN_LOG";

    /// OTLP variables
    pub mod otlp {
        /// Endpoint URL.
        /// See [`DYN_LOG`].
        pub const OTEL_ENDPOINT: &str =
            "OTEL_ENDPOINT";

        /// Alias kept for compatibility.
        pub const OLD_ENDPOINT: &str = OTEL_ENDPOINT;
    }
}

/// Testing variables
pub mod testing {
    /// Soak duration
    pub const DYN_SOAK: &str = "DYN_SOAK";
}

#[cfg(test)]
mod tests {
    /// Not a variable
    pub const DYN_TEST_ONLY: &str = "DYN_TEST_ONLY";
}
"""


def test_parse_groups_nested_modules_and_excludes_internal() -> None:
    modules = gen_env_reference.parse_registry(REGISTRY)
    assert [m.path for m in modules] == [("logging",), ("logging", "otlp")]
    assert [v.name for m in modules for v in m.variables] == [
        "DYN_LOG",
        "OTEL_ENDPOINT",
    ]


def test_render_escapes_table_pipes_and_doc_links() -> None:
    page = gen_env_reference.render(gen_env_reference.parse_registry(REGISTRY))
    assert "| `DYN_LOG` | Log level \\| verbosity |" in page
    assert "See `DYN_LOG`." in page
    assert "DYN_SOAK" not in page


def test_autolink_becomes_markdown_link_outside_code_spans() -> None:
    source = """
/// M
pub mod m {
    /// Spec: <https://example.com/x> and `<https://keep.me>`.
    pub const DYN_X: &str = "DYN_X";
}
"""
    page = gen_env_reference.render(gen_env_reference.parse_registry(source))
    assert "[https://example.com/x](https://example.com/x)" in page
    assert "`<https://keep.me>`" in page


def test_unsupported_initializer_fails_instead_of_silent_skip() -> None:
    source = """
/// M
pub mod m {
    /// Doc.
    pub const DYN_X: &str = concat!("DYN_", "X");
}
"""
    with pytest.raises(ValueError, match="unsupported registry constant"):
        gen_env_reference.parse_registry(source)


def test_undocumented_variable_fails() -> None:
    source = 'pub mod x {\n    pub const DYN_X: &str = "DYN_X";\n}\n'
    with pytest.raises(ValueError, match="DYN_X has no doc comment"):
        gen_env_reference.parse_registry(source)


def test_check_mode_fails_on_stale_page(tmp_path) -> None:
    source = tmp_path / "lib.rs"
    output = tmp_path / "environment-variables.mdx"
    source.write_text(REGISTRY, encoding="utf-8")
    args = ["--source", str(source), "--output", str(output)]
    assert gen_env_reference.main([*args, "--check"]) == 1
    assert gen_env_reference.main(args) == 0
    assert gen_env_reference.main([*args, "--check"]) == 0
    source.write_text(REGISTRY.replace("Log level", "Log verbosity"), encoding="utf-8")
    assert gen_env_reference.main([*args, "--check"]) == 1


def test_committed_page_is_current() -> None:
    assert gen_env_reference.main(["--check"]) == 0
