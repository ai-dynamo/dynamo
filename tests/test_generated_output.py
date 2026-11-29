# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts/generated_output.py"

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

TEXT = "first: é\nsecond\n"


def load_helper():
    spec = importlib.util.spec_from_file_location("generated_output", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("strict", [True, False])
def test_is_current_compares_utf8_bytes(tmp_path: Path, strict: bool):
    helper = load_helper()
    path = tmp_path / "out.txt"

    path.write_bytes(TEXT.encode("utf-8"))
    assert helper.is_current(path, TEXT, strict=strict) is True

    # read_text() would decode this to TEXT; the byte compare must not.
    path.write_bytes(TEXT.replace("\n", "\r\n").encode("utf-8"))
    assert helper.is_current(path, TEXT, strict=strict) is False

    path.write_bytes(b"other\n")
    assert helper.is_current(path, TEXT, strict=strict) is False


def test_is_current_leaves_missing_and_directory_paths_to_the_caller(
    tmp_path: Path,
):
    helper = load_helper()
    with pytest.raises(FileNotFoundError):
        helper.is_current(tmp_path / "missing.txt", TEXT)
    with pytest.raises(IsADirectoryError):
        helper.is_current(tmp_path, TEXT)


def test_malformed_utf8_raises_when_strict_and_is_stale_otherwise(tmp_path: Path):
    helper = load_helper()
    path = tmp_path / "out.txt"
    path.write_bytes(b"first: \xff\n")

    with pytest.raises(UnicodeDecodeError):
        helper.is_current(path, TEXT)
    assert helper.is_current(path, TEXT, strict=False) is False


def test_write_emits_lf_utf8_bytes_and_returns_the_count(tmp_path: Path):
    helper = load_helper()
    path = tmp_path / "out.txt"
    path.write_bytes(TEXT.replace("\n", "\r\n").encode("utf-8"))

    written = helper.write(path, TEXT)

    assert path.read_bytes() == TEXT.encode("utf-8")
    assert written == len(TEXT.encode("utf-8")) == len(TEXT) + 1


def test_write_creates_parent_directories_only_when_asked(tmp_path: Path):
    helper = load_helper()
    path = tmp_path / "a" / "b" / "out.txt"

    with pytest.raises(FileNotFoundError):
        helper.write(path, TEXT)
    assert not path.parent.exists()

    helper.write(path, TEXT, parents=True)
    assert path.read_bytes() == TEXT.encode("utf-8")
