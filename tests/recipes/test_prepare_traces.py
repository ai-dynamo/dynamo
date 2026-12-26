# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the recipe's cache using tiny, offline archive bytes."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, BinaryIO, Optional

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.parallel,
    pytest.mark.timeout(30),
]

TOOL_PATH = (
    Path(__file__).resolve().parents[2]
    / "recipes/nemotron-3.5-super-vl-120b-a12b/perf/prepare_traces.py"
)


def archive_bytes(members: list[tuple[str, bytes, bytes]]) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as bundle:
        for name, payload, kind in members:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(payload) if kind == tarfile.REGTYPE else 0
            member.linkname = (
                "../../escape" if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE) else ""
            )
            bundle.addfile(member, io.BytesIO(payload))
    return output.getvalue()


@dataclass
class Corpus:
    tool: ModuleType
    archive: bytes
    files: dict[str, bytes]

    def configure(self, archive: bytes) -> None:
        self.archive = archive
        self.tool.ARCHIVE_SHA256 = hashlib.sha256(archive).hexdigest()
        self.tool.ARCHIVE_SIZE = len(archive)

    def seed(self, cache: Path) -> Path:
        entry = cache / self.tool.ARCHIVE_SHA256
        entry.mkdir(parents=True)
        (entry / self.tool.ARCHIVE_NAME).write_bytes(self.archive)
        return entry


@pytest.fixture
def corpus(monkeypatch: pytest.MonkeyPatch) -> Corpus:
    spec = importlib.util.spec_from_file_location("recipe_prepare_traces", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    files = {
        f"{tool.TRACE_DIRNAME}/one.json": b'{"requests": [1]}\n',
        f"{tool.TRACE_DIRNAME}/nested/two.json": b'{"requests": [2]}\n',
    }
    result = Corpus(tool, b"", files)
    result.configure(
        archive_bytes([(name, data, tarfile.REGTYPE) for name, data in files.items()])
    )
    tool.TRACE_COUNT = len(files)
    tool.EXTRACTED_SIZE = sum(len(data) for data in files.values())
    monkeypatch.setattr(
        tool.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(result.archive),
    )
    return result


def no_network(*args: object, **kwargs: object) -> None:
    pytest.fail("A cached archive must not cause network access")


def test_cold_and_warm_cli(
    corpus: Corpus,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = corpus.tool
    cache = tmp_path / "cache"
    assert tool.main(["--cache-dir", str(cache)]) == 0
    captured = capsys.readouterr()
    trajectory = Path(captured.out.strip())
    assert captured.out == f"{trajectory}\n"
    assert trajectory.is_absolute()
    assert "Downloading" in captured.err
    entry = cache / tool.ARCHIVE_SHA256
    assert (entry / tool.ARCHIVE_NAME).read_bytes() == corpus.archive
    manifest = json.loads((entry / "complete/manifest.json").read_text())
    assert manifest["files"] == [
        {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in sorted(corpus.files.items())
    ]
    for name, data in corpus.files.items():
        assert (entry / "complete" / name).read_bytes() == data
    monkeypatch.setattr(tool.urllib.request, "urlopen", no_network)
    assert tool.main(["--cache-dir", str(cache)]) == 0
    assert capsys.readouterr().out == f"{trajectory}\n"


@pytest.mark.parametrize("xdg", [False, True])
def test_default_cache_location(
    corpus: Corpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    xdg: bool,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    base = tmp_path / "home/.cache"
    if xdg:
        base = tmp_path / "xdg"
        monkeypatch.setenv("XDG_CACHE_HOME", str(base))
    assert corpus.tool.main([]) == 0
    assert Path(capsys.readouterr().out.strip()).is_relative_to(
        base / "dynamo/benchmark-data"
    )


def test_archive_only_seed(
    corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = corpus.seed(tmp_path)
    archive = entry / corpus.tool.ARCHIVE_NAME
    inode = archive.stat().st_ino
    monkeypatch.setattr(corpus.tool.urllib.request, "urlopen", no_network)
    trajectory = corpus.tool.prepare_traces(tmp_path)
    assert trajectory.is_dir()
    assert archive.stat().st_ino == inode
    assert set(path.name for path in entry.iterdir()) == {
        corpus.tool.ARCHIVE_NAME,
        "complete",
    }


@pytest.mark.parametrize("damage", ["short_download", "checksum"])
def test_bad_download_is_not_extracted_or_published(
    corpus: Corpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damage: str,
) -> None:
    bad = (
        corpus.archive[:-1] if damage == "short_download" else b"X" + corpus.archive[1:]
    )
    monkeypatch.setattr(
        corpus.tool.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(bad)
    )
    monkeypatch.setattr(
        corpus.tool,
        "_extract",
        lambda *args: pytest.fail("Unverified archive was extracted"),
    )
    assert corpus.tool.main(["--cache-dir", str(tmp_path)]) == 1
    assert capsys.readouterr().out == ""
    assert not (tmp_path / corpus.tool.ARCHIVE_SHA256).exists()
    assert not list(tmp_path.glob(f".{corpus.tool.ARCHIVE_SHA256}-*"))


@pytest.mark.parametrize(
    "damage",
    [
        "archive",
        "content",
        "missing",
        "extra",
        "symlink",
        "manifest",
        "partial",
        "unknown",
    ],
)
def test_corrupt_cache_is_preserved(
    corpus: Corpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damage: str,
) -> None:
    tool = corpus.tool
    trajectory = tool.prepare_traces(tmp_path)
    entry = trajectory.parent.parent
    one = trajectory / "one.json"
    if damage == "archive":
        archive = entry / tool.ARCHIVE_NAME
        archive.write_bytes(b"X" + corpus.archive[1:])
    elif damage == "content":
        one.write_bytes(b"X" + one.read_bytes()[1:])
    elif damage == "missing":
        one.unlink()
    elif damage == "extra":
        (trajectory / "extra.json").write_text("{}")
    elif damage == "symlink":
        one.unlink()
        one.symlink_to(trajectory / "nested/two.json")
    elif damage == "manifest":
        (trajectory.parent / "manifest.json").write_text("{}")
    elif damage == "partial":
        (trajectory.parent / "manifest.json").unlink()
    else:
        (entry / "unknown").write_text("preserve me")
    before = sorted(str(path.relative_to(entry)) for path in entry.rglob("*"))
    monkeypatch.setattr(tool.urllib.request, "urlopen", no_network)
    capsys.readouterr()
    assert tool.main(["--cache-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Existing cache entries were not replaced" in captured.err
    assert sorted(str(path.relative_to(entry)) for path in entry.rglob("*")) == before
    if damage == "content":
        assert one.read_bytes().startswith(b"X")


@pytest.mark.parametrize(
    "name",
    [
        "../escape.json",
        "/escape.json",
        "elsewhere/one.json",
        "{root}/../escape.json",
        "{root}/./one.json",
        "{root}//one.json",
        "{root}/one\\two.json",
        "{root}/one.txt",
    ],
)
def test_unsafe_paths_are_rejected(corpus: Corpus, tmp_path: Path, name: str) -> None:
    name = name.format(root=corpus.tool.TRACE_DIRNAME)
    corpus.configure(archive_bytes([(name, b"{}", tarfile.REGTYPE)]))
    with pytest.raises(corpus.tool.TraceError, match="path"):
        corpus.tool.prepare_traces(tmp_path)
    assert not (tmp_path / corpus.tool.ARCHIVE_SHA256).exists()
    assert not (tmp_path / "escape.json").exists()


@pytest.mark.parametrize(
    "kind",
    [
        tarfile.SYMTYPE,
        tarfile.LNKTYPE,
        tarfile.DIRTYPE,
        tarfile.FIFOTYPE,
        tarfile.CHRTYPE,
        tarfile.BLKTYPE,
        b"Z",
    ],
)
def test_non_regular_members_are_rejected(
    corpus: Corpus, tmp_path: Path, kind: bytes
) -> None:
    corpus.configure(
        archive_bytes([(f"{corpus.tool.TRACE_DIRNAME}/one.json", b"", kind)])
    )
    with pytest.raises(corpus.tool.TraceError, match="regular file"):
        corpus.tool.prepare_traces(tmp_path)
    assert not (tmp_path / corpus.tool.ARCHIVE_SHA256).exists()


def test_duplicate_paths_are_rejected(corpus: Corpus, tmp_path: Path) -> None:
    name = f"{corpus.tool.TRACE_DIRNAME}/one.json"
    corpus.configure(archive_bytes([(name, b"{}", tarfile.REGTYPE)] * 2))
    with pytest.raises(corpus.tool.TraceError, match="Duplicate"):
        corpus.tool.prepare_traces(tmp_path)


@pytest.mark.parametrize("field", ["TRACE_COUNT", "EXTRACTED_SIZE"])
def test_archive_inventory_must_match(
    corpus: Corpus, tmp_path: Path, field: str
) -> None:
    setattr(corpus.tool, field, getattr(corpus.tool, field) + 1)
    with pytest.raises(corpus.tool.TraceError, match="count"):
        corpus.tool.prepare_traces(tmp_path)
    assert not (tmp_path / corpus.tool.ARCHIVE_SHA256).exists()


@pytest.mark.parametrize("phase", ["download", "extract"])
def test_interrupted_preparation_can_retry(
    corpus: Corpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    phase: str,
) -> None:
    tool = corpus.tool
    original = tool._fingerprint

    class InterruptedDownload(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            if self.tell():
                raise KeyboardInterrupt
            return super().read(8)

    def interrupt_extraction(
        source: BinaryIO, output: Optional[BinaryIO] = None
    ) -> dict[str, Any]:
        if output is not None:
            output.write(source.read(1))
            raise KeyboardInterrupt
        return original(source)

    if phase == "download":
        monkeypatch.setattr(
            tool.urllib.request,
            "urlopen",
            lambda *args, **kwargs: InterruptedDownload(corpus.archive),
        )
    else:
        corpus.seed(tmp_path)
        monkeypatch.setattr(tool, "_fingerprint", interrupt_extraction)
    assert tool.main(["--cache-dir", str(tmp_path)]) == 130
    assert capsys.readouterr().out == ""
    entry = tmp_path / tool.ARCHIVE_SHA256
    assert not (entry / "complete").exists()
    assert not list(tmp_path.glob(f".{tool.ARCHIVE_SHA256}-*"))
    monkeypatch.setattr(tool, "_fingerprint", original)
    monkeypatch.setattr(
        tool.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(corpus.archive),
    )
    assert tool.prepare_traces(tmp_path).is_dir()


@pytest.mark.parametrize("kill_writer", [False, True])
def test_process_locking_and_publication(
    corpus: Corpus, tmp_path: Path, kill_writer: bool
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    archive.write_bytes(corpus.archive)
    downloads = tmp_path / "downloads"
    cache = tmp_path / "cache"
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import importlib.util, io, pathlib, sys\n"
        f"spec = importlib.util.spec_from_file_location('prepare', {str(TOOL_PATH)!r})\n"
        "tool = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(tool)\n"
        f"tool.ARCHIVE_SHA256 = {corpus.tool.ARCHIVE_SHA256!r}\n"
        f"tool.ARCHIVE_SIZE = {corpus.tool.ARCHIVE_SIZE}\n"
        f"tool.TRACE_COUNT = {corpus.tool.TRACE_COUNT}\n"
        f"tool.EXTRACTED_SIZE = {corpus.tool.EXTRACTED_SIZE}\n"
        "class Response(io.BytesIO):\n"
        "    def read(self, size=-1):\n"
        "        if sys.argv[1] == 'hold' and self.tell() > 0:\n"
        "            print('TRANSPORT', file=sys.stderr, flush=True)\n"
        "            sys.stdin.read(1)\n"
        "        return super().read(8)\n"
        "def transport(*args, **kwargs):\n"
        f"    with pathlib.Path({str(downloads)!r}).open('a') as log:\n"
        "        log.write('download\\n')\n"
        f"    return Response(pathlib.Path({str(archive)!r}).read_bytes())\n"
        "tool.urllib.request.urlopen = transport\n"
        "flock = tool.fcntl.flock\n"
        "def check_contention(lock, operation):\n"
        "    assert operation == tool.fcntl.LOCK_EX\n"
        "    try:\n"
        "        flock(lock, operation | tool.fcntl.LOCK_NB)\n"
        "    except BlockingIOError:\n"
        "        print('CONTENDED', file=sys.stderr, flush=True)\n"
        "        flock(lock, operation)\n"
        "    else:\n"
        "        raise AssertionError('The writer did not hold the lock')\n"
        "if sys.argv[1] == 'run':\n"
        "    tool.fcntl.flock = check_contention\n"
        f"sys.exit(tool.main(['--cache-dir', {str(cache)!r}]))\n"
    )
    first: Optional[subprocess.Popen[str]] = None
    second: Optional[subprocess.Popen[str]] = None
    try:
        first = subprocess.Popen(
            [sys.executable, str(runner), "hold"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert first.stderr is not None
        assert first.stderr.readline().startswith("Downloading")
        assert first.stderr.readline().strip() == "TRANSPORT"
        staging_pattern = f".{corpus.tool.ARCHIVE_SHA256}-*"
        assert list(cache.glob(staging_pattern))
        second = subprocess.Popen(
            [sys.executable, str(runner), "run"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert second.stderr is not None
        assert second.stderr.readline().strip() == "CONTENDED"
        if kill_writer:
            first.kill()
            first_out, first_err = first.communicate(timeout=10)
            assert first.returncode != 0
            assert first_out == ""
        else:
            # Close stdin after the first byte so later reads do not block.
            first_out, first_err = first.communicate(input="go", timeout=10)
            assert first.returncode == 0, first_err
        second_out, second_err = second.communicate(timeout=10)
        assert second.returncode == 0, second_err
        if not kill_writer:
            assert first_out == second_out
        assert Path(second_out.strip()).is_dir()
        assert downloads.read_text().splitlines() == ["download"] * (
            2 if kill_writer else 1
        )
        assert not list(cache.glob(staging_pattern))
    finally:
        for process in (first, second):
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=10)
