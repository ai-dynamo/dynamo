#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download and verify the opt-in SWE-bench Pro traces using Python 3.9+."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Optional, Sequence

ARCHIVE_NAME = "swe-bench-pro-trace.tar.gz"
ARCHIVE_URL = (
    "https://media.githubusercontent.com/media/ai-dynamo/dynamo/"
    "1dbec828989cae88db84717096c428de2e41e0c1/"
    "recipes/nemotron-3.5-super-vl-120b-a12b/perf/traces/"
    "swe-bench-pro-trace.tar.gz"
)
ARCHIVE_SHA256 = "7be7eb6716d743601a8a308948730c1e07409be2e799c5e0b1fffbe388e2e1a4"
ARCHIVE_SIZE = 341523707
TRACE_DIRNAME = "swe-bench-pro__super-3dot5__stacked"
TRACE_COUNT = 400
EXTRACTED_SIZE = 1940285327
CHUNK_SIZE = 1024 * 1024


class TraceError(RuntimeError):
    """The download or cache failed validation and was not published."""


def default_cache_dir() -> Path:
    """Return the user cache without writing into the repository."""
    return (
        Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
        / "dynamo"
        / "benchmark-data"
    )


def _regular_file(path: Path) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise TraceError(f"Expected a regular file: {path}")


def _fingerprint(stream: BinaryIO, output: Optional[BinaryIO] = None) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    while chunk := stream.read(CHUNK_SIZE):
        size += len(chunk)
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    return {"size": size, "sha256": digest.hexdigest()}


def _verify_file(path: Path, size: int, sha256: str) -> None:
    _regular_file(path)
    if path.stat().st_size != size:
        raise TraceError(f"Size mismatch for {path}; expected {size} bytes")
    with path.open("rb") as stream:
        actual = _fingerprint(stream)
    if actual != {"size": size, "sha256": sha256}:
        raise TraceError(f"Checksum mismatch for {path}")


def _download(archive: Path) -> None:
    print(f"Downloading {ARCHIVE_URL}", file=sys.stderr)
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
        with archive.open("xb") as output:
            while chunk := response.read(CHUNK_SIZE):
                size += len(chunk)
                if size > ARCHIVE_SIZE:
                    raise TraceError("Download exceeds the expected archive size")
                digest.update(chunk)
                output.write(chunk)
    if size != ARCHIVE_SIZE or digest.hexdigest() != ARCHIVE_SHA256:
        raise TraceError("Downloaded archive size or SHA-256 checksum mismatch")


def _trace_path(name: str) -> PurePosixPath:
    parts = name.split("/")
    if (
        len(parts) < 2
        or parts[0] != TRACE_DIRNAME
        or any(part in ("", ".", "..") for part in parts)
        or "\\" in name
        or not name.endswith(".json")
    ):
        raise TraceError(f"Unsafe or unexpected trajectory path: {name!r}")
    return PurePosixPath(name)


def _check_totals(files: list[dict[str, Any]]) -> None:
    if (
        len(files) != TRACE_COUNT
        or sum(item["size"] for item in files) != EXTRACTED_SIZE
    ):
        raise TraceError("Trajectory count or extracted byte count mismatch")


def _extract(archive: Path, complete: Path) -> None:
    print(f"Extracting verified archive {archive}", file=sys.stderr)
    complete.mkdir()
    files = []
    seen = set()
    total_size = 0
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            relative = _trace_path(member.name)
            if not member.isreg() or member.issparse():
                raise TraceError(
                    f"Archive member is not a regular file: {member.name!r}"
                )
            if member.name in seen:
                raise TraceError(f"Duplicate archive path: {member.name!r}")
            seen.add(member.name)
            total_size += member.size
            if len(seen) > TRACE_COUNT or total_size > EXTRACTED_SIZE:
                raise TraceError("Archive exceeds expected trajectory count or size")
            destination = complete / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise TraceError(f"Cannot read archive member: {member.name!r}")
            # Never use tarfile.extract: only validated regular-file bytes are copied.
            with source, destination.open("xb") as output:
                record = _fingerprint(source, output)
            if record["size"] != member.size:
                raise TraceError(f"Truncated trajectory: {member.name!r}")
            files.append({"path": member.name, **record})
    _check_totals(files)
    manifest = {
        "version": 1,
        "archive_sha256": ARCHIVE_SHA256,
        "archive_size": ARCHIVE_SIZE,
        "files": sorted(files, key=lambda item: item["path"]),
    }
    (complete / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _verify_complete(complete: Path) -> None:
    if not stat.S_ISDIR(complete.lstat().st_mode):
        raise TraceError(f"Expected a directory: {complete}")
    manifest_path = complete / "manifest.json"
    _regular_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"version", "archive_sha256", "archive_size", "files"}
        or manifest["version"] != 1
        or manifest["archive_sha256"] != ARCHIVE_SHA256
        or manifest["archive_size"] != ARCHIVE_SIZE
        or not isinstance(manifest["files"], list)
    ):
        raise TraceError(f"Invalid cache manifest: {manifest_path}")
    files = manifest["files"]
    expected = {"manifest.json"}
    seen = set()
    for record in files:
        if (
            not isinstance(record, dict)
            or set(record) != {"path", "size", "sha256"}
            or not isinstance(record["path"], str)
            or type(record["size"]) is not int
            or record["size"] < 0
            or not isinstance(record["sha256"], str)
            or re.fullmatch("[0-9a-f]{64}", record["sha256"]) is None
        ):
            raise TraceError(f"Invalid trajectory record in {manifest_path}")
        relative = _trace_path(record["path"])
        if record["path"] in seen:
            raise TraceError(f"Duplicate trajectory record in {manifest_path}")
        seen.add(record["path"])
        expected.add(relative.as_posix())
        expected.update(
            parent.as_posix() for parent in relative.parents if parent.parts
        )
    _check_totals(files)
    actual = set()
    for path in complete.rglob("*"):
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise TraceError(f"Unexpected cache file type: {path}")
        actual.add(path.relative_to(complete).as_posix())
    if actual != expected:
        raise TraceError(f"Missing or unexpected files in completed cache: {complete}")
    for record in files:
        _verify_file(complete / record["path"], record["size"], record["sha256"])


def prepare_traces(cache_dir: Path) -> Path:
    """Return a verified trajectory directory, preserving any invalid cache entry."""
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    entry = cache_dir / ARCHIVE_SHA256
    staging_prefix = f".{ARCHIVE_SHA256}-"
    # Keep the lock outside the atomically published directory; never unlink it.
    with (cache_dir / f".{ARCHIVE_SHA256}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # With the lock held, any staging directories for this archive are abandoned.
        for stale in cache_dir.glob(f"{staging_prefix}*"):
            if stat.S_ISDIR(stale.lstat().st_mode):
                shutil.rmtree(stale)
        seeded = entry.exists() or entry.is_symlink()
        if seeded:
            if not stat.S_ISDIR(entry.lstat().st_mode):
                raise TraceError(f"Cache entry is not a directory: {entry}")
            names = {path.name for path in entry.iterdir()}
            if names not in ({ARCHIVE_NAME}, {ARCHIVE_NAME, "complete"}):
                raise TraceError(f"Unknown or incomplete cache entry: {entry}")
            print(f"Verifying cached archive {entry / ARCHIVE_NAME}", file=sys.stderr)
            _verify_file(entry / ARCHIVE_NAME, ARCHIVE_SIZE, ARCHIVE_SHA256)
            if "complete" in names:
                _verify_complete(entry / "complete")
                return entry / "complete" / TRACE_DIRNAME
        # A failed/interrupted preparation never exposes an incomplete directory.
        with tempfile.TemporaryDirectory(prefix=staging_prefix, dir=cache_dir) as tmp:
            staging = Path(tmp) / "entry"
            staging.mkdir()
            archive = entry / ARCHIVE_NAME if seeded else staging / ARCHIVE_NAME
            if not seeded:
                _download(archive)
            _extract(archive, staging / "complete")
            if seeded:
                (staging / "complete").rename(entry / "complete")
            else:
                staging.rename(entry)
        return entry / "complete" / TRACE_DIRNAME


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print only the absolute trajectory directory to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    args = parser.parse_args(argv)
    try:
        print(prepare_traces(args.cache_dir))
    except (TraceError, OSError, tarfile.TarError, ValueError, EOFError) as error:
        print(
            f"prepare_traces.py: {error}. Existing cache entries were not replaced.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(
            "prepare_traces.py: interrupted; no incomplete entry was published",
            file=sys.stderr,
        )
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
