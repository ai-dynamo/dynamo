#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve pinned predecessor Service IP literals in published capture exports."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import generate_upgrade_fixtures as fixtures


def revision(ref):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
        cwd=fixtures.ROOT,
        text=True,
    ).strip()


def git_input(commit, path):
    try:
        return subprocess.check_output(
            ["git", "show", f"{commit}:{path.relative_to(fixtures.ROOT).as_posix()}"],
            cwd=fixtures.ROOT,
            stderr=subprocess.PIPE,
        ).decode("utf-8")
    except subprocess.CalledProcessError as error:
        if (
            b"does not exist in" in error.stderr
            or b"exists on disk, but not in" in error.stderr
        ):
            return None
        raise


def normalize_exports(baseline_ref, equivalent_ref=None, apply=False, audit_dir=None):
    baseline = revision(baseline_ref)
    equivalent = revision(equivalent_ref) if equivalent_ref else None
    updates, locks = {}, {}
    summary = {
        "baselineRef": baseline_ref,
        "baselineRevision": baseline,
        "changedInputs": [],
        "preservedServices": 0,
        "baselineIdenticalInputs": 0,
    }
    for role in ("history", "compatibility"):
        paths = fixtures.fixture_inputs(role)
        lock_path = fixtures.FIXTURES / f"{role}.lock.json"
        if not paths and not lock_path.exists():
            continue
        lock = json.loads(lock_path.read_text())
        actual = {
            str(path.relative_to(fixtures.FIXTURES)): fixtures.digest(path)
            for path in paths
        }
        if lock["inputs"] != actual:
            raise ValueError(
                f"{role} input inventory does not match its provenance lock"
            )
        fixtures.check_export_normalization(lock, fixtures.FIXTURES)
        entries = dict(lock.get("exportNormalization", {}).get("inputs", {}))
        role_changed = False
        for path in paths:
            relative = str(path.relative_to(fixtures.FIXTURES))
            predecessor = git_input(baseline, path)
            if predecessor is None:
                continue
            if equivalent and predecessor != git_input(equivalent, path):
                raise ValueError(f"Baseline refs differ for {relative}")
            raw = path.read_bytes().decode("utf-8")
            published, count = fixtures.preserve_service_ips(raw, predecessor)
            if not count:
                continue
            existing = lock.get("exportNormalization")
            if existing and (
                existing["baselineRevision"] != baseline
                or existing["baselineRef"] != baseline_ref
                or relative in entries
            ):
                raise ValueError(
                    f"Refusing to normalize an already normalized capture again: {relative}"
                )
            entries[relative] = fixtures.export_normalization_entry(
                raw, published, predecessor, count
            )
            updates[relative] = (raw, published)
            role_changed = True
            lock["inputs"][relative] = entries[relative]["publishedInputSHA256"]
            summary["changedInputs"].append(relative)
            summary["preservedServices"] += count
            summary["baselineIdenticalInputs"] += published == predecessor
        if role_changed:
            lock["exportNormalization"] = fixtures.export_normalization(
                entries, baseline_ref, baseline
            )
            locks[lock_path.name] = lock
    if not apply or not updates:
        return summary

    # Stage all exported inputs and locks together; raw release observations are never edited.
    backup = fixtures.FIXTURES.with_name(".upgrade-service-ip-backup")
    if backup.exists():
        raise ValueError(f"Previous normalization backup exists: {backup}")
    stage = Path(
        tempfile.mkdtemp(prefix=".upgrade-service-ips-", dir=fixtures.FIXTURES.parent)
    )
    try:
        shutil.copytree(fixtures.FIXTURES, stage, dirs_exist_ok=True)
        for relative, (raw, published) in updates.items():
            if audit_dir is not None:
                audit = Path(audit_dir) / relative
                audit.parent.mkdir(parents=True, exist_ok=True)
                audit.write_bytes(raw.encode("utf-8"))
            (stage / relative).write_bytes(published.encode("utf-8"))
        for name, lock in locks.items():
            (stage / name).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        fixtures.FIXTURES.rename(backup)
        try:
            stage.rename(fixtures.FIXTURES)
        except BaseException:
            backup.rename(fixtures.FIXTURES)
            raise
        shutil.rmtree(backup)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-ref",
        required=True,
        help="Git ref resolved and recorded as an immutable predecessor commit",
    )
    parser.add_argument(
        "--equivalent-ref",
        help="Require shared predecessor inputs to match this ref byte for byte",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        help="Optional external directory retaining raw exported inputs",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        result = normalize_exports(
            args.baseline_ref, args.equivalent_ref, args.apply, args.audit_dir
        )
        print(json.dumps(result, indent=2))
        if args.check and result["changedInputs"]:
            raise SystemExit(1)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
