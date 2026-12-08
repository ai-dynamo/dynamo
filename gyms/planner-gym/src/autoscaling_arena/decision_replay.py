# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate and merge an exact saved prefix of self-hosted model decisions."""

import hashlib
import json


def valid_prefix(path, *, model):
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["status"] != "ok":
                break
            if row.get("model") != model or row.get("provider") != "self_hosted":
                raise ValueError("Unexpected decision identity")
            expected = hashlib.sha256(
                json.dumps(row["request"], sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            if row["request_sha256"] != expected:
                raise ValueError("Decision request digest differs")
            rows.append(row)
    return rows


def complete_rows(path):
    """Every fully written row of a decision log, failed attempts included."""
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def dispatch_ledger(log):
    """The file beside a decision log that names every call before it is sent."""
    return log.with_name(log.name + ".dispatched")


def dispatched_calls(log):
    """API calls that left for the model, by the ledger beside a decision log.

    A call is written there before it is sent. A process that is ended while
    the model answers writes no row of that decision, and the call is spent
    all the same.
    """
    ledger = dispatch_ledger(log)
    if not ledger.exists():
        return 0
    with ledger.open() as stream:
        return max(
            (
                json.loads(line)["api_calls_used"]
                for line in stream
                if line.endswith("\n")
            ),
            default=0,
        )


def recorded_calls(rows):
    """API attempts that the rows of a decision log have spent, replayable or not.

    Every row carries the cumulative count after its tick, so a failed or
    interrupted call is charged, and a tick whose only feasible fleet is
    forced by its bounds spends none. A row without the count is charged as
    one attempt for each row up to it.
    """
    return max(
        (row.get("api_calls_used", index) for index, row in enumerate(rows, 1)),
        default=0,
    )


def merge_prefix(previous, observed):
    for old, new in zip(previous, observed):
        if any(
            old[key] != new[key] for key in ("request_sha256", "answers", "targets")
        ):
            raise ValueError("Continuation changed an already recorded decision")
    return previous + observed[len(previous) :]
