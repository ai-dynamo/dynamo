# AIPerf upgrade notes

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

Kept up to date by each AIPerf upgrade pull request; see the
[dependency-upgrade skill](../SKILL.md).

- **Published as:** `aiperf` on PyPI.
- **Release notes:** [ai-dynamo/aiperf releases](https://github.com/ai-dynamo/aiperf/releases).

## Upgrades

| Version | Pull request |
|---------|--------------|
| 0.14.0 | #20027 |
| 0.13.0 | #15495 |

## Files changed

- `benchmarks/pyproject.toml`, `container/deps/requirements.benchmark.txt`: the
  AIPerf pins.
- `benchmarks/multimodal/sweep/experiments/epd/run_experiment.py`:
  `EXPECTED_AIPERF_VERSION`, and `aiperf profile` flags when outputs change.
- `benchmarks/frontend/scripts/sweep_k8s/aiperf.py`,
  `benchmarks/frontend/scripts/README.md`: the version installed by the sweep,
  and `aiperf profile` flags when outputs change.
- `docs/fern/pages/recipes/feature-benchmarks/kv-router-a-b-testing.md`: the
  version installed in the example job.
- `tests/dependencies/test_aiperf_consistency.py`: expected versions, and the
  Python, Pillow, and zstandard ranges AIPerf requires.
- When AIPerf's requirements change: `container/deps/requirements.*.txt`,
  `container/deps/overrides.*.txt`, and the frontend, planner, and TRT-LLM
  runtime Dockerfile templates, which carry Pillow pins and build workarounds.

## Files left alone

- `recipes/` and `examples/`, including their AIPerf image tags and digests.
- `benchmarks/incluster/` job images.

## Validation

```bash
python3 -m pytest tests/dependencies -q
pre-commit run --files <changed files>
```

`tests/dependencies/test_aiperf_consistency.py` checks that the pins agree and
that Dynamo's Python, Pillow, and zstandard ranges accept AIPerf's. Changes to
`container/` also need full CI, which builds the images.

## Decisions

- Leave `recipes/` and `examples/` unchanged and mention stale AIPerf pins
  there in the pull request; their owners maintain them. (#20027)
- Change the files the previous upgrade changed, and justify any other file in
  the pull request description. (#20027)
- In Key Changes, call a file a pin change only if it changes an AIPerf version;
  list files that only lose a comment separately. (#20027)
- Remove an override or build workaround only when the new AIPerf metadata
  shows it is no longer needed; 0.14.0 removed the Pillow overrides and the
  ARM-only `crick` build after AIPerf declared `pillow~=13.0.0` and made `crick`
  optional. (#20027)
- When AIPerf changes its default outputs, keep the sweeps' outputs unchanged
  with flags; 0.14.0 writes `outputs.json` by default, so both sweeps pass
  `--no-export-outputs-json`. (#20027)
