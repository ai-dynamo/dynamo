# AIPerf

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

- **Upstream:** [ai-dynamo/aiperf releases](https://github.com/ai-dynamo/aiperf/releases),
  published to PyPI as `aiperf`.
- **Last upgrades to follow:** 0.14.0 (#20027) and 0.13.0 (#15495).

## Pins to change

Every one of these must name the same version.

| File | What to change |
|------|----------------|
| `benchmarks/pyproject.toml` | `aiperf==` in `dependencies` |
| `container/deps/requirements.benchmark.txt` | `aiperf==` |
| `benchmarks/multimodal/sweep/experiments/epd/run_experiment.py` | `EXPECTED_AIPERF_VERSION` |
| `benchmarks/frontend/scripts/sweep_k8s/aiperf.py` | `pip install aiperf==` in the pod script |
| `benchmarks/frontend/scripts/README.md` | install line in the prerequisites table |
| `docs/fern/pages/recipes/feature-benchmarks/kv-router-a-b-testing.md` | `pip install aiperf==` in the job manifest |
| `tests/dependencies/test_aiperf_consistency.py` | expected version strings |

Find any new ones with:

```bash
git grep -n -E 'aiperf[=~<>!]=|EXPECTED_AIPERF_VERSION' -- ':!recipes' ':!examples'
```

## Check against the release

Compare the new release's package metadata (`requires-python`,
`Requires-Dist`) with the previous one:

```bash
uv pip install --dry-run "aiperf==<version>"   # or read https://pypi.org/pypi/aiperf/<version>/json
```

Then update only what changed:

- **Python range.** `test_benchmark_python_range_matches_aiperf` checks that
  `benchmarks/pyproject.toml` `requires-python` matches AIPerf's.
- **Pillow.** `requirements.common.txt` sets Pillow for every image, and the
  TRT-LLM runtime Dockerfile repeats the range. Keep the floor inside AIPerf's
  Pillow range; the Pillow tests in the consistency file check all of these.
- **zstandard.** `requirements.{common,test,vllm}.txt` must accept AIPerf's
  requirement.
- **Workarounds.** The frontend and planner Dockerfiles once carried overrides
  and ARM-only build steps for AIPerf's dependencies. Remove one only when the
  new metadata shows it is no longer needed.
- **CLI and outputs.** The EPD sweep (`run_experiment.py`) and the frontend
  sweep (`sweep_k8s/aiperf.py`) call `aiperf profile` and parse its output. If
  the release changes a flag, a default output file, or the report format,
  update those callers. Example: 0.14.0 started writing `outputs.json` by
  default, so both callers now pass `--no-export-outputs-json`.

## Validate

```bash
python3 -m pytest tests/dependencies -q
pre-commit run --files <changed files>
```

If you changed a Dockerfile or a `container/deps` file, say in the pull
request that full CI (container builds) must run before merge.

## Leave alone

- `recipes/` and `examples/`, including their AIPerf image tags and digests.
- `benchmarks/incluster/` job images, unless a comment there describes
  something the release removed.
