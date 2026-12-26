# Container Compliance Tooling

Inline pipeline that generates per-image license NOTICES at build time, gates the
build on a license policy, and ships a base-image SBOM corpus that drives both
baseline subtraction (so NOTICES attributes only what we redistribute on top of the
upstream base) and a CI drift check that fails fast when a base image moves.

There is no separate extraction job anymore. Every shipped image builds a `licenses`
stage (see `../templates/compliance.Dockerfile`) that runs the generators against its
own filesystem; CI extracts `/legal` and `/sboms` from that stage with a warm cache.

## Layout

| Path | Purpose |
|------|---------|
| `generators/` | Per-ecosystem NOTICES generators: `rust`, `python`, `dpkg`, `go`, `native`, plus `common.py` (shared `Component` + `render_notices`) and `__main__.py` (orchestrator). |
| `policy/` | `licenses.toml` (allow/deny SPDX lists + per-package `[[exceptions]]`) and `validate.py` (the build-failing policy gate). |
| `base_sboms/` | The baseline corpus: `manifest.json`, slim CycloneDX `*.cdx.json`, `capture_baseline_sbom.py`, and `check_drift.py`. |
| `osrb/` | Release-time OSRB submission packager (`package.py`) and its `distribution.yaml` / `linkage.yaml`. |
| `overrides.py`, `license_overrides.yaml` | Authoritative `(ecosystem, name) → SPDX` overrides consulted before automatic detection. |
| `native_packages.yaml` | From-source / binary components attributed via a hand-curated overlay (optional `license_text_path`). |
| `verify_sbom_diff.py` | Cross-checks generated NOTICES against the base SBOM corpus; fails on drift. |
| `resolve_diff_base.py` | Picks the baseline commit to diff a build's OSRB CSV against (PR→main / post-merge→main / release branch→prior release tag). |
| `diff_osrb_csv.py` | Diffs two OSRB CSVs into a change-typed `*.diff.csv` (additions, version bumps, license changes, removals). |

## How it works

The vllm/sglang/trtllm runtime images use the inline system below;
frontend/planner stay on the legacy `shared-compliance.yml` scan until they
migrate. For each runtime image, `templates/compliance.Dockerfile` adds a
`licenses` stage that `FROM`s the image's pre-compliance stage (`pre_runtime`)
and runs:

```bash
python3 -m compliance.generators \
    --ecosystem python,rust,dpkg[,native] \
    --venv ${VIRTUAL_ENV} \
    --output-dir /legal \
    ${BASELINE_SBOM_FILE:+--subtract-sbom /opt/compliance/base_sboms/${BASELINE_SBOM_FILE}}
```

Each generator emits a `NOTICES-<Ecosystem>.txt` (with the full upstream license text per
package where available) plus a `<ecosystem>-deps.csv` into `/legal`, then the policy gate
runs `compliance.policy.validate` against `licenses.toml` and the build fails on any
denied / `UNKNOWN` license not covered by an exception. The `sboms` and `legal` scratch
stages expose `/sboms` and `/legal` for CI extraction; the final runtime stage does
`COPY --from=licenses /legal /legal` so NOTICES ship inside the image.

The generator also writes `THIRD-PARTY.txt` into `/legal`: this run's NOTICES files, then
every component of the `--subtract-sbom` baseline with its licenses (Debian packages limited
to those still installed when `dpkg` is scanned, each followed by its copyright file where
the image ships one), then one canonical text per SPDX license. `--source-location <url>`
overrides the pointer to the published corresponding source; by default it names the Dynamo
source archive on NGC for `--source-version`, which every image build passes from
`pyproject.toml`.

`BASELINE_SBOM_FILE` is rendered from `container/context.yaml`'s per-(framework, device)
`baseline_sbom` key (see `render.py:_resolve_compliance_inputs`). When set, the generators
subtract the baseline's components so NOTICES attribute only what Dynamo adds on top of the
upstream base. When empty, nothing is subtracted and the policy gate fails on any denied
license the base image carries, so an image is either baselined or skips these stages.

## Base SBOM corpus & drift

`base_sboms/manifest.json` maps each `(from_image, baseline_image)` pair to a slim
CycloneDX baseline. `capture_baseline_sbom.py` resolves digests, verifies the layer-prefix
invariant, syft-scans the baseline, and writes the slim SBOM. `check_drift.py` runs on every
PR and on a daily cron (`.github/workflows/compliance-base-drift.yml`); it fails if a recorded
digest moved or the layer-prefix invariant no longer holds, which means a vendor silently
switched a base image and the corpus must be re-captured.

A tag bump is the other way a baseline goes stale, and the upsert key includes `from_tag`, so
re-capturing on a new tag appends rather than replaces. Pass `--prune-superseded` to drop the
old tag's rows and the SBOM files nothing references any more; leaving them behind eventually
fails the drift check, which re-resolves every row against the registry.

For TRT-LLM this is automated: `.github/workflows/auto-dep-upgrade-trigger.yml` re-captures both
architectures against the new tag and commits the refreshed corpus alongside the version bump, so
`runtime_image_tag` and `baseline_sbom` never diverge. A capture that fails pushes nothing.

## CI integration

- **Inline extraction** — `.github/actions/compliance-extract` extracts `/legal` + `/sboms`
  from the build's warm cache, runs `verify_sbom_diff.py`, and uploads the artifacts.
- **Drift check** — `.github/workflows/compliance-base-drift.yml` validates the corpus.
- **OSRB bundle** — `osrb/package.py` stitches per-image artifacts into a release submission.

Artifacts appear in the workflow run as `compliance-<prefix>-<suffix>-legal` /
`-sboms` / `-sources`.

### Per-build OSRB diff

Alongside each `osrb-<image>-<arch>-<sha8>.csv`, the compliance-extract action
writes `osrb-<image>-<arch>-<sha8>.diff.csv` comparing this build's dependency
set against a context-dependent baseline. The diff notes four change kinds —
additions, version bumps, license changes, removals — ordered by change bucket
(additions → version+license changes → version bumps → license-only changes →
removals), then by ecosystem (`rust, python, go, dpkg, native`), then name.

The baseline (resolved by `resolve_diff_base.py`) depends on where the build runs:

- **PR targeting `main`** → the PR's true merge-base (fork point), walking backward
  on first-parent history only when that commit lacks this container's
  `compliance-<sha>-<container>` artifact. Advancing `main` alone does not move
  this starting point; it moves when the PR is rebased or updated with `main`.
- **Post-merge on `main`** → the same walk, starting from the previous commit on `main`.
- **PR targeting / post-merge on `release/*`** → the release tag `vX.Y.Z` that is
  the highest one strictly older than the current version (semver order first —
  `1.3.0` beats `1.2.5` for a `1.3.1` build regardless of publish date). Among
  tags sharing an `X.Y.Z` base (e.g. `v1.2.3-nemo-3` vs `v1.2.3-minimax`), the
  one published later wins.
- **Nightly** → the previous successful scheduled run of the nightly workflow
  (found via the Actions API); manual runs are excluded and the selected run's
  commit names the baseline artifact.

The baseline CSV is fetched by downloading the baseline commit's
`compliance-<baseSHA>-<container>` artifact (needs `actions: read`). Baselines
live only as Actions artifacts, so an expired/absent one is not fatal: the diff
then contains a single `baseline_unavailable` row and the build stays green.

Each arch also gets a self-describing `baseline/` folder next to the diff so the
archive records exactly what was compared against:

```text
linux_<arch>/
  osrb-<container>-<arch>-<sha8>.diff.csv
  baseline/
    BASELINE.md                              # selection rules + baseline SHA, commit link, generating-run link, label
    osrb-<container>-<arch>-<baseSHA8>.csv   # a copy of the baseline CSV (absent when the baseline was unavailable)
```

## Preferred license choices and additions

Generated dependency and diff CSVs append a `chosen_license` column while preserving the original SPDX fields. The preference order is `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, then `Zlib`. Selection chooses a complete eligible `OR` alternative, deduplicates identical terms, and retains every distinct required `AND` term. Among eligible conjunctions, sorted license preferences are compared lexicographically; for example, `(Apache-2.0 AND BSD-3-Clause) OR MIT` selects the complete conjunction. `WITH` modifiers remain attached and require explicit review outside the exact six-license set.

| Declared expression | `chosen_license` | Six-license addition gate |
|---|---|---|
| `MIT OR Apache-2.0` | `Apache-2.0` | Pass |
| `MIT AND BSD-3-Clause AND MIT` | `MIT AND BSD-3-Clause` | Pass |
| `(Apache-2.0 AND GPL-3.0-only) OR MIT` | `MIT` | Pass |
| `(MIT OR Apache-2.0) AND MPL-2.0` | `Apache-2.0 AND MPL-2.0` | Fail |
| `LGPL-3.0-or-later OR MPL-2.0` | `LGPL-3.0-or-later OR MPL-2.0` | Fail |
| `Apache-2.0 WITH LLVM-exception` | `Apache-2.0 WITH LLVM-exception` | Fail |

Both runtime and component-image extraction invoke `diff_osrb_csv.py --check-additions`. New package names and newly observed chosen license terms must fit the six-license set. Version-only changes with the same chosen terms remain subject to the existing image license policy; the addition gate does not depend on whether the diff represents a version change as one row or multiple add/remove rows. Without a comparable baseline, the gate checks every current dependency. A broader allowlist entry does not waive this addition review.

The legacy planner attribution scan also emits `chosen_license` and invokes the same new-license check through `process_results.py --check-additions`. Its baseline is the resolved parent image, so the check applies to packages and chosen terms introduced above that parent, rather than changes since a preceding Dynamo build. Its diff includes license-only changes, even when a package's version stays the same. Release manifests and the standalone Go/Rust dependency CSV exporters also recompute choices from their declared SPDX fields.

The diff and baseline evidence are written before reporting a gate failure. Both architecture reports are retained even if one fails. Unknown or malformed license text remains visible in `chosen_license` and cannot pass the strict addition gate. NOTICES and CycloneDX keep the declared license expressions; selecting an allowed alternative does not remove required terms or invent a license grant.

The focused CPU-only tests run in the existing pre-commit job and can be run locally with `python3 -m pytest -c container/compliance/pytest.ini container/compliance/tests/test_license_selection.py container/compliance/tests/test_diff_osrb_csv.py container/compliance/tests/test_license_text.py`.

## License detection

Detection is conservative: only unambiguous matches get an SPDX identifier. `UNKNOWN`
fails the policy gate, surfacing the package for an explicit override in
`license_overrides.yaml` or a signed-off `[[exceptions]]` entry in `policy/licenses.toml`.
