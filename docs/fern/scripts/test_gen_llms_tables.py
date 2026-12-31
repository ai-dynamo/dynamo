# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the generated tables in gen_llms_tables.py.

Run: pytest -c docs/fern/scripts/pytest.ini docs/fern/scripts/test_gen_llms_tables.py

CI runs this through the `gen-llms-tables` pre-commit hook. The repo-root
pytest config ignores docs/, so the standalone pytest.ini beside this file
supplies the marker registrations.
"""

import json
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).parent))

import gen_llms_tables as gen  # noqa: E402

# Pure-Python table rendering: no GPU, no engine, no network. Registered in
# pyproject.toml even though the root pytest run ignores docs/ -- the gate that
# runs this file is the `gen-llms-tables` pre-commit hook.
pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]


def data(cuda_rows: list[dict], versions: list[str]) -> dict:
    """A minimal parsed-module stand-in carrying only what the table reads.

    ``versions`` is in RELEASES order (newest first). A ``.postN`` entry is
    recorded as a patch, matching how releases.data.ts classifies post trains.
    """
    return {
        "CUDA_HISTORY": cuda_rows,
        "RELEASES": [
            {"version": f"v{v}", "kind": "patch" if ".post" in v else "stable"}
            for v in versions
        ],
    }


class TestParseDriverFloor:
    def test_reads_the_leading_number(self):
        assert gen.parse_driver_floor("580.xx+") == 580

    def test_orders_numerically_not_lexically(self):
        """A three-digit string compare puts '1000.xx+' before '580.xx+'."""
        floors = sorted(
            [gen.parse_driver_floor(d) for d in ("580.xx+", "1000.xx+", "575.xx+")]
        )
        assert floors == [575, 580, 1000]

    def test_rejects_a_floor_it_cannot_read(self):
        with pytest.raises(gen.TSParseError, match="minDriver"):
            gen.parse_driver_floor("any")


class TestDriverFloorTable:
    def test_one_row_per_distinct_floor_ascending(self):
        table = gen.driver_floor_table(
            data(
                [
                    {"version": "1.3.0", "backend": "vLLM", "minDriver": "580.xx+"},
                    {"version": "1.2.0", "backend": "vLLM", "minDriver": "575.xx+"},
                    {"version": "1.1.0", "backend": "vLLM", "minDriver": "570.xx+"},
                ],
                ["1.3.0", "1.2.0", "1.1.0"],
            )
        )
        floors = [ln.split("|")[1].strip() for ln in table.splitlines()[2:]]
        assert floors == ["570.xx+", "575.xx+", "580.xx+"]

    def test_a_new_floor_flows_through_without_a_code_change(self):
        table = gen.driver_floor_table(
            data(
                [
                    {"version": "1.4.0", "backend": "vLLM", "minDriver": "600.xx+"},
                    {"version": "1.3.0", "backend": "vLLM", "minDriver": "580.xx+"},
                ],
                ["1.4.0", "1.3.0"],
            )
        )
        assert "600.xx+" in table
        assert len(table.splitlines()) == 4  # header, rule, two floors

    def test_a_higher_driver_can_run_the_lower_floor_releases(self):
        """580 satisfies a 575 floor, so the newest 575 release is runnable."""
        table = gen.driver_floor_table(
            data(
                [
                    {"version": "1.3.0", "backend": "SGLang", "minDriver": "580.xx+"},
                    {"version": "1.2.0", "backend": "vLLM", "minDriver": "575.xx+"},
                ],
                ["1.3.0", "1.2.0"],
            )
        )
        rows = {ln.split("|")[1].strip(): ln for ln in table.splitlines()[2:]}
        assert "1.2.0" in rows["580.xx+"]
        assert "1.3.0" in rows["580.xx+"]

    def test_says_none_rather_than_a_dash_when_nothing_runs(self):
        """TensorRT-LLM has no build for the oldest floor; say so."""
        table = gen.driver_floor_table(
            data(
                [
                    {
                        "version": "1.3.0",
                        "backend": "TensorRT-LLM",
                        "minDriver": "580.xx+",
                    },
                    {"version": "1.1.0", "backend": "vLLM", "minDriver": "570.xx+"},
                ],
                ["1.3.0", "1.1.0"],
            )
        )
        oldest = [ln for ln in table.splitlines() if ln.startswith("| 570.xx+")][0]
        assert "None" in oldest
        assert "| - |" not in oldest

    def test_backends_come_from_the_data(self):
        table = gen.driver_floor_table(
            data(
                [{"version": "1.3.0", "backend": "Zebra", "minDriver": "580.xx+"}],
                ["1.3.0"],
            )
        )
        assert "Zebra" in table.splitlines()[0]

    def test_unreleased_versions_do_not_appear(self):
        table = gen.driver_floor_table(
            data(
                [
                    {"version": "1.4.0", "backend": "vLLM", "minDriver": "580.xx+"},
                    {"version": "1.3.0", "backend": "vLLM", "minDriver": "580.xx+"},
                ],
                ["1.3.0"],
            )
        )
        assert "1.4.0" not in table
        assert "1.3.0" in table

    def test_fails_closed_when_no_row_is_released(self):
        with pytest.raises(gen.TSParseError, match="driver"):
            gen.driver_floor_table(
                data(
                    [{"version": "9.9.9", "backend": "vLLM", "minDriver": "580.xx+"}],
                    ["1.3.0"],
                )
            )


class TestPostTrainInheritance:
    """Post trains carry no CUDA_HISTORY row; CUDA_NOTES says they inherit."""

    def test_a_post_train_stands_in_for_its_base(self):
        table = gen.driver_floor_table(
            data(
                [{"version": "0.7.0", "backend": "vLLM", "minDriver": "570.xx+"}],
                ["0.7.0.post1", "0.7.0"],
            )
        )
        assert "0.7.0.post1" in table

    def test_the_newest_post_train_wins(self):
        table = gen.driver_floor_table(
            data(
                [{"version": "0.8.1", "backend": "vLLM", "minDriver": "575.xx+"}],
                ["0.8.1.post3", "0.8.1.post2", "0.8.1.post1", "0.8.1"],
            )
        )
        assert "0.8.1.post3" in table
        assert "0.8.1.post2" not in table

    def test_partial_post_train_does_not_replace_its_runtime_base(self) -> None:
        fixture = data([], ["2.0.0.post1", "2.0.0", "1.0.0.post1", "1.0.0"])
        fixture["RELEASES"][0]["partial"] = True
        assert gen.newest_release_per_base(fixture) == {
            "2.0.0": "2.0.0",
            "1.0.0": "1.0.0.post1",
        }

    def test_a_base_without_post_trains_is_left_alone(self):
        table = gen.driver_floor_table(
            data(
                [{"version": "1.3.0", "backend": "vLLM", "minDriver": "580.xx+"}],
                ["1.3.0"],
            )
        )
        assert "| 1.3.0 |" in table


class TestAgainstRealData:
    def test_main_sidecar_protocol_versions_match_workspace(self) -> None:
        manifest = gen.SCRIPT_DIR.parents[2] / "Cargo.toml"
        pins = tomllib.loads(manifest.read_text())["workspace"]["dependencies"]
        page = (gen.REFERENCE_DIR / "compatibility.mdx").read_text()
        row = next(
            line
            for line in page.splitlines()
            if line.startswith("| main (ToT) | `vllm-proto`")
        )
        for crate in ("vllm-proto", "sglang-api-types", "openengine"):
            version = pins[crate]["version"].removeprefix("=")
            assert f"`{crate}` {version} " in row

    def test_release_notes_are_relative_only_in_mdx(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        page = gen.render_releases_data(real)
        assert "[release notes](releases/dynamo-v1-7-0.mdx#v171post1)" in page
        assert "[release notes](releases/dynamo-v1-7-0.mdx)" in page
        assert (
            "[release notes](https://github.com/ai-dynamo/dynamo/releases/tag/v1.1.0-dev.2)"
            in page
        )
        url = "https://docs.nvidia.com/dynamo/reference/releases/v1-7-0#v171post1"
        assert url in gen.build_json(real)
        assert url in gen.build_atom(real)

    def test_mdx_release_links_accept_legacy_dev_hrefs(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        real["RELEASES"] = [
            {
                "version": "v9.9.0",
                "kind": "stable",
                "notesHref": "/dynamo/dev/reference/releases/v9-9-0#v990",
            }
        ]
        page = gen.render_releases_data(real)
        assert "[release notes](releases/dynamo-v9-9-0.mdx#v990)" in page

    def test_feeds_link_release_notes_on_latest(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        feed = json.loads(gen.build_json(real))
        atom = gen.build_atom(real)
        notes_urls = [r["notesUrl"] for r in feed["releases"] if "notesUrl" in r]
        assert notes_urls
        assert "/dynamo/dev/reference/releases" not in gen.build_json(real)
        docs_urls = [u for u in notes_urls if u.startswith("https://docs.nvidia.com/")]
        assert docs_urls
        assert all(
            u.startswith("https://docs.nvidia.com/dynamo/reference/releases/v")
            for u in docs_urls
        )
        # Releases without a docs page keep their GitHub fallback.
        assert any(
            u.startswith("https://github.com/ai-dynamo/dynamo/releases/tag/")
            for u in notes_urls
        )
        assert (
            '<link rel="alternate" href="https://docs.nvidia.com/dynamo/reference/releases"/>'
            in atom
        )
        assert 'href="https://docs.nvidia.com/dynamo/dev/reference/releases' not in atom
        # Atom ids are permanent; the feed id keeps its original URL.
        assert (
            "  <id>https://docs.nvidia.com/dynamo/dev/reference/releases</id>" in atom
        )

    def test_renders_from_the_checked_in_module(self):
        real = gen.parse_data_module(gen.DATA_TS)
        table = gen.driver_floor_table(real)
        assert table.startswith("| Driver |")
        assert "TensorRT-LLM" in table

    def test_compatibility_table_excludes_frontend_only_release(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        table = gen.render_compatibility(real)
        assert "| v1.7.1 | patch |" in table
        assert "| v1.7.1.post1 |" not in table

    @pytest.mark.parametrize(
        "version",
        [
            "v1.2.0-deepseek-v4-dev.3",
            "v1.2.0-deepseek-v4-dev.2",
            "v1.1.0-dev.3",
            "v1.1.0-dev.2",
        ],
    )
    def test_compatibility_table_keeps_backend_previews(self, version: str) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        assert f"| {version} |" in gen.render_compatibility(real)

    def test_compatibility_table_omits_releases_without_engine_pins(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        real["RELEASES"].append(
            {
                "version": "v0.0.1",
                "kind": "model-build",
                "pins": {"pinsNote": "unavailable"},
            }
        )
        assert "| v0.0.1 |" not in gen.render_compatibility(real)

    def test_frontend_only_post_release_precedes_its_base(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        versions = [r["version"] for r in real["RELEASES"]]
        assert versions.index("v1.7.1.post1") < versions.index("v1.7.1")

    def test_frontend_only_post_release_keeps_base_runtime_artifacts(self) -> None:
        real = gen.parse_data_module(gen.DATA_TS)
        releases = {r["version"]: r for r in real["RELEASES"]}
        base = releases["v1.7.1"]
        post = releases["v1.7.1.post1"]
        assert post["partial"]
        assert "enterprise" not in post
        assert post["pins"] == base["pins"]
        assert post["wheel"] == base["version"].removeprefix("v")
        assert "1.7.1.post1" not in gen.driver_floor_table(real)


class TestEnterpriseArtifacts:
    ARTIFACTS = [
        {"component": "vLLM runtime", "ref": "nvcr.io/x/vllm-runtime-enterprise:{tag}"},
        {"component": "Chart", "ref": "https://h/charts/platform-enterprise-{tag}.tgz"},
    ]

    def test_newest_enterprise_release_sets_line_and_tag(self):
        body = gen.render_enterprise_artifacts(
            {
                "RELEASES": [
                    {"version": "v1.6.0"},
                    {"version": "v1.5.1", "enterprise": "Oct 6, 2026"},
                    {"version": "v1.5.0", "enterprise": "Sep 28, 2026"},
                ],
                "ENTERPRISE_ARTIFACTS": self.ARTIFACTS,
            }
        )
        assert "The Dynamo 1.5 release line" in body
        assert "| vLLM runtime | `nvcr.io/x/vllm-runtime-enterprise:1.5.1` |" in body
        assert "platform-enterprise-1.5.1.tgz" in body

    def test_renders_from_the_checked_in_module(self) -> None:
        data = gen.parse_data_module(gen.DATA_TS)
        release = next(r for r in data["RELEASES"] if r.get("enterprise"))
        tag = release["version"].removeprefix("v")
        expected = [
            a["ref"].replace("{tag}", tag)
            for a in data["ENTERPRISE_ARTIFACTS"]
            if "since" not in a or Version(a["since"]) <= Version(tag)
        ]
        body = gen.render_enterprise_artifacts(data)
        assert body.count("-enterprise") == len(expected)
        assert all(f"`{ref}`" in body for ref in expected)
        assert "{tag}" not in body

    @pytest.mark.parametrize(
        "tag, has_sidecar",
        [
            ("1.7.0", False),
            ("1.7.1", False),
            ("1.7.1.post1", False),
            ("1.8.0", True),
            ("1.10.0", True),
        ],
    )
    def test_supported_set_by_release(self, tag: str, has_sidecar: bool) -> None:
        data = gen.parse_data_module(gen.DATA_TS)
        data["RELEASES"] = [{"version": f"v{tag}", "enterprise": "Dec 3, 2026"}]
        body = gen.render_enterprise_artifacts(data)
        artifacts = data["ENTERPRISE_ARTIFACTS"]
        excluded = sum(
            1 for a in artifacts if "since" in a and Version(a["since"]) > Version(tag)
        )
        assert body.count("-enterprise") == len(artifacts) - excluded
        assert (f"dynamo-sidecar-enterprise:{tag}`" in body) == has_sidecar
        assert "{tag}" not in body

    def test_v180_enterprise_images_and_chart(self) -> None:
        data = gen.parse_data_module(gen.DATA_TS)
        data["RELEASES"] = [r for r in data["RELEASES"] if r["version"] == "v1.8.0"]
        body = gen.render_enterprise_artifacts(data)
        assert body.count("-enterprise:1.8.0`") == 6
        assert "dynamo-sidecar-enterprise:1.8.0`" in body
        assert body.count("-enterprise-1.8.0.tgz`") == 1

    def test_json_gives_enterprise_dates_an_iso_twin(self):
        real = gen.parse_data_module(gen.DATA_TS)
        releases = json.loads(gen.build_json(real))["releases"]
        dated = [r for r in releases if "enterprise" in r]
        assert dated
        for rel in dated:
            assert rel["enterpriseIso"] == gen.iso_date(rel["enterprise"])


class TestGeneratedNightlyLedger:
    def test_loads_generated_rows(self, tmp_path: Path):
        path = tmp_path / "nightly.generated.ts"
        path.write_text(
            "export const NIGHTLY_BUILDS = [\n"
            '  { version: "1.5.0.dev20260914", date: "Sep 14, 2026", '
            'packages: ["ai-dynamo", "ai-dynamo-runtime", "kvbm"] },\n'
            "];\n"
        )

        assert gen.load_nightly_builds(path) == [
            {
                "version": "1.5.0.dev20260914",
                "date": "Sep 14, 2026",
                "packages": ["ai-dynamo", "ai-dynamo-runtime", "kvbm"],
            }
        ]

    def test_rejects_incomplete_generated_rows(self, tmp_path: Path):
        path = tmp_path / "nightly.generated.ts"
        path.write_text(
            'export const NIGHTLY_BUILDS = [{ version: "1.5.0.dev20260914" }];\n'
        )

        with pytest.raises(
            gen.TSParseError, match="require version, date, and packages"
        ):
            gen.load_nightly_builds(path)
