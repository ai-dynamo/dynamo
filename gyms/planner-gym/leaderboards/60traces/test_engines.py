# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the engine settings of the Datasets tab: their source, their identity and the page build."""

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml
from build_leaderboards import (
    DATASET_PAGE,
    TRACE_PAGE,
    check_report,
    load_engines,
    make_report,
    make_trace_view,
    write_report,
)
from extract_engines import CONFIGS, engine_facts, extract

ROOT = Path(__file__).parent
pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.fixture(scope="module")
def report():
    return make_report(ROOT / "inputs")


def page_data(page):
    return json.loads(
        page.split('<script id="report-data" type="application/json">', 1)[1].split(
            "</script>", 1
        )[0]
    )


def test_saved_engine_settings_are_the_base_configs():
    saved = json.loads((ROOT / "inputs/engines.json").read_text())
    assert saved == extract(ROOT / "inputs")
    assert len(saved["cases"]) == 60
    for case_id, row in saved["cases"].items():
        config = CONFIGS / (case_id + ".yaml")
        assert row["source_config"] == {
            "path": "configs/60traces/" + config.name,
            "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        }


def test_engine_facts_are_those_the_simulation_ran_with():
    config = yaml.safe_load((CONFIGS / "D-LC-L05.yaml").read_text())
    facts = engine_facts(config)
    assert facts["static_workers"] == {"prefill": 12, "decode": 4}
    assert facts["static_gpus"] == 12 * 4 + 4 * 8 == config["backend"]["gpu_budget"]
    # Static's GPUs are its fleet's, whatever budget a config states: a replay's is the ceiling.
    config["backend"]["gpu_budget"] = 104
    assert engine_facts(config)["static_gpus"] == 80
    # The page shows the named model and backend, so the simulated ones must be the same.
    for change in (
        lambda backend: backend["model"].update(ais_model_path="another/model"),
        lambda backend: backend["engines"]["decode"].update(ais_backend="sglang"),
        lambda backend: backend["engines"]["prefill"].update(
            ais_backend_version="0.25.0"
        ),
    ):
        changed = yaml.safe_load((CONFIGS / "D-LC-L05.yaml").read_text())
        change(changed["backend"])
        with pytest.raises(ValueError, match="Simulated model or backend"):
            engine_facts(changed)


def test_report_binds_every_trace_to_its_engines(report, tmp_path):
    rows = report["engines"]["rows"]
    assert set(rows) == set(report["experiment_setup"]["rows"]) and len(rows) == 60
    assert all("source_config" in row for row in rows.values())
    # Two traces in the words of their configs.
    small, large = rows["A-HT-S01"], rows["D-LC-L05"]
    assert small["engines"]["aggregate"]["tp_size"] == 1
    assert small["engines"]["aggregate"]["attention_dp_size"] == 8
    assert (small["static_workers"], small["static_gpus"]) == ({"aggregate": 2}, 16)
    assert small["slo"] == {"ttft_ms": 2000, "itl_ms": 50}
    assert large["engines"]["prefill"]["tp_size"] == 4
    assert large["engines"]["decode"]["tp_size"] == 8
    assert large["static_workers"] == {"prefill": 12, "decode": 4}
    assert (large["static_gpus"], large["slo"]["ttft_ms"]) == (80, 1500)
    assert report["engines"]["input_manifest"] == {
        "path": "inputs/engines.json",
        "bytes": (ROOT / "inputs/engines.json").stat().st_size,
        "sha256": hashlib.sha256(
            (ROOT / "inputs/engines.json").read_bytes()
        ).hexdigest(),
    }
    write_report(report, tmp_path, data_only=True)
    proof = json.loads((tmp_path / "validation.json").read_text())["engines"]
    assert proof["validated_cases"] == 60
    assert proof["input_manifest"] == report["engines"]["input_manifest"]


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "topology",
        "pool",
        "slo",
        "static_workers",
        "static_gpus",
        "worker_gpus",
        "model",
        "router",
        "engine_argument",
    ],
)
def test_engine_settings_must_agree_with_the_other_inputs(tmp_path, report, change):
    shutil.copyfile(
        ROOT / "inputs/static-latency.json", tmp_path / "static-latency.json"
    )
    saved = json.loads((ROOT / "inputs/engines.json").read_text())
    rows = saved["cases"]
    row = rows["D-LC-L05"]
    if change == "missing":
        del rows["D-LC-L05"]
    elif change == "extra":
        rows["D-LC-L06"] = row
    elif change == "topology":
        row["topology"] = "agg"
    elif change == "pool":
        row["engines"]["aggregate"] = row["engines"].pop("decode")
    elif change == "slo":
        row["slo"]["ttft_ms"] += 1
    elif change == "static_workers":
        row["static_workers"]["prefill"] += 1
    elif change == "static_gpus":
        row["static_gpus"] += 4
    elif change == "worker_gpus":
        # Still a valid engine, but not the one the fleet's GPUs were counted for.
        row["engines"]["prefill"].update(tp_size=2, attention_dp_size=4)
    elif change == "model":
        row["model"] = "another/model"
    elif change == "router":
        row["router"] = "kv_router"
    else:
        row["engines"]["decode"]["extra_args"]["max_num_seqs"] = 128
    (tmp_path / "engines.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Engine settings"):
        load_engines(tmp_path, report)


def replay_of(records, case_id):
    return next(r["config"] for r in records if r["result"]["case_id"] == case_id)


@pytest.mark.parametrize(
    "change",
    [
        "slo",
        "static_workers",
        "worker_gpus",
        "trace_topology",
        "fleet_gpus",
        "replay_slo",
        "replay_fleet",
        "replay_engine",
        "fingerprint",
        "config_path",
        "unknown_field",
        "schema_version",
    ],
)
def test_each_rule_for_the_engine_settings_holds_on_its_own(tmp_path, report, change):
    """Each change passes every rule but one: where the settings and the Static replay
    are changed alike, or the report itself is changed, only the trace or its fleet
    can tell; where the replay alone is changed, only the replay can; the rest is the
    file's own form."""
    report = copy.deepcopy(report)
    saved = json.loads((ROOT / "inputs/engines.json").read_text())
    replays = json.loads((ROOT / "inputs/static-latency.json").read_text())
    row = saved["cases"]["D-LC-L05"]
    backend = replay_of(replays["records"], "D-LC-L05")["backend"]
    profile = replay_of(replays["records"], "D-LC-L05")["slo_profiles"][0]
    if change == "slo":
        row["slo"]["ttft_ms"] = profile["ttft_ms"] = 1501
    elif change == "static_workers":
        # 14 x 4 + 3 x 8 GPUs: Static's 80 GPUs in another fleet.
        row["static_workers"] = {"prefill": 14, "decode": 3}
        backend["autoscalers"][0]["config"] = {"num_prefill": 14, "num_decode": 3}
    elif change == "worker_gpus":
        # 12 x 6 + 4 x 2 GPUs: Static's 80 GPUs on other engines.
        for pool, size in (("prefill", 6), ("decode", 2)):
            row["engines"][pool]["tp_size"] = backend["engines"][pool]["tp_size"] = size
    elif change == "trace_topology":
        case = next(
            c for c in report["pages"]["disagg"]["cases"] if c["case_id"] == "D-LC-L05"
        )
        case["topology"] = "agg"
    elif change == "fleet_gpus":
        report["experiment_setup"]["rows"]["D-LC-L05"]["baseline_gpus"] += 4
    elif change == "replay_slo":
        profile["itl_ms"] += 1
    elif change == "replay_fleet":
        backend["autoscalers"][0]["config"]["num_decode"] += 1
    elif change == "replay_engine":
        backend["engines"]["prefill"]["extra_args"]["max_num_seqs"] = 128
    elif change == "fingerprint":
        row["source_config"]["sha256"] = "0" * 64
    elif change == "config_path":
        row["source_config"]["path"] = "configs/elsewhere/D-LC-L05.yaml"
    elif change == "unknown_field":
        row["comment"] = "not a setting"
    else:
        saved["schema_version"] = 99
    (tmp_path / "engines.json").write_text(json.dumps(saved))
    (tmp_path / "static-latency.json").write_text(json.dumps(replays))
    with pytest.raises(ValueError, match="Engine settings"):
        load_engines(tmp_path, report)


def test_unchanged_engine_settings_validate_and_are_optional(tmp_path, report):
    assert load_engines(tmp_path, report) is None
    for name in ("engines.json", "static-latency.json"):
        shutil.copyfile(ROOT / "inputs" / name, tmp_path / name)
    assert load_engines(tmp_path, report) == report["engines"]


def test_datasets_page_is_written_checked_and_linked_only_when_built(tmp_path, report):
    view = make_trace_view(ROOT / "inputs", report)
    write_report(report, tmp_path / "with", trace_view=view)
    check_report(report, tmp_path / "with", trace_view=view)
    page = (tmp_path / "with" / DATASET_PAGE[0]).read_text()
    data = page_data(page)
    assert data["selected"] == "datasets" and data["dataset_page"] is True
    assert data["arrivals"] == view["arrivals"] and len(data["arrivals"]) == 60
    # The page carries the arrival series only, not the planners' time series, and
    # it alone carries the engine settings.
    assert "traces" not in data
    assert data["report"]["engines"] == report["engines"]
    for name in ("index.html", "traces.html"):
        other = page_data((tmp_path / "with" / name).read_text())
        assert other["dataset_page"] is True and "engines" not in other["report"]
    (tmp_path / "with" / DATASET_PAGE[0]).write_text(page.replace("vllm", "sglang"))
    with pytest.raises(ValueError, match=DATASET_PAGE[0]):
        check_report(report, tmp_path / "with", trace_view=view)

    # It needs the arrival series and the engine settings.
    write_report(report, tmp_path / "no-arrivals")
    without = {key: value for key, value in report.items() if key != "engines"}
    write_report(without, tmp_path / "no-engines", trace_view=view)
    for folder in ("no-arrivals", "no-engines"):
        assert not (tmp_path / folder / DATASET_PAGE[0]).exists()
        assert '"dataset_page"' not in (tmp_path / folder / "index.html").read_text()
    assert (tmp_path / "no-engines/traces.html").exists()


def test_pages_of_an_earlier_build_are_removed_and_fail_the_check(tmp_path, report):
    view = make_trace_view(ROOT / "inputs", report)
    write_report(report, tmp_path, trace_view=view)
    for name in ("slo-rankings.html", "knowline-vs-jev.html"):
        (tmp_path / name).write_text("stale")
        with pytest.raises(ValueError, match=name):
            check_report(report, tmp_path, trace_view=view)
        write_report(report, tmp_path, trace_view=view)
        assert not (tmp_path / name).exists()
    check_report(report, tmp_path, trace_view=view)
    # A tab whose inputs are gone goes with them.
    without = {key: value for key, value in report.items() if key != "engines"}
    with pytest.raises(ValueError, match=DATASET_PAGE[0]):
        check_report(without, tmp_path, trace_view=view)
    write_report(without, tmp_path, trace_view=view)
    assert not (tmp_path / DATASET_PAGE[0]).exists()
    assert (tmp_path / TRACE_PAGE[0]).exists()
    check_report(without, tmp_path, trace_view=view)
    write_report(without, tmp_path)
    assert not (tmp_path / TRACE_PAGE[0]).exists()
    # The data files alone are not a set of pages.
    (tmp_path / "slo-rankings.html").write_text("kept")
    write_report(without, tmp_path, data_only=True)
    check_report(without, tmp_path, data_only=True)
    assert (tmp_path / "slo-rankings.html").exists()
