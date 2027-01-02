# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every page carries the planners' footnotes: what each noted planner is, that
the configurations of Dynamo-planner, KEDA, Reactive and Dynamo-MPC were selected
per trace, in-sample, and that Dynamo-RL was trained on the same traces."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from build_leaderboards import DATASET_PAGE, PAGES, PLANNER_NOTES, PLANNERS, TRACE_PAGE

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

ROOT = Path(__file__).parent
NOTE = PLANNER_NOTES["planner"]
SELECTED = "selected per trace by its goodput per GPU on that same trace (in-sample)"


def test_the_notes_state_per_trace_selection_and_one_configuration_for_the_others():
    assert f"It runs a planner configuration {SELECTED}." in NOTE
    for planner in ("mpc", "keda", "reactive"):
        assert f"It runs settings {SELECTED}." in PLANNER_NOTES[planner]
    assert "KEDA, Reactive and Dynamo-MPC run settings selected the same way." in NOTE
    assert (
        "Dynamo-Agent runs one configuration for all traces, "
        "Dynamo-RL one learned policy for all traces, "
        "and Static keeps the original fleet." in NOTE
    )
    assert "selected per trace" not in PLANNER_NOTES["knowline31b"]
    # Dynamo-RL has no settings to select, but it was trained on these traces.
    assert "with no settings per trace" in PLANNER_NOTES["rl"]
    assert (
        "trained on replays of these same 60 traces (in-sample)" in PLANNER_NOTES["rl"]
    )
    # The order gives the marks: †, ‡, §, ¶, ‖, #.
    assert list(PLANNER_NOTES) == [
        "planner",
        "mpc",
        "knowline31b",
        "keda",
        "reactive",
        "rl",
    ]


def test_saved_report_and_pages_carry_the_notes():
    report = json.loads((ROOT / "leaderboards.json").read_text())
    expected = PLANNER_NOTES
    assert report["planner_notes"] == expected
    assert list(report["planner_notes"]) == list(PLANNER_NOTES)
    assert report["planners"] == PLANNERS
    # The template has a mark for every note.
    assert "['†','‡','§','¶','‖','#'][i]" in (ROOT / "leaderboard.html").read_text()
    assert len(PLANNER_NOTES) == 6
    for filename, _ in [*PAGES, DATASET_PAGE, TRACE_PAGE]:
        page = (ROOT / filename).read_text()
        data = page.split('<script id="report-data" type="application/json">', 1)[1]
        for note in expected.values():
            assert json.dumps(note)[1:-1] in data.split("</script>", 1)[0], filename
        # The page code that shows it: the mark, the visible line and the notes list.
        for code in (
            "noteMark(r.planner)",
            "${noteText()}",
            "Object.values(plannerNotes)",
        ):
            assert code in page, (filename, code)


@pytest.mark.parametrize(
    "selected,datasets,policy,limits",
    [
        # The Overview shows no GPU policy, folded or not: it says where the limits are.
        (
            None,
            True,
            False,
            'the <a href="datasets.html">Datasets tab</a> lists every trace’s fleet and GPU limits',
        ),
        (
            None,
            False,
            False,
            "the Aggregated and Disaggregated tabs list every trace’s fleet and GPU limits",
        ),
        (
            "agg",
            True,
            True,
            "see the GPU policy panel above and each trace’s allocation",
        ),
        (
            "trace",
            True,
            True,
            "see the GPU allowance at the top of this page and each trace’s allocation",
        ),
    ],
)
def test_the_folded_notes_and_the_footnote_render_the_note(
    selected, datasets, policy, limits
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the HTML's JavaScript helpers")
    template = (ROOT / "leaderboard.html").read_text()
    notes = (
        "const plannerNotes"
        + template.split("const plannerNotes", 1)[1].split("const number =", 1)[0]
    )
    helpers = (
        "const resourceMultiplier="
        + template.split("const resourceMultiplier=", 1)[1].split(
            "function footer(){", 1
        )[0]
    )
    payload = {
        "source": notes + helpers,
        "selected": selected,
        "dataset_page": datasets,
        "report": {
            "resource_policy": {"gpu_budget_extra_workers": 3},
            "planner_notes": {"planner": NOTE, "keda": "<b>escaped</b>"},
        },
    }
    program = """
const fs = require('node:fs');
const vm = require('node:vm');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const esc = v => String(v).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const result = vm.runInNewContext(data.source + '\\nJSON.stringify({methods:methods(),text:noteText(),mark:noteMark("planner"),second:noteMark("keda"),none:noteMark("static")})', {report:data.report,selected:data.selected,dataset_page:data.dataset_page,esc});
process.stdout.write(result);
"""
    completed = subprocess.run(
        [node, "-e", program],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    result = json.loads(completed.stdout)
    assert f"<li>{NOTE}</li>" in result["methods"]
    assert limits in result["methods"]
    for words in ("GPU allowance", "GPU ceiling", "largest per-worker GPU cost"):
        assert (words in result["methods"]) == policy, words
    assert "Experiment setup" not in result["methods"]
    assert f'<span class="planner-note">† {NOTE}</span>' in result["text"]
    assert (
        '<span class="planner-note">‡ &lt;b&gt;escaped&lt;/b&gt;</span>'
        in result["text"]
    )
    assert 'class="note-mark"' in result["mark"] and "†" in result["mark"]
    # Each planner with a note has its own mark.
    assert "‡" in result["second"] and "†" not in result["second"]
    assert result["none"] == ""
