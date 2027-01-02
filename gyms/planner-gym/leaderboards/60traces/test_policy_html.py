# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the real policy/setup helpers for new and saved resource policies."""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def test_a_planner_without_a_color_of_its_own_is_still_drawn():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the HTML's JavaScript helpers")
    template = Path(__file__).with_name("leaderboard.html").read_text()
    colors = "const traceStyle =" + (
        template.split("const traceStyle =", 1)[1].split("const traceState", 1)[0]
    )
    known = ["mpc", "planner", "keda", "reactive", "static", "knowline31b", "rl"]
    program = """
const fs = require('node:fs');
const vm = require('node:vm');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(vm.runInNewContext(data.source + '\\nJSON.stringify(traceStyle)', {plannerIds:data.planners}));
"""
    completed = subprocess.run(
        [node, "-e", program],
        input=json.dumps({"source": colors, "planners": [*known, "new-a", "new-b"]}),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    style = json.loads(completed.stdout)
    assert list(style) == [*known, "new-a", "new-b"]
    assert len({value["color"] for value in style.values()}) == 9


@pytest.mark.parametrize(
    "policy,budget,label,key",
    [
        (
            {"gpu_budget_extra_workers": 3},
            36,
            "Static + 3 × max(worker GPUs)",
            "baseline-plus-3-max-workers",
        ),
        ({"gpu_budget_multiplier": 1}, 12, "1× Static", "1x"),
        ({"gpu_budget_multiplier": 2}, 24, "2× Static", "2x"),
    ],
)
def test_html_policy_and_setup_use_the_saved_report_contract(
    policy, budget, label, key
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the HTML's JavaScript helpers")
    template = Path(__file__).with_name("leaderboard.html").read_text()
    helpers = template.split("const resourceMultiplier=", 1)[1].split(
        "function methods(){", 1
    )[0]
    case = {"case_id": "test", "topology": "disagg", "regime": "LC", "size": "small"}
    setup = dict(
        initial_workers={"prefill": 1, "decode": 1},
        gpus_per_worker={"prefill": 4, "decode": 8},
        initial_gpus=12,
        baseline_gpus=12,
        gpu_budget=budget,
        min_workers={"prefill": 1, "decode": 1},
        max_workers={"prefill": (budget - 8) // 4, "decode": (budget - 4) // 8},
        worker_limits={"min_total": 2, "max_total": (budget - 8) // 4 + 1},
        min_gpus=12,
    )
    payload = dict(
        source="const resourceMultiplier=" + helpers,
        report={
            "resource_policy": policy,
            "pages": {"disagg": {"cases": [case]}},
            "experiment_setup": {"rows": {"test": setup}},
        },
    )
    program = """
const fs = require('node:fs');
const vm = require('node:vm');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const result = vm.runInNewContext(data.source + '\\nJSON.stringify({html:experimentSetup(),key:resourcePolicyKey,text:resourcePolicyText})', {report:data.report,esc:String});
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
    assert label in result["html"]
    assert f"<b>{budget}</b>" in result["html"]
    assert result["key"] == key
    assert "undefined" not in result["html"]
    if "gpu_budget_extra_workers" in policy:
        assert "plus 3 × the largest per-worker GPU cost" in result["text"]
        assert "3× Static" not in result["html"]


def test_the_hub_header_and_the_way_back_to_the_dashboards():
    """The pages carry the Dynamo Hub header and crumbs wherever they are opened.

    The hub copies the pages from this directory, so every link to the hub is absolute, and no
    relative link leaves the directory of the pages.
    """
    template = Path(__file__).with_name("leaderboard.html").read_text()
    hub = "https://ai-dynamo.org/"
    header = template.split('<header class="hubhead">', 1)[1].split("</header>", 1)[0]

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.found = []
            self.text = None

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self.text = ""
                self.found.append([dict(attrs).get("href"), ""])

        def handle_data(self, data):
            if self.text is not None:
                self.found[-1][1] += data

        def handle_endtag(self, tag):
            if tag == "a":
                self.text = None

    links = Links()
    links.feed(header)
    assert [(href, text.strip()) for href, text in links.found] == [
        (hub, "Dynamo Hub"),
        (hub + "#top", "Community"),
        (hub + "#updates", "Updates"),
        (hub + "#slides", "Slides"),
        (hub + "#dashboards", "Dashboards"),
        ("https://docs.nvidia.com/dynamo/dev", "Docs ↗"),
        ("https://github.com/ai-dynamo/dynamo", "GitHub ↗"),
        (hub + "slack", "Slack ↗"),
    ]

    # One way back to the list of dashboards, under the header and above the page, on every host.
    crumb = '<div class="crumbs"><a href="https://ai-dynamo.org/#dashboards">← All dashboards</a>'
    assert template.count(crumb) == 1
    assert (
        template.index("</header>")
        < template.index(crumb)
        < template.index('<main class="wrap" id="app">')
    )
    assert "hidden" not in template.split(crumb, 1)[0].rsplit("<div", 1)[1]

    # The gym's own tabs are files beside the page.
    tabs = template.split('<nav class="subnav nav"', 1)[1].split("</nav>", 1)[0]
    assert re.findall(r'href="([^"]*)"', tabs) == [
        "index.html",
        "aggregated.html",
        "disaggregated.html",
        "latency.html",
        "datasets.html",
        "traces.html",
    ]

    # Every other link, in the markup and in the markup the script writes, is absolute or a file of the directory.
    targets = [target for _, target in re.findall(r"href=([\"'])(.*?)\1", template)]
    assert len(targets) > 20
    for target in targets:
        assert target.startswith("https://") or (
            "/" not in target and not target.startswith(".")
        ), target
    # A relative link is one of the six pages or a file that is published beside them.
    files = set(re.findall(r'href="([^"]*)"', tabs)) | {
        "leaderboard-summary.csv",
        "aggregated-runs.csv",
        "disaggregated-runs.csv",
        "static-latency-runs.csv",
        "validation.json",
        "leaderboards.json",
    }
    for target in targets:
        if target.startswith("https://"):
            continue
        name = target.split("#", 1)[0]
        if name and "${" not in name:
            assert name in files, target
    # The pages load nothing: no element has a source, no style sheet is linked or imported, no
    # style names a file, and the only absolute addresses are those of links.
    assert re.search(r"\ssrc\s*=", template) is None
    assert re.search(r"<link\b", template) is None
    assert "url(" not in template and "@import" not in template
    assert set(re.findall(r'[\w-]+="https://', template)) == {'href="https://'}
    # The theme is the hub's: its key is read before the first paint, and its button is in the header.
    head = template.split("<style>", 1)[0]
    assert "localStorage.getItem('hubTheme')" in head
    assert "localStorage.setItem('hubTheme'" in template
    assert header.count('id="themeBtn"') == 1
