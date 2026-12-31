# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the dashboards' and alert rules' queries: python3 -m unittest test_queries.py

Prometheus can scrape a frontend through two jobs, and then holds every series twice. So every query takes
the max over the copies before it does anything else, and that max keeps every label the metric sets
itself. The labels are read from the table in docs/monitoring.md.

The copies are read at different moments. For a gauge that moves much between two scrapes the max reads
high, so those in MOVES_FAST take the average over the copies instead.

This is not a PromQL parser. `promtool check rules` is, and it is the full check of the alert rules.
"""

import json
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GUIDE = HERE.parent / "docs/monitoring.md"
DASHBOARDS = [
    HERE / "session-scheduler-dashboard.json",
    REPO / "dev/observability/grafana_dashboards/session-scheduler.json",
]
ALERTS = REPO / "dev/observability/session-scheduler-alert-rules.yml"
PREFIX = "dynamo_component_router_plugin_session_scheduler_"
SCRAPE_LABELS = {"namespace", "pod"}
# Gauges that move much between two scrapes, with the labels they set themselves.
MOVES_FAST = {"dynamo_frontend_worker_active_prefill_tokens": {"worker_id", "dp_rank"}}
AVERAGE_BEFORE = re.compile(r"avg by \((?P<labels>[^)]*)\)\s*\(\s*$")
# A metric, its selector, and the function over its range if there is one.
SERIES = re.compile(
    rf"(?:(?:increase|rate|delta|max_over_time)\()?{PREFIX}(?P<name>\w+)(?P<selector>\{{[^}}]*\}})?"
)
MAX_BEFORE = re.compile(r"max by \((?P<labels>[^)]*)\)\s*\(\s*$")
AGGREGATION_BEFORE = re.compile(r"\b(?P<how>\w+)(?: by \([^)]*\))?\s*\(\s*$")
# PromQL reads a "(" after group_left as its list of labels, not as the start of an expression.
GROUP_THEN_EXPRESSION = re.compile(r"group_(?:left|right)\s*\(\s*\w+\s*(?:by\b|\()")


def labels_by_metric(guide: str) -> dict[str, set[str]]:
    """The labels each metric sets, from the rows `| names | type | labels | meaning |`, and the
    shorter rows `| name{labels} | type | meaning |`."""
    found = {}
    for line in guide.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 5 or cells[2] not in ("counter", "gauge", "histogram"):
            continue
        for name, inside in re.findall(r"`(\w+)\{([^}]*)\}`", cells[1]):
            found[name] = set(re.findall(r"\w+", inside))
        if len(cells) < 6:
            continue
        labels = [set(re.findall(r"`(\w+)`", part)) for part in cells[3].split(";")]
        for i, name in enumerate(re.findall(r"`(\w+)`", cells[1])):
            found[name] = labels[min(i, len(labels) - 1)]
    return found


def problems(query: str, own_labels: dict[str, set[str]]) -> list[str]:
    """What is wrong with a query, in words."""
    found = []
    if query.count("(") != query.count(")"):
        found.append("the brackets do not match")
    if GROUP_THEN_EXPRESSION.search(query):
        found.append("group_left needs () before an expression in brackets")
    for match in SERIES.finditer(query):
        name, before = match["name"], query[: match.start()]
        inner = MAX_BEFORE.search(before)
        aggregation = AGGREGATION_BEFORE.search(before)
        if inner is None:
            # Of copies, the largest is right and their absence is the same.
            if aggregation is None or aggregation["how"] not in ("max", "absent"):
                found.append(f"{name}: no max over the copies")
            continue
        if not re.search(r"\bsum(?: by \([^)]*\))?\s*\(\s*$", before[: inner.start()]):
            continue  # a max alone may merge what it likes
        metric = re.sub(r"_(bucket|sum|count)$", "", name)
        needed = SCRAPE_LABELS | own_labels[metric if metric in own_labels else name]
        if name.endswith("_bucket"):
            needed |= {"le"}
        fixed = set(re.findall(r'(\w+)="', match["selector"] or ""))
        missing = (
            needed - fixed - {label.strip() for label in inner["labels"].split(",")}
        )
        if missing:
            found.append(
                f"{name}: the max merges different {', '.join(sorted(missing))}"
            )
    for name, labels in MOVES_FAST.items():
        for match in re.finditer(rf"\b{name}\b", query):
            inner = AVERAGE_BEFORE.search(query[: match.start()])
            kept = inner["labels"].split(",") if inner else []
            missing = (SCRAPE_LABELS | labels) - {label.strip() for label in kept}
            if missing:
                found.append(
                    f"{name}: no average that keeps {', '.join(sorted(missing))}"
                )
    return found


def dashboard_queries(path: Path) -> dict[str, str]:
    """The queries of a dashboard by panel and letter, rows included."""
    panels, queries = list(json.loads(path.read_text())["panels"]), {}
    while panels:
        panel = panels.pop()
        panels += panel.get("panels", [])
        for target in panel.get("targets", []):
            queries[f"{panel['title']} {target['refId']}"] = target["expr"]
    return queries


def alert_queries(path: Path) -> dict[str, str]:
    """The expression of every alert, on one line or as a block."""
    rule = re.compile(
        r"- alert: (\w+)\n +expr: (?:\|\n)?(.*?)\n +(?:for|labels):", re.DOTALL
    )
    return dict(rule.findall(path.read_text()))


class QueriesTest(unittest.TestCase):
    def setUp(self):
        self.own_labels = labels_by_metric(GUIDE.read_text())

    def check(self, queries: dict[str, str]):
        self.assertGreater(len(queries), 10)
        for name, query in queries.items():
            with self.subTest(name):
                self.assertEqual(problems(query, self.own_labels), [])

    def test_dashboards(self):
        for path in DASHBOARDS:
            with self.subTest(path.name):
                self.check(dashboard_queries(path))

    def test_alert_rules(self):
        queries = alert_queries(ALERTS)
        self.assertEqual(len(queries), ALERTS.read_text().count("- alert: "))
        self.check(queries)

    def test_faults_are_found(self):
        seats, offered = f"{PREFIX}seated_sessions", f"{PREFIX}turns_offered_total"
        prompts = "dynamo_frontend_worker_active_prefill_tokens"
        by_worker = "by (namespace, pod, worker_id, dp_rank)"
        for query, fault in (
            (f"sum(avg {by_worker} ({prompts}))", None),
            (f"sum(max {by_worker} ({prompts}))", "no average"),
            (f"sum(avg by (namespace, pod) ({prompts}))", "worker_id"),
            (f"sum by (tier) (max by (namespace, pod, tier) ({seats}))", None),
            (f"max by (tier) ({seats})", None),
            (f"sum by (tier) ({seats})", "no max"),
            (seats, "no max"),
            (f"sum(increase({offered}[5m]))", "no max"),
            (
                f"sum(max by (namespace, pod, tier) (increase({offered}[5m])))",
                "policy_class",
            ),
            (f"sum(max by (pod, tier) ({seats}))", "namespace"),
            (
                f"max({seats}) < on (tier) group_left (max by (tier) ({seats}) - 1)",
                "group_left",
            ),
            (
                f"max({seats}) < on (tier) group_left () (max by (tier) ({seats}) - 1)",
                None,
            ),
            (f"max({seats}", "brackets"),
        ):
            with self.subTest(query):
                found = problems(query, self.own_labels)
                self.assertEqual(bool(found), fault is not None, found)
                self.assertIn(fault or "", " ".join(found))


if __name__ == "__main__":
    unittest.main()
