# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Write Custom records, summaries, and portable JSON/HTML reports."""

from __future__ import annotations

import dataclasses
import datetime as dt
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..model_tests.case import Case
from .validation import FAILURE_CATEGORIES, FAILURE_SUBCATEGORIES, json_dumps

DEFAULT_TITLE = "Tool Calling Qualification Report"


class ReportWriter:
    def __init__(
        self,
        output_dir: Path,
        *,
        config: dict[str, Any],
        cases: tuple[Case, ...],
    ) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results_path = output_dir / "results.jsonl"
        self.failures_path = output_dir / "failures.jsonl"
        self.summary_path = output_dir / "summary.md"
        self.config_path = output_dir / "run_config.json"
        self.cases_path = output_dir / "cases.json"

        self.results_file = self.results_path.open("a", encoding="utf-8")
        self.failures_file = self.failures_path.open("a", encoding="utf-8")
        self.records: list[dict[str, Any]] = []
        self.started = utc_now()

        self.config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        self.cases_path.write_text(
            json.dumps(
                [dataclasses.asdict(case) for case in cases],
                indent=2,
                ensure_ascii=False,
                default=list,
            ),
            encoding="utf-8",
        )

    def close(self) -> None:
        self.results_file.close()
        self.failures_file.close()

    def record(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        print(json_dumps(record), file=self.results_file, flush=True)
        if not record["pass"]:
            print(json_dumps(record), file=self.failures_file, flush=True)

    def write_summary(self) -> None:
        total = len(self.records)
        failed = sum(1 for record in self.records if not record["pass"])
        passed = total - failed
        by_case = Counter(record["case_id"] for record in self.records)
        failed_by_case = Counter(
            record["case_id"] for record in self.records if not record["pass"]
        )
        by_mode = Counter(record["mode"] for record in self.records)
        failed_by_mode = Counter(
            record["mode"] for record in self.records if not record["pass"]
        )
        failure_kinds = Counter(
            err["kind"] for record in self.records for err in record.get("errors", [])
        )
        failure_categories = Counter(
            record.get("failure_category") or "unclassified"
            for record in self.records
            if not record["pass"]
        )

        lines = [
            "# Tool Calling Probe Report",
            "",
            f"- Started: `{self.started}`",
            f"- Updated: `{utc_now()}`",
            f"- Total requests: `{total}`",
            f"- Passed: `{passed}`",
            f"- Failed: `{failed}`",
            f"- Dynamo/API failures: `{failure_categories.get('dynamo_api', 0)}`",
            f"- Infrastructure failures: `{failure_categories.get('infrastructure', 0)}`",
            f"- Model-quality failures: `{failure_categories.get('model_quality', 0)}`",
            f"- Unclassified failures: `{failure_categories.get('unclassified', 0)}`",
            f"- Results JSONL: `{self.results_path}`",
            f"- Failures JSONL: `{self.failures_path}`",
            "",
            "## By Mode",
            "",
            "| Mode | Total | Failed |",
            "|---|---:|---:|",
        ]
        for mode, count in sorted(by_mode.items()):
            lines.append(f"| `{mode}` | {count} | {failed_by_mode.get(mode, 0)} |")

        lines.extend(
            [
                "",
                "## By Case",
                "",
                "| Case | Total | Failed |",
                "|---|---:|---:|",
            ]
        )
        for case_id, count in sorted(by_case.items()):
            lines.append(
                f"| `{case_id}` | {count} | {failed_by_case.get(case_id, 0)} |"
            )

        lines.extend(
            [
                "",
                "## Failure Kinds",
                "",
                "| Kind | Count |",
                "|---|---:|",
            ]
        )
        if failure_kinds:
            for kind, count in failure_kinds.most_common():
                lines.append(f"| `{kind}` | {count} |")
        else:
            lines.append("| none | 0 |")

        failed_records = [record for record in self.records if not record["pass"]]
        lines.extend(
            [
                "",
                "## Failure Examples",
                "",
                "| Iteration | Case | Mode | Category | Finish | Error Kinds | Response ID |",
                "|---:|---|---|---|---|---|---|",
            ]
        )
        for record in failed_records[:50]:
            kinds = ", ".join(err["kind"] for err in record.get("errors", []))
            response = record.get("response", {})
            lines.append(
                "| {iteration} | `{case}` | `{mode}` | `{category}` | `{finish}` | {kinds} | `{rid}` |".format(
                    iteration=record["iteration"],
                    case=record["case_id"],
                    mode=record["mode"],
                    category=record.get("failure_category") or "unclassified",
                    finish=response.get("finish_reason"),
                    kinds=kinds,
                    rid=response.get("id") or "",
                )
            )

        self.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def local_timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def safe_slug(value: str) -> str:
    slug = "".join(ch if ch.isalnum() or ch in ".-" else "-" for ch in value)
    return slug.strip(".-")[:96] or "run"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def bounded(value: Any, max_chars: int) -> Any:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if len(encoded) <= max_chars:
        return value
    return {
        "truncated": True,
        "original_chars": len(encoded),
        "json_prefix": encoded[:max_chars],
    }


def public_record(record: dict[str, Any], *, detail_chars: int) -> dict[str, Any]:
    result = {
        key: record.get(key)
        for key in (
            "timestamp",
            "iteration",
            "case_id",
            "description",
            "mode",
            "api",
            "regression_refs",
            "required_capabilities",
            "runtime_provenance",
            "pass",
            "failure_category",
            "failure_subcategory",
            "failure_kinds",
            "errors",
            "warnings",
            "agent_loop",
        )
    }
    for key in (
        "request",
        "response",
        "raw_response",
        "content",
        "reasoning_content",
        "final_messages",
        "turns",
        "executed_tool_calls",
    ):
        if key in record:
            result[key] = bounded(record[key], detail_chars)
    return result


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    failed = sum(not bool(record.get("pass")) for record in records)
    categories = {category: 0 for category in FAILURE_CATEGORIES}
    subcategories = {
        f"{category}.{subcategory}": 0
        for category in FAILURE_CATEGORIES
        for subcategory in FAILURE_SUBCATEGORIES[category]
    }
    kinds: dict[str, int] = {}
    for record in records:
        if record.get("pass"):
            continue
        category = record.get("failure_category")
        if category not in categories:
            category = "unclassified"
        categories[str(category)] += 1
        subcategory = record.get("failure_subcategory")
        if subcategory not in FAILURE_SUBCATEGORIES.get(str(category), ()):
            subcategory = FAILURE_SUBCATEGORIES[str(category)][-1]
        subcategories[f"{category}.{subcategory}"] += 1
        for kind in record.get("failure_kinds") or ():
            kinds[str(kind)] = kinds.get(str(kind), 0) + 1
    return {
        "total": total,
        "passed": total - failed,
        "failed": failed,
        "pass_rate": None if total == 0 else round((total - failed) / total, 4),
        "failure_categories": categories,
        # Fine-grained view: "<category>.<subcategory>" -> failed record count,
        # plus how many failed records raised each error kind.
        "failure_subcategories": subcategories,
        "failure_kinds": dict(sorted(kinds.items())),
        "dynamo_api_failures": categories["dynamo_api"],
        "infrastructure_failures": categories["infrastructure"],
        "model_quality_failures": categories["model_quality"],
        "unclassified_failures": categories["unclassified"],
        # Backward-compatible aliases consumed by the existing overview dashboard.
        "dynamo_errors": categories["dynamo_api"],
        "serving_errors": categories["dynamo_api"],
    }


def json_details(title: str, value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    encoded = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)
    return (
        f"<details><summary>{html.escape(title)}</summary>"
        f"<pre>{html.escape(encoded)}</pre></details>"
    )


def render_html(report: dict[str, Any], records: list[dict[str, Any]]) -> str:
    summary = report["summary"]
    categories = summary.get("failure_categories") or {}
    category_summary = (
        f"Dynamo/API: {int(categories.get('dynamo_api') or 0)} · "
        f"Infrastructure: {int(categories.get('infrastructure') or 0)} · "
        f"Model quality: {int(categories.get('model_quality') or 0)}"
    )
    unclassified = int(categories.get("unclassified") or 0)
    if unclassified:
        category_summary += f" · Unclassified: {unclassified}"
    subcategory_counts = {
        name: int(count or 0)
        for name, count in (summary.get("failure_subcategories") or {}).items()
        if int(count or 0)
    }
    if subcategory_counts:
        category_summary += " · " + ", ".join(
            f"{name.replace('_', ' ')}: {count}"
            for name, count in sorted(subcategory_counts.items())
        )
    rows = []
    for record in records:
        passed = bool(record.get("pass"))
        failure_category = record.get("failure_category")
        failure_subcategory = record.get("failure_subcategory")
        category_label = (
            ""
            if passed
            else " · "
            + html.escape(str(failure_category or "unclassified").replace("_", " "))
            + (
                " / " + html.escape(str(failure_subcategory).replace("_", " "))
                if failure_subcategory
                else ""
            )
        )
        rows.append(
            '<article class="record">'
            f"<h2><code>{html.escape(str(record.get('case_id')))}</code> "
            f"<span class=\"{'pass' if passed else 'fail'}\">"
            f"{'PASS' if passed else 'FAIL'}</span>{category_label}</h2>"
            f"<p>{html.escape(str(record.get('mode')))}</p>"
            + json_details("Errors", record.get("errors"))
            + json_details("Request", record.get("request"))
            + json_details("Response", record.get("response"))
            + json_details("Raw response", record.get("raw_response"))
            + json_details("Turns", record.get("turns"))
            + "</article>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(str(report['title']))}</title>
<style>body{{font:14px/1.5 system-ui;margin:32px;max-width:1200px;color:#172033}}code,pre{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;padding:12px;border-radius:6px;max-height:640px;overflow:auto}}details{{margin:8px 0}}summary{{cursor:pointer;color:#1358c8;font-weight:600}}.record{{border-top:1px solid #d9dee8;padding:16px 0}}.pass{{color:#166534}}.fail{{color:#b91c1c}}.muted{{color:#667085}}</style></head>
<body><h1>{html.escape(str(report['title']))}</h1>
<p><strong>{summary['passed']}/{summary['total']}</strong> passed · <strong>{summary['failed']}</strong> failed<br><span class="muted">{html.escape(category_summary)}</span></p>
<p><a href="artifacts/latest.json">latest.json</a> · <a href="artifacts/results.public.jsonl">results.public.jsonl</a></p>
{''.join(rows)}</body></html>"""


def write_static_site(
    report: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    site_dir: Path,
    model_slug: str,
    root_alias: bool,
) -> None:
    failures = [record for record in records if not record.get("pass")]

    def publish(page_dir: Path) -> None:
        artifacts_dir = page_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        write_json(artifacts_dir / "latest.json", report)
        write_jsonl(artifacts_dir / "results.public.jsonl", records)
        write_jsonl(artifacts_dir / "failures.public.jsonl", failures)
        (page_dir / "index.html").write_text(
            render_html(report, records), encoding="utf-8"
        )

    publish(site_dir / "models" / model_slug)
    if root_alias:
        publish(site_dir)
