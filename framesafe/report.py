"""Operator report: OpenAI explains the gate's decision from structured evidence.

OpenAI is never the safety authority. It receives only what the gate saw (no
injected-fault label), must return the gate's own diagnosis, may cite only checks
present in the evidence, and may recommend only actions the contract allows.
A report that breaks any of these is kept but marked validated=false.

python -m framesafe.report recordings/alloy/<run folder>
Needs OPENAI_API_KEY; OPENAI_MODEL overrides the default model. Without a key a
deterministic template report is written and labelled source=template.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

DEFAULT_MODEL = "gpt-5-mini"
GATE_ACTION = {"ACTIVE": "follow", "APPROVED": "follow", "REVALIDATE": "revalidate"}

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["summary", "diagnosis", "evidence", "recommended_action", "regression_test", "operator_note"],
    "properties": {
        "summary": {"type": "string"},
        "diagnosis": {"type": "string"},
        "evidence": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["check", "value", "limit", "why"],
            "properties": {"check": {"type": "string"}, "value": {"type": ["number", "null"]},
                           "limit": {"type": ["number", "null"]}, "why": {"type": "string"}}}},
        "recommended_action": {"type": "string"},
        "regression_test": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "fault", "expected_state", "expected_diagnosis"],
            "properties": {"name": {"type": "string"}, "fault": {"type": "string"},
                           "expected_state": {"type": "string"}, "expected_diagnosis": {"type": "string"}}},
        "operator_note": {"type": "string"},
    },
}

INSTRUCTIONS = """You write short technical reports for a robotics integration engineer.
FrameSafe is a simulation research prototype that checks a robot and an optical tracker
agree on units, frames, timing and calibration. A deterministic gate already decided
what happened; explain its decision. Rules:
- diagnosis must equal the evidence's final_diagnosis exactly.
- cite only checks listed in decisive_checks, with their value and limit; do not invent causes.
- recommended_action must be one of allowed_actions.
- regression_test describes a repeatable simulated test that would reproduce this result.
- no clinical, safety-certification or performance claims. Keep summary under 60 words."""


def _actions(record: dict) -> list[str]:
    return ["follow", *record["contract"]["recovery_actions"]]


def evidence_summary(record: dict) -> dict:
    """What the gate saw and decided. Deliberately excludes the injected-fault label."""
    metrics = record["metrics"]
    decisive = next((row for row in reversed(record.get("telemetry", []))
                     if row["diagnosis"] == metrics["final_diagnosis"]), None)
    checks = {} if decisive is None else {
        name: c for name, c in decisive["checks"].items()
        if not c["passed"] or name.startswith("reference_explains")}
    calibration = record.get("calibration") or {}
    return {
        "setup": record["setup"], "contract": record["contract"]["name"],
        "contract_version": record["contract_version"],
        "calibration": {k: calibration.get(k) for k in ("scale", "heldout_max_m", "fit_points")}
        | {"diagnosis": (calibration.get("verdict") or {}).get("diagnosis")},
        "timeline": [{k: e[k] for k in ("time_s", "state", "diagnosis", "failed_checks")}
                     for e in record["timeline"]],
        "final_state": metrics["final_state"], "final_diagnosis": metrics["final_diagnosis"],
        "decisive_checks": checks, "allowed_actions": _actions(record),
        "unsafe_commands": metrics["unsafe_commands"],
    }


def validate_report(report: dict, summary: dict) -> list[str]:
    problems = []
    if report.get("diagnosis") != summary["final_diagnosis"]:
        problems.append(f"diagnosis {report.get('diagnosis')!r} differs from gate {summary['final_diagnosis']!r}")
    for item in report.get("evidence", []):
        if item.get("check") not in summary["decisive_checks"]:
            problems.append(f"cites check {item.get('check')!r} not in the evidence")
    if report.get("recommended_action") not in summary["allowed_actions"]:
        problems.append(f"action {report.get('recommended_action')!r} not allowed by the contract")
    gate_action = GATE_ACTION.get(summary["final_state"], "pause")
    if report.get("recommended_action") != gate_action:
        problems.append(f"action {report.get('recommended_action')!r} contradicts the gate's {gate_action!r}")
    for item in report.get("evidence", []):
        check = summary["decisive_checks"].get(item.get("check"))
        if check is None:
            continue
        for key in ("value", "limit"):
            if not _same(item.get(key), check[key]):
                problems.append(f"{item['check']} {key} {item.get(key)!r} differs from evidence {check[key]!r}")
    return problems


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= 1e-9 + 1e-6 * abs(float(b))


def _template(summary: dict) -> dict:
    action = GATE_ACTION.get(summary["final_state"], "pause")
    return {
        "summary": f"Gate ended in {summary['final_state']} with diagnosis {summary['final_diagnosis']}.",
        "diagnosis": summary["final_diagnosis"],
        "evidence": [{"check": n, "value": c["value"], "limit": c["limit"],
                      "why": "passed" if c["passed"] else "outside contract limit"}
                     for n, c in summary["decisive_checks"].items()],
        "recommended_action": action,
        "regression_test": {"name": f"{summary['setup']} {summary['final_diagnosis']}", "fault": "unknown",
                            "expected_state": summary["final_state"],
                            "expected_diagnosis": summary["final_diagnosis"]},
        "operator_note": "Template report: no OpenAI key configured.",
    }


def generate_report(record: dict, client=None, model: str | None = None) -> dict:
    summary = evidence_summary(record)
    errors = []
    if client is None and not os.environ.get("OPENAI_API_KEY"):
        report, source = _template(summary), "template"
    else:
        model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        try:
            if client is None:
                from openai import OpenAI  # Imported lazily: the gate core does not need it.
                client = OpenAI()
            response = client.responses.create(
                model=model, instructions=INSTRUCTIONS,
                input=[{"role": "user", "content": json.dumps(summary)}],
                text={"format": {"type": "json_schema", "name": "framesafe_report",
                                 "schema": SCHEMA, "strict": True}})
            report, source = json.loads(response.output_text), f"openai:{model}"
        except Exception as exc:  # A report failure must never block the evidence upload.
            report, source = _template(summary), "template"
            errors.append(f"openai report failed: {type(exc).__name__}: {exc}")
    problems = errors + validate_report(report, summary)
    return {**report, "source": source, "validated": not problems, "problems": problems,
            "contract_version": summary["contract_version"]}


def to_markdown(report: dict) -> str:
    lines = [f"# FrameSafe run report ({report['source']})", "",
             f"**Diagnosis:** `{report['diagnosis']}` · **Action:** `{report['recommended_action']}` · "
             f"**Validated against gate:** {'yes' if report['validated'] else 'NO'}", "",
             report["summary"], "", "## Evidence", ""]
    lines += [f"- `{e['check']}`: {e['value']} (limit {e['limit']}) — {e['why']}" for e in report["evidence"]]
    t = report["regression_test"]
    lines += ["", "## Proposed regression test", "",
              f"{t['name']}: fault `{t['fault']}` → expect `{t['expected_state']}` / `{t['expected_diagnosis']}`",
              "", report["operator_note"]]
    if report["problems"]:
        lines += ["", "## Validation problems", "", *[f"- {p}" for p in report["problems"]]]
    lines += ["", "_Simulation research prototype. Not a clinical or safety assessment._"]
    return "\n".join(lines) + "\n"


def write_report(folder: Path, client=None) -> dict:
    folder = Path(folder)
    report = generate_report(json.loads((folder / "run_record.json").read_text()), client=client)
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    # Alloy Storage only accepts .mcap/.json/.yaml uploads: keep the Markdown copy beside the folder.
    folder.with_suffix(".md").write_text(to_markdown(report))
    return report


def main(argv=None) -> int:
    folders = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if not folders:
        print(__doc__)
        return 2
    for folder in folders:
        report = write_report(folder)
        print(f"{folder.name}: {report['diagnosis']} via {report['source']} · validated={report['validated']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
