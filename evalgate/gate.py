"""Quality gate: compares one system's measured results against config/gate.yaml.

Fails closed: a missing system, a system that did not run, a missing metric,
or an empty threshold set all count as FAIL.

Usage:
    python3 -m evalgate.gate --results results/results.json --system bm25_tuned
Exit code 0 = every check passed, 1 = anything else.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "gate.yaml"

# threshold key -> (section of a system result, field, comparison)
SPECS: dict[str, tuple[str, str, str]] = {
    "ndcg_at_10_min": ("metrics", "ndcg_at_10", ">="),
    "recall_at_10_min": ("metrics", "recall_at_10", ">="),
    "recall_at_50_min": ("metrics", "recall_at_50", ">="),
    "mrr_at_10_min": ("metrics", "mrr_at_10", ">="),
    "p95_latency_ms_max": ("latency_ms", "p95", "<="),
}


@dataclass(frozen=True)
class Check:
    name: str
    value: float | None
    threshold: float
    op: str
    passed: bool
    source: str


@dataclass
class Report:
    system: str
    checks: list[Check] = field(default_factory=list)
    reason: str = ""

    @property
    def passed(self) -> bool:
        return (
            not self.reason and bool(self.checks) and all(c.passed for c in self.checks)
        )


def load_thresholds(path: Path) -> dict[str, float]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    thresholds = data.get("thresholds") or {}
    unknown = sorted(set(thresholds) - set(SPECS))
    if unknown:
        raise ValueError(f"unknown threshold keys in {path}: {unknown}")
    return {key: float(value) for key, value in thresholds.items()}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def check_system(
    system: str, result: dict[str, Any] | None, thresholds: dict[str, float]
) -> Report:
    report = Report(system=system)
    if result is None:
        report.reason = "system not found in results"
        return report
    if result.get("status") != "ok":
        report.reason = f"system status is {result.get('status')!r}, not 'ok'"
        return report
    if not thresholds:
        report.reason = "no thresholds configured"
        return report
    for key in sorted(thresholds):
        section, field_name, op = SPECS[key]
        threshold = thresholds[key]
        value = _number((result.get(section) or {}).get(field_name))
        if value is None:
            passed = False
            source = f"{section}.{field_name} missing"
        elif op == ">=":
            passed = value >= threshold
            source = f"{section}.{field_name}"
        else:
            passed = value <= threshold
            source = f"{section}.{field_name}"
        report.checks.append(Check(key, value, threshold, op, passed, source))
    return report


def format_report(report: Report) -> str:
    lines = [f"gate: {report.system}"]
    if report.reason:
        lines.append(f"  FAIL  {report.reason}")
    for c in report.checks:
        mark = "PASS" if c.passed else "FAIL"
        shown = "missing" if c.value is None else f"{c.value:.4f}"
        lines.append(
            f"  {mark}  {c.name:<20} {c.source:<26} {shown} {c.op} {c.threshold:g}"
        )
    lines.append(f"  RESULT: {'PASS' if report.passed else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quality gate for one system.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.results.read_text(encoding="utf-8"))
        thresholds = load_thresholds(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"gate error: {exc}")
        return 1
    result = (payload.get("systems") or {}).get(args.system)
    report = check_system(args.system, result, thresholds)
    print(format_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
