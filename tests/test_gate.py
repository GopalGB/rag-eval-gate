"""Gate behaviour: pass, fail, and fail-closed cases, plus the CLI exit code."""

import copy
import json
import subprocess
import sys
from pathlib import Path

from evalgate.gate import check_system, load_thresholds

ROOT = Path(__file__).resolve().parents[1]

RESULT = {
    "status": "ok",
    "metrics": {
        "ndcg_at_10": 0.70,
        "recall_at_10": 0.80,
        "recall_at_50": 0.90,
        "mrr_at_10": 0.70,
    },
    "latency_ms": {"p50": 2.0, "p95": 10.0},
}

THRESHOLDS = {
    "ndcg_at_10_min": 0.65,
    "recall_at_10_min": 0.75,
    "recall_at_50_min": 0.85,
    "mrr_at_10_min": 0.65,
    "p95_latency_ms_max": 50.0,
}


def _with(**metric_overrides):
    result = copy.deepcopy(RESULT)
    result["metrics"].update(metric_overrides)
    return result


def test_passes_when_every_check_clears():
    report = check_system("bm25_tuned", RESULT, THRESHOLDS)
    assert report.passed
    assert len(report.checks) == 5


def test_value_equal_to_threshold_passes():
    report = check_system("bm25_tuned", _with(ndcg_at_10=0.65), THRESHOLDS)
    assert report.passed


def test_quality_below_minimum_fails_and_names_the_check():
    report = check_system("bm25_tuned", _with(ndcg_at_10=0.60), THRESHOLDS)
    assert not report.passed
    assert [c.name for c in report.checks if not c.passed] == ["ndcg_at_10_min"]


def test_latency_above_maximum_fails():
    slow = copy.deepcopy(RESULT)
    slow["latency_ms"]["p95"] = 51.0
    report = check_system("bm25_tuned", slow, THRESHOLDS)
    assert [c.name for c in report.checks if not c.passed] == ["p95_latency_ms_max"]


def test_missing_metric_fails_closed():
    broken = copy.deepcopy(RESULT)
    del broken["metrics"]["recall_at_50"]
    report = check_system("bm25_tuned", broken, THRESHOLDS)
    assert not report.passed


def test_missing_system_fails_closed():
    report = check_system("no_such_system", None, THRESHOLDS)
    assert not report.passed


def test_system_that_did_not_run_fails_closed():
    report = check_system(
        "bm25_rerank", {"status": "not_run", "reason": "x"}, THRESHOLDS
    )
    assert not report.passed


def test_load_thresholds_reads_yaml_with_comments(tmp_path):
    path = tmp_path / "gate.yaml"
    path.write_text("# margin rule comment\nthresholds:\n  ndcg_at_10_min: 0.6\n")
    assert load_thresholds(path) == {"ndcg_at_10_min": 0.6}


def _run_cli(tmp_path, system_result, system_name="bm25_tuned"):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"systems": {system_name: system_result}}))
    config = tmp_path / "gate.yaml"
    config.write_text(
        "thresholds:\n" + "".join(f"  {k}: {v}\n" for k, v in THRESHOLDS.items())
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "evalgate.gate",
            "--results",
            str(results),
            "--system",
            system_name,
            "--config",
            str(config),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_cli_exits_zero_on_pass(tmp_path):
    proc = _run_cli(tmp_path, RESULT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout


def test_cli_exits_one_on_fail(tmp_path):
    proc = _run_cli(tmp_path, _with(mrr_at_10=0.1))
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
