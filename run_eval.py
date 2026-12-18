#!/usr/bin/env python3
"""Measure retrieval systems on BEIR SciFact, write results, and run the quality gate.

  python3 run_eval.py --data-zip PATH/TO/scifact.zip --reranker-dir PATH/TO/model

Exit code: 0 when the gated system (bm25_tuned) passes, 1 otherwise. Other systems
are reported but do not change the exit code (bm25_title_only fails by design).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evalgate import runner  # noqa: E402
from evalgate.dataset import SCIFACT_DIR, extract_zip, file_digests, load_dataset  # noqa: E402
from evalgate.gate import check_system, format_report, load_thresholds  # noqa: E402
from evalgate.report import render_readme_block, render_results_md, replace_readme_block  # noqa: E402
from evalgate.reranker import (
    MODEL_NAME,
    MODEL_REVISION,
    CrossEncoder,
    RerankerAssetsMissing,
)  # noqa: E402

GATE_SYSTEM = "bm25_tuned"
DEMO_SYSTEM = "bm25_title_only"
PACKAGES = ["rank-bm25", "numpy", "nltk", "onnxruntime", "tokenizers", "pyyaml"]


def cpu_description() -> str:
    if sys.platform == "darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if out:
            return out
    return platform.processor() or platform.machine()


def environment() -> dict[str, Any]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "cpu": cpu_description(),
        "machine": platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": packages,
    }


def run_systems(dataset, cfg: dict[str, Any], requested: list[str], reranker_dir: Path):
    systems: dict[str, Any] = {}
    tuning: dict[str, Any] = {}
    tuned: dict[str, Any] = {}
    qcount = len(dataset.qrels_test)

    def tuned_state() -> dict[str, Any]:
        if not tuned:
            spec = cfg["bm25_tuned"]
            grid = spec["grid"]
            index = runner.build_index(dataset, spec, k1=grid["k1"][0], b=grid["b"][0])
            best, points = runner.tune_bm25(index, dataset, grid["k1"], grid["b"])
            index.set_params(best["k1"], best["b"])
            tuned.update(index=index, best=best, grid=points)
            tuning["bm25_tuned"] = {"k1": best["k1"], "b": best["b"], "grid": points}
            print(
                f"[tune] bm25_tuned chosen k1={best['k1']} b={best['b']} on TRAIN qrels"
            )
        return tuned

    for name in requested:
        spec = cfg[name]
        if spec["kind"] == "bm25":
            if name == "bm25_tuned":
                index = tuned_state()["index"]
            else:
                index = runner.build_index(dataset, spec, k1=spec["k1"], b=spec["b"])
            metrics, latencies = runner.run_bm25_test(index, dataset)
            systems[name] = runner.metrics_block(metrics, latencies, qcount) | {
                "params": _params(index)
            }
        elif spec["kind"] == "rerank":
            base = tuned_state()["index"]
            # Memory is read before the rerank step; below the floor, use fewer candidates.
            free = runner.free_memory_percent()
            low = free is not None and free < runner.MEMORY_FLOOR_PERCENT
            candidates = spec["candidates_low_memory"] if low else spec["candidates"]
            print(f"[rerank] memory free {free}% -> candidates={candidates}")
            try:
                ce = CrossEncoder(reranker_dir)
            except RerankerAssetsMissing as exc:
                systems[name] = {
                    "status": "not_run",
                    "reason": f"reranker model assets unavailable ({exc}); no numbers reported",
                    "memory_free_percent": free,
                    "cost_usd": 0.0,
                }
                print(f"[rerank] not run: {exc}")
                continue
            texts = runner.doc_texts(dataset, "title_text")
            pick, grid = runner.tune_alpha(
                base,
                dataset,
                ce,
                texts,
                candidates,
                spec["alpha_grid"],
                spec["tune_seed"],
                spec["tune_sample_queries"],
            )
            metrics, latencies = runner.run_rerank_test(
                base, dataset, ce, texts, candidates, pick["alpha"]
            )
            systems[name] = runner.metrics_block(metrics, latencies, qcount) | {
                "params": {
                    "alpha": pick["alpha"],
                    "candidates": candidates,
                    "base": spec["base"],
                }
            }
            tuning["bm25_rerank"] = {
                "alpha": pick["alpha"],
                "candidates": candidates,
                "memory_free_percent": free,
                "memory_floor_percent": runner.MEMORY_FLOOR_PERCENT,
                "sample_queries": spec["tune_sample_queries"],
                "seed": spec["tune_seed"],
                "grid": grid,
            }
            print(
                f"[rerank] chosen alpha={pick['alpha']} on {spec['tune_sample_queries']} TRAIN queries"
            )
        else:
            raise ValueError(f"unknown system kind for {name}")
        m = systems[name].get("metrics")
        if m:
            print(
                f"[test] {name}: nDCG@10={m['ndcg_at_10']:.4f} R@10={m['recall_at_10']:.4f} "
                f"R@50={m['recall_at_50']:.4f} MRR@10={m['mrr_at_10']:.4f}"
            )
    return systems, tuning


def _params(index) -> dict[str, float]:
    return {"k1": float(index.bm25.k1), "b": float(index.bm25.b), "stemmed": index.stem}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--systems", help="comma-separated subset of systems (default: all configured)"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--data-zip",
        type=Path,
        help="BEIR SciFact zip; extracted into --data-dir if absent",
    )
    parser.add_argument(
        "--reranker-dir", type=Path, default=ROOT / "models" / "ms-marco-MiniLM-L6-v2"
    )
    parser.add_argument(
        "--systems-config", type=Path, default=ROOT / "config" / "systems.yaml"
    )
    parser.add_argument(
        "--dataset-config", type=Path, default=ROOT / "config" / "dataset.yaml"
    )
    parser.add_argument(
        "--gate-config", type=Path, default=ROOT / "config" / "gate.yaml"
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="do not rewrite the README numbers block",
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.systems_config.read_text(encoding="utf-8"))["systems"]
    dataset_cfg = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    requested = (
        [s.strip() for s in args.systems.split(",")] if args.systems else list(cfg)
    )
    unknown = [s for s in requested if s not in cfg]
    if unknown:
        parser.error(f"unknown systems: {unknown}")

    digests: dict[str, str] = {}
    if args.data_zip:
        if not (args.data_dir / SCIFACT_DIR / "corpus.jsonl").exists():
            digests = extract_zip(args.data_zip, args.data_dir, dataset_cfg.get("md5"))
        else:
            digests = file_digests(args.data_zip)
            if digests["md5"] != dataset_cfg.get("md5"):
                print("zip md5 does not match config/dataset.yaml", file=sys.stderr)
                return 1
    if not (args.data_dir / SCIFACT_DIR / "corpus.jsonl").exists():
        print(
            "dataset not found: pass --data-zip or run scripts/get_data.sh",
            file=sys.stderr,
        )
        return 2

    dataset = load_dataset(args.data_dir)
    print("counts (read from files): " + json.dumps(dataset.counts, sort_keys=True))
    systems, tuning = run_systems(dataset, cfg, requested, args.reranker_dir)

    thresholds = load_thresholds(args.gate_config)
    gate: dict[str, Any] = {}
    # The reranker is gated too when it ran, so the report shows whether it could replace bm25_tuned.
    for name in (GATE_SYSTEM, "bm25_rerank", DEMO_SYSTEM):
        if name in systems and (name != "bm25_rerank" or systems[name].get("status") == "ok"):
            report = check_system(name, systems[name], thresholds)
            gate[name] = {"passed": report.passed, "text": format_report(report)}
            print(format_report(report))
    gate_passed = gate.get(GATE_SYSTEM, {}).get("passed", False)
    if GATE_SYSTEM not in systems:
        print(f"gate: {GATE_SYSTEM} was not run; failing closed")

    payload = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "name": "BEIR SciFact (public, test qrels)",
            "counts": dataset.counts,
            "archive_md5": digests.get("md5"),
            "archive_sha256": digests.get("sha256"),
        },
        "method": {
            "gain": "linear in qrel score",
            "retrieve_depth": runner.RETRIEVE_DEPTH,
            "warmup_queries": runner.WARMUP_QUERIES,
            "tune_split": "train qrels",
            "eval_split": "test qrels",
            "reranker_model": f"{MODEL_NAME} @ {MODEL_REVISION}",
        },
        "environment": environment(),
        "tuning": tuning,
        "systems": systems,
        "gate": gate,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.results_dir / "RESULTS.md").write_text(
        render_results_md(payload), encoding="utf-8"
    )
    if not args.no_readme:
        readme = args.readme.read_text(encoding="utf-8")
        args.readme.write_text(
            replace_readme_block(readme, render_readme_block(payload)), encoding="utf-8"
        )
    print(f"wrote {args.results_dir / 'results.json'} and RESULTS.md")
    return 0 if gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
