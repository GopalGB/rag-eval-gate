"""BEIR SciFact loading: zip verification, safe extraction, corpus and qrels reading."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SCIFACT_DIR = "scifact"


@dataclass
class Dataset:
    doc_ids: list[str]
    titles: list[str]
    texts: list[str]
    queries: dict[str, str]
    qrels_train: dict[str, dict[str, float]]
    qrels_test: dict[str, dict[str, float]]
    counts: dict[str, int] = field(default_factory=dict)


def file_digests(path: Path) -> dict[str, str]:
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def extract_zip(
    zip_path: Path, data_dir: Path, expected_md5: str | None
) -> dict[str, str]:
    """Extract the archive into data_dir, refusing unsafe member paths."""
    digests = file_digests(zip_path)
    if expected_md5 and digests["md5"] != expected_md5:
        raise ValueError(
            f"zip md5 {digests['md5']} does not match expected {expected_md5}"
        )
    data_dir.mkdir(parents=True, exist_ok=True)
    root = data_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (data_dir / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"unsafe member path in archive: {member.filename}")
        archive.extractall(data_dir)
    return digests


def _read_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = float(
                row["score"]
            )
    return qrels


def load_dataset(data_dir: Path) -> Dataset:
    base = Path(data_dir) / SCIFACT_DIR
    doc_ids, titles, texts = [], [], []
    with (base / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            titles.append(row.get("title") or "")
            texts.append(row.get("text") or "")
    queries: dict[str, str] = {}
    with (base / "queries.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    qrels_train = _read_qrels(base / "qrels" / "train.tsv")
    qrels_test = _read_qrels(base / "qrels" / "test.tsv")
    counts = {
        "corpus_docs": len(doc_ids),
        "queries_total": len(queries),
        "train_queries_with_qrels": len(qrels_train),
        "test_queries_with_qrels": len(qrels_test),
        "test_qrel_rows": sum(len(v) for v in qrels_test.values()),
    }
    return Dataset(doc_ids, titles, texts, queries, qrels_train, qrels_test, counts)
