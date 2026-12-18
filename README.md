# rag-eval-gate

A small retrieval evaluation harness with a quality gate. It scores three retrieval systems on the public
BEIR SciFact test set and fails the check when a change makes the gated system worse.

One command (`python3 run_eval.py`) measures each retrieval system on the test queries (nDCG@10,
Recall@10, Recall@50, MRR@10, latency), writes `results/results.json` and `results/RESULTS.md`, and exits non-zero
when the gated system misses its thresholds. The same gate runs on every pull request in CI.

## Results

<!-- RESULTS:START -->
Test split: 300 queries, 5183 abstracts. Latency is wall-clock on one laptop CPU (Apple M2). Cost is $0 (local, no API calls).

| System | nDCG@10 | Recall@10 | Recall@50 | MRR@10 | p50 ms | p95 ms | Status |
|---|---|---|---|---|---|---|---|
| `bm25_baseline` | 0.6523 | 0.7757 | 0.8691 | 0.6184 | 7.84 | 15.42 | ok |
| `bm25_tuned` | 0.6697 | 0.7990 | 0.9013 | 0.6334 | 5.19 | 10.12 | ok |
| `bm25_rerank` | 0.6991 | 0.8239 | 0.9013 | 0.6652 | 1594.19 | 1957.12 | ok |
| `bm25_title_only` | 0.4134 | 0.5247 | 0.6479 | 0.3873 | 4.66 | 8.92 | ok |

Full detail, tuning grids and gate output: [results/RESULTS.md](results/RESULTS.md).
<!-- RESULTS:END -->

## What happens when a change fails the gate

The `eval-gate` check fails on the pull request and prints which metric missed which threshold. Once the
check is marked required in branch protection, the pull request cannot merge. The last passing version
stays on the main branch. The author then either fixes the regression, or changes a threshold in
`config/gate.yaml` in a reviewed pull request that states the reason.

A real case from this repo: the cross-encoder reranker (`bm25_rerank`) scores higher than `bm25_tuned` on
every quality metric, but its p95 latency on a laptop CPU is far above the latency ceiling, so the gate
fails it (see the gate output in [results/RESULTS.md](results/RESULTS.md)). Better ranking alone does not
make it the default; it would need a faster model, fewer candidates or a GPU first.

## How to reproduce

```bash
pip install -r requirements.txt
bash scripts/get_data.sh      # downloads SciFact and checks its md5
python3 run_eval.py           # measures the systems, writes results/, runs the gate
```

Other useful commands:

- `python3 -m pytest -q` runs the unit tests for the metrics, the gate and the fusion math.
- `python3 -m evalgate.gate --results results/results.json --system bm25_tuned` re-runs the gate alone.
- `python3 run_eval.py --systems bm25_baseline,bm25_tuned,bm25_title_only` skips the local reranker.

The reranker (`bm25_rerank`) needs the cross-encoder model files in `models/ms-marco-MiniLM-L6-v2/`. The
model is not downloaded by any script here. It runs locally only, and CI does not run it. Without the
files, the run reports `bm25_rerank` as not run and prints no numbers for it.

## Limits

- Retrieval only. There is no answer-generation, grounding or citation-support scoring yet.
- One public dataset (the SciFact test split). The numbers may not transfer to other corpora.
- Latency is wall-clock on one laptop CPU, after a warm-up of a few queries. CI runners are slower and
  noisier, so the latency threshold is deliberately loose.
- The thresholds were set from the measured `bm25_tuned` results on the test split, so they guard against
  regressions. They are not a held-out estimate of quality.
- Cost is $0. Every system runs on CPU with no API calls.
