"""Local ONNX cross-encoder reranker (cross-encoder/ms-marco-MiniLM-L6-v2, int8, arm64).

Runs on CPU with no network access. Assets are verified by size and SHA-256 before
loading. Error messages name the files but never print a local path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_SEQUENCE = 256
ASSETS = {
    "model_qint8_arm64.onnx": (23200716, "3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7"),
    "tokenizer.json": (711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    "tokenizer_config.json": (1330, "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8"),
    "config.json": (794, "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc"),
}


class RerankerAssetsMissing(RuntimeError):
    """Model files are absent or do not match their pinned size or hash."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_assets(model_dir: Path) -> None:
    for name, (size, digest) in ASSETS.items():
        path = Path(model_dir) / name
        if not path.is_file():
            raise RerankerAssetsMissing(f"missing file: {name}")
        if path.stat().st_size != size:
            raise RerankerAssetsMissing(f"size mismatch: {name}")
        if _sha256(path) != digest:
            raise RerankerAssetsMissing(f"sha256 mismatch: {name}")


class CrossEncoder:
    def __init__(self, model_dir: Path) -> None:
        verify_assets(model_dir)
        # Imported here so the BM25 systems and the tests never need onnxruntime.
        import onnxruntime
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_SEQUENCE, strategy="longest_first")
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.tokenizer.enable_padding(pad_id=pad_id or 0, pad_token="[PAD]")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(Path(model_dir) / "model_qint8_arm64.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.input_names:
            raise RuntimeError("model does not expose input_ids and attention_mask")

    def score(self, query: str, passages: list[str], batch_size: int = 32) -> np.ndarray:
        scores: list[np.ndarray] = []
        for start in range(0, len(passages), batch_size):
            chunk = passages[start : start + batch_size]
            encodings = self.tokenizer.encode_batch([(query, p) for p in chunk])
            feed = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            logits = np.asarray(self.session.run(None, feed)[0], dtype=np.float64)
            values = logits.reshape(len(chunk), -1)[:, 0]
            if not np.all(np.isfinite(values)):
                raise ValueError("reranker produced a non-finite score")
            scores.append(values)
        return np.concatenate(scores) if scores else np.zeros(0)
