#!/usr/bin/env bash
# Download the public BEIR SciFact archive, verify its md5, and extract it into data/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MD5="5f7d1de60b170fc8027bb7898e2efca1"
DATA="$ROOT/data"

if [ -f "$DATA/scifact/corpus.jsonl" ]; then
  echo "dataset already present"
  exit 0
fi

mkdir -p "$DATA"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fsSL -o "$TMP/scifact.zip" "$URL"

if command -v md5sum >/dev/null 2>&1; then
  GOT="$(md5sum "$TMP/scifact.zip" | awk '{print $1}')"
else
  GOT="$(md5 -q "$TMP/scifact.zip")"
fi
if [ "$GOT" != "$MD5" ]; then
  echo "md5 mismatch: expected $MD5, got $GOT" >&2
  exit 1
fi

unzip -q -o "$TMP/scifact.zip" -d "$DATA"
echo "dataset ready in data/scifact"
