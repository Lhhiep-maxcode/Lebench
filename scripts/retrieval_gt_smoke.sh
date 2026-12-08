#!/usr/bin/env bash
# Smoke test of the retrieval ground-truth pipeline on the real corpora with few LLM calls.
# Usage:  PYTHON=python3 scripts/retrieval_gt_smoke.sh [work_dir]
# Cost: about 8 rewrite + 8 verify + 4 judge calls; each LLM stage also stops at --max-cost USD
# (needs RGT_LLM_PRICE_* in .env). bm25-run indexes the whole corpus: about 2-3 min and 14 GB RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
WORK=${1:-output/retrieval_gt_smoke}
CORPUS=${RGT_SHARED_CORPUS_DIR:-}
run() { echo "+ retrieval_gt $*" >&2; "$PY" -m retrieval_gt --work-dir "$WORK" "$@"; }

run show-config
run check-llm
# S0 does not use the LLM; reuse an existing article corpus when RGT_SHARED_CORPUS_DIR points to one.
if [[ -n "$CORPUS" && -f "$CORPUS/units.sqlite" ]]; then
  mkdir -p "$WORK/corpus"
  for f in units.sqlite law_index.json; do ln -sfn "$(realpath "$CORPUS/$f")" "$WORK/corpus/$f"; done
elif [[ ! -f "$WORK/corpus/units.sqlite" ]]; then
  run build-corpus --progress
fi
run mine --target 40 --max-judgments-per-file 300
run rewrite --limit 8 --max-cost 0.5
run verify --limit 8 --max-cost 0.5
run export --skip-corpus
run bm25-run --top-k 20
run judge-pool --depth 3 --max-queries 4 --limit 4 --max-cost 0.5
run export --skip-corpus
SPLIT=$("$PY" -c "import json,sys; s=json.load(open(sys.argv[1]))['by_split']; print('test' if s.get('test') else 'dev')" "$WORK/export/stats.json")
run evaluate --run "$WORK/runs/bm25.trec" --split "$SPLIT"
run audit-export --n 5 --split "$SPLIT"
echo "smoke test finished: $WORK" >&2
