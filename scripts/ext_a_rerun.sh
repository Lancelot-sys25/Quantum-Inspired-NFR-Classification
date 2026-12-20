#!/usr/bin/env bash
# Re-run every Direction A configuration in one environment (CPU), with the review baselines.
# Usage: bash scripts/ext_a_rerun.sh nice|iso   (two independent streams)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
PY=${PY:-python}
OUT=reports/ext_a/rerun
FEW="tfidf_svm fisat_hybrid_tfidf emb_logreg emb_svm emb_logreg_iso iso_cosine_platt dm_k1_fisat dm_k1_iso dm_k3_iso dm_k5_iso dm_k3_data dm_k3_iso_closedform dm_k3_iso_projector dm_k3_data_projector"
ENC="st:sentence-transformers/all-mpnet-base-v2 mean:Qwen/Qwen3-Embedding-0.6B st:Qwen/Qwen3-Embedding-0.6B"
run() { echo "=== $(date) $*"; $PY scripts/ext_a_run.py --out $OUT "$@" 2>&1 | grep -vE "^(repeat|shots) " | tail -n 3; }
if [ "$1" = nice ]; then
  for e in $ENC; do
    run --dataset nice --protocol full --repeats 10 --folds 10 --encoder $e
    run --dataset promise_exp --protocol full --repeats 10 --folds 10 --encoder $e
  done
  run --dataset nice --protocol fewshot --shots 2 5 10 --repeats 10 --encoder st:sentence-transformers/all-mpnet-base-v2 --models $FEW setfit --setfit
  for e in mean:Qwen/Qwen3-Embedding-0.6B st:Qwen/Qwen3-Embedding-0.6B; do
    run --dataset nice --protocol fewshot --shots 2 5 10 --repeats 10 --encoder $e --models $FEW
  done
else
  # the tuned baselines (inner grid search per label) are omitted on the ISO corpus for compute reasons
  [ "${SKIP_FEW:-0}" = 1 ] || run --dataset iso25010_sub --protocol fewshot --shots 2 5 10 --repeats 10 --models $FEW
  run --dataset iso25010_sub --protocol full --repeats 3 --folds 10 --models $FEW emb_logreg emb_svm
  run --dataset iso25010_char --protocol full --repeats 3 --folds 10 --models $FEW
fi
echo "=== DONE $(date)"
