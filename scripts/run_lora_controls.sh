#!/usr/bin/env bash
# LoRA control experiment: B (random 981-record subset) vs C (the 981 records
# with 3+ vehicles), both trained from the same full-data baseline A with the
# same settings, then decoded greedily and compared with A.
#
# Run from the repository root on the GPU machine, after scripts/gpu_run.sh:
#   bash scripts/run_lora_controls.sh
# A defaults to the uniform seed-4705 model from runs/gpu. Finished stages are
# skipped on a rerun. Dev results come first; the test split is only scored
# with RUN_TEST=1.

set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH}
BASE=${BASE:-runs/gpu/train-uniform-s4705/model}
OUT=${OUT:-runs/lora-controls}
EVAL_BATCH=${EVAL_BATCH:-16}
GRAD_ACCUM=${GRAD_ACCUM:-2}   # 8 GB GPU
A_DEV=${A_DEV:-runs/gpu/eval/uniform-s4705-greedy}
A_TEST=${A_TEST:-runs/gpu/eval-test/uniform-s4705-greedy}

log() { echo "== $(date +%H:%M:%S)  $*"; }
[ -d "$BASE" ] || { echo "baseline model not found: $BASE"; exit 1; }
mkdir -p "$OUT"

for POOL in random targeted; do
    DIR="$OUT/lora-$POOL"
    if [ -f "$DIR/run.json" ]; then log "train $POOL: done, skipping"; continue; fi
    log "train $POOL"
    "$PY" scripts/train_lora.py --data data/processed --base-model "$BASE" --out "$DIR" \
        --pool "$POOL" --grad-accum "$GRAD_ACCUM" --seed 4705 2>&1 | tee "$DIR.log"
done

evaluate() {  # label model split
    local dir="$OUT/eval-$3/$1"
    if [ -f "$dir/summary.json" ]; then log "eval $1 ($3): done, skipping"; return; fi
    log "eval $1 ($3)"
    mkdir -p "$dir"
    "$PY" -m rarecrash.evaluate --data data/processed --model "$2" --out "$dir" \
        --split "$3" --decoding greedy --batch-size "$EVAL_BATCH" > "$dir.log" 2>&1 \
        || { tail -20 "$dir.log"; exit 1; }
}

SPLITS=dev
[ "${RUN_TEST:-0}" = 1 ] && SPLITS="dev test"
for SPLIT in $SPLITS; do
    for POOL in random targeted; do
        evaluate "lora-$POOL" "$OUT/lora-$POOL/model" "$SPLIT"
    done
    if [ "$SPLIT" = dev ]; then A=$A_DEV; else A=$A_TEST; fi
    [ -f "$A/predictions.jsonl" ] || evaluate baseline "$BASE" "$SPLIT"
    [ -f "$A/predictions.jsonl" ] || A="$OUT/eval-$SPLIT/baseline"
    log "compare ($SPLIT)"
    PYTHONPATH=. "$PY" scripts/compare_lora_controls.py --data data/processed \
        --out "$OUT/comparison_$SPLIT.md" \
        "A-baseline=$A/predictions.jsonl" \
        "B-random=$OUT/eval-$SPLIT/lora-random/predictions.jsonl" \
        "C-targeted=$OUT/eval-$SPLIT/lora-targeted/predictions.jsonl"
done
log "done"
