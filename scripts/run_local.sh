#!/bin/bash
# Train + evaluate the experiment queue locally (Apple MPS / any single GPU), resumable.
#
#   bash scripts/run_local.sh                # whole queue, about 4-5 h on an M4 Pro
#   SEEDS="0" bash scripts/run_local.sh      # just the seed-0 pass (includes the MobileNetV2 redo)
#   CONFIGS="mbv3s_tsm_hflip mbv3s_noshift_hflip" FOLDS="0 1 2 3 4" SEEDS=0 BENCH=0 \
#       bash scripts/run_local.sh            # 5-fold cross-validation (data/splits/cv5.json)
#   then: python scripts/summarize.py mbv3s_tsm_hflip mbv3s_noshift_hflip
#
# Order puts the MobileNetV2 redo of the partner's SuperCloud run first (seed 0 = same config),
# then MobileNetV3-Small, then the per-frame-loss variants, each over SEEDS. A run whose
# checkpoint already exists is skipped, so the script can be stopped and restarted.
# Run names get _s<seed>_<TAG> so they never overwrite results/mbv2_tsm_val.json etc.
# Evaluation is on the val split, like scripts/supercloud.sh; test stays untouched.
set -eo pipefail
cd "$(dirname "$0")/.."

FRAMES=${FRAMES:-$HOME/data/thetis_frames}
SEEDS=${SEEDS:-"0 1 2"}
FOLDS=${FOLDS:--}       # "-" = the fixed train/val split; "0 1 2 3 4" = cross-validation folds
BENCH=${BENCH:-1}
TAG=${TAG:-mps}
WORKERS=${WORKERS:-8}
CONFIGS=${CONFIGS:-"mbv2_tsm mbv2_noshift mbv3s_tsm mbv3s_noshift mbv2_tsm_pf mbv3s_tsm_pf"}
PY=${PY:-.venv/bin/python}
mkdir -p logs

[ -f "$FRAMES/index.csv" ] || { echo "no $FRAMES/index.csv: run data/download_thetis.py and data/extract_frames.py"; exit 1; }
[ -f "$FRAMES/onsets.csv" ] || $PY data/onset.py --frames-root "$FRAMES"

for seed in $SEEDS; do
 for fold in $FOLDS; do
  for config in $CONFIGS; do
    if [ "$fold" = "-" ]; then name="${config}_s${seed}_${TAG}"; foldarg=(); else name="${config}_f${fold}_s${seed}_${TAG}"; foldarg=(--fold "$fold"); fi
    ckpt="checkpoints/$name/best.pt"
    if [ -f "$ckpt" ]; then echo "skip $name (checkpoint exists)"; continue; fi
    echo "=== $name  $(date '+%H:%M:%S')"
    $PY train.py --config "configs/$config.yaml" --frames-root "$FRAMES" --seed "$seed" --tag "$TAG" \
        "${foldarg[@]}" --workers "$WORKERS" 2>&1 | grep --line-buffered -v Warning | tee "logs/$name.log"
    $PY eval/classify.py --ckpt "$ckpt" --split val --frames-root "$FRAMES" --notes "$TAG" 2>&1 | grep --line-buffered -v Warning | tee -a "logs/$name.log"
    $PY eval/prefix.py --ckpt "$ckpt" --split val --frames-root "$FRAMES" --align onset 2>&1 | grep --line-buffered -v Warning | tee -a "logs/$name.log"
    $PY eval/errors.py --ckpt "$ckpt" --split val --frames-root "$FRAMES" 2>&1 | grep --line-buffered -v Warning >> "logs/$name.log"
  done
 done
done

[ "$BENCH" = "1" ] || exit 0
# streaming latency on CPU, 1 and 4 threads (weights do not affect timing)
for config in mbv2_noshift mbv2_tsm mbv3s_noshift mbv3s_tsm; do
  for threads in 1 4; do
    $PY bench/latency.py --config "configs/$config.yaml" --threads "$threads" --notes "$TAG" 2>&1 | grep --line-buffered -v Warning
  done
done
