#!/bin/bash
# FINAL evaluation on the held-out test subjects. Run once, after the configs are frozen.
#
# Evaluates every cross-validation checkpoint of each config (checkpoints/<config>_f*/best.pt)
# on the 8 test subjects. None of those models saw a test subject in training or selection.
#
# Submit from the repo root on a login node:
#   sbatch scripts/test_eval.sh mbv2_tsm_hflip mbv2_noshift_hflip
# Then:
#   python scripts/summarize.py --split test mbv2_tsm_hflip mbv2_noshift_hflip
#
#SBATCH --job-name=test-eval
#SBATCH --gres=gpu:volta:1
#SBATCH -c 20
#SBATCH -o logs/%x-%j.out

if [ $# -lt 1 ]; then echo "usage: sbatch scripts/test_eval.sh <config> [<config> ...]"; exit 1; fi
VIDEOS=${THETIS_VIDEOS:-$HOME/data/thetis}
FRAMES=$TMPDIR/thetis_frames

source /etc/profile
module load ${ANACONDA_MODULE:-anaconda/Python-ML-2025a}
set -eo pipefail

for config in "$@"; do
    if ! ls checkpoints/${config}_f[0-9]*/best.pt > /dev/null 2>&1; then
        echo "no cross-validation checkpoints found for $config"; exit 1
    fi
done

python data/extract_frames.py --src "$VIDEOS" --out "$FRAMES" --workers 20

for config in "$@"; do
    for ckpt in checkpoints/${config}_f[0-9]*/best.pt; do
        python eval/classify.py --ckpt "$ckpt" --split test --frames-root "$FRAMES"
        python eval/prefix.py --ckpt "$ckpt" --split test --frames-root "$FRAMES"
    done
done
echo "test evaluation complete"
