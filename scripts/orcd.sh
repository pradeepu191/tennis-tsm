#!/bin/bash
# Train and evaluate one config on MIT ORCD (Engaging). Same arguments as scripts/supercloud.sh.
#
# Submit from the repo root on orcd-login.mit.edu (setup steps: docs/orcd.md):
#   mkdir -p logs
#   sbatch scripts/orcd.sh mbv2_tsm_k400 2          # cross-validation fold 2
#   sbatch scripts/orcd.sh mbv2_tsm_k400 2 1        # fold 2, seed 1
#   JOB_SCRIPT=scripts/orcd.sh scripts/submit_cv.sh mbv2_tsm_k400 mbv2_noshift_k400   # all 5 folds
#
# mit_normal_gpu allows 2 GPUs per user and 6 h per job; extra jobs wait in the queue.
# Frames are read from flash scratch (orcd-docs: scratch is for I/O-heavy jobs). After training,
# the checkpoint is scored on val (classify, prefix, errors) and on the test subjects (classify,
# prefix), the same evaluations as scripts/supercloud.sh and scripts/test_eval.sh.
#
#SBATCH --job-name=tsm
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

CONFIG=${1:?usage: sbatch scripts/orcd.sh <config name, e.g. mbv2_tsm_k400> [fold|-] [seed]}
FOLD=${2:--}
SEED=${3:--}
RUN=$CONFIG
EXTRA=()
if [ "$FOLD" != "-" ]; then RUN=${RUN}_f$FOLD; EXTRA+=(--fold "$FOLD"); fi
if [ "$SEED" != "-" ]; then RUN=${RUN}_s$SEED; EXTRA+=(--seed "$SEED"); fi
FRAMES=${FRAMES:-$HOME/orcd/scratch/thetis_frames}
VENV=${VENV:-$HOME/orcd/scratch/tsm-venv}

module load miniforge
source "$VENV/bin/activate"
set -eo pipefail

python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
[ -f "$FRAMES/index.csv" ] || { echo "no $FRAMES/index.csv: copy the frames first (docs/orcd.md)"; exit 1; }

python train.py --config "configs/$CONFIG.yaml" --frames-root "$FRAMES" --workers 14 "${EXTRA[@]}"

for script in classify prefix errors; do
    python "eval/$script.py" --ckpt "checkpoints/$RUN/best.pt" --split val --frames-root "$FRAMES"
done
for script in classify prefix; do
    python "eval/$script.py" --ckpt "checkpoints/$RUN/best.pt" --split test --frames-root "$FRAMES"
done
