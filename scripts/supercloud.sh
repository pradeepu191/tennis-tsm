#!/bin/bash
# Train and evaluate one config on MIT SuperCloud.
#
# Submit from the repo root on a login node:
#   mkdir -p logs
#   sbatch scripts/supercloud.sh mbv2_tsm            # the fixed train/val split
#   sbatch scripts/supercloud.sh mbv2_tsm 2          # cross-validation fold 2
#   sbatch scripts/supercloud.sh mbv2_tsm 2 1        # fold 2, seed 1
#   sbatch scripts/supercloud.sh mbv2_tsm - 1        # fixed split, seed 1
#
# The THETIS videos live in ~/data/thetis (1,980 files of about 2 MB, fine for the shared
# filesystem). Frames are 170k small JPEGs, which the shared filesystem handles badly, so each
# job decodes them onto the node's local disk ($TMPDIR, deleted when the job ends).
#
#SBATCH --job-name=tsm
#SBATCH --gres=gpu:volta:1
#SBATCH -c 20
#SBATCH -o logs/%x-%j.out

CONFIG=${1:?usage: sbatch scripts/supercloud.sh <config name, e.g. mbv2_tsm> [fold|-] [seed]}
FOLD=${2:--}
SEED=${3:--}
RUN=$CONFIG
EXTRA=()
if [ "$FOLD" != "-" ]; then RUN=${RUN}_f$FOLD; EXTRA+=(--fold "$FOLD"); fi
if [ "$SEED" != "-" ]; then RUN=${RUN}_s$SEED; EXTRA+=(--seed "$SEED"); fi
VIDEOS=${THETIS_VIDEOS:-$HOME/data/thetis}
FRAMES=$TMPDIR/thetis_frames

source /etc/profile
module load ${ANACONDA_MODULE:-anaconda/Python-ML-2025a}
set -eo pipefail

python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

python data/extract_frames.py --src "$VIDEOS" --out "$FRAMES" --workers 20
python train.py --config "configs/$CONFIG.yaml" --frames-root "$FRAMES" --workers 16 "${EXTRA[@]}"

python data/onset.py --frames-root "$FRAMES" --workers 20   # swing onsets for prefix --align onset
python eval/classify.py --ckpt "checkpoints/$RUN/best.pt" --split val --frames-root "$FRAMES"
python eval/prefix.py --ckpt "checkpoints/$RUN/best.pt" --split val --frames-root "$FRAMES" --align onset
python eval/errors.py --ckpt "checkpoints/$RUN/best.pt" --split val --frames-root "$FRAMES"
