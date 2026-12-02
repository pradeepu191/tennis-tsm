#!/bin/bash
# Submit 5-fold cross-validation for one or more configs. Run from the repo root on a login node.
#   scripts/submit_cv.sh mbv2_tsm_hflip mbv2_noshift_hflip
#   SEEDS="0 1 2" scripts/submit_cv.sh mbv2_tsm_hflip        # several seeds per fold
#   JOB_SCRIPT=scripts/orcd.sh scripts/submit_cv.sh ...     # on ORCD instead of SuperCloud
# Then, when squeue is empty:  python scripts/summarize.py mbv2_tsm_hflip mbv2_noshift_hflip
mkdir -p logs
for config in "$@"; do
    if [ ! -f "configs/$config.yaml" ]; then echo "no such config: configs/$config.yaml"; exit 1; fi
done
for config in "$@"; do
    for fold in 0 1 2 3 4; do
        for seed in ${SEEDS:--}; do
            sbatch --job-name="$config-f$fold" "${JOB_SCRIPT:-scripts/supercloud.sh}" "$config" "$fold" "$seed"
        done
    done
done
