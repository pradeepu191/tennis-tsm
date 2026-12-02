# Running on MIT ORCD (Engaging)

Kinetics-pretrained fine-tuning (`mbv2_tsm_k400` vs `mbv2_noshift_k400`) on 5 cross-validation
folds. Facts below are from orcd-docs.mit.edu (checked 2026-12-01); `<kerb>` is your Kerberos name.

## One-time setup

1. **Account and Duo.** Log in once at https://orcd-ood.mit.edu (creates the account; can take up to
   an hour). SSH needs your Kerberos password and Duo: `ssh <kerb>@orcd-login.mit.edu`.

2. **Copy the frames** (from your laptop). 145k small JPEGs move faster as one file:
   ```
   tar -C ~/data -cf /tmp/thetis_frames.tar thetis_frames
   rsync --partial --progress /tmp/thetis_frames.tar <kerb>@orcd-login.mit.edu:orcd/scratch/
   ```
   Then on ORCD: `tar -C ~/orcd/scratch -xf ~/orcd/scratch/thetis_frames.tar && rm ~/orcd/scratch/thetis_frames.tar`.
   Scratch (`~/orcd/scratch`, 1 TB, flash) is the documented place for I/O-heavy jobs; it is not
   backed up and is purged after 6 months without a login.

3. **Code.** `git clone -b cj-dev https://github.com/pradeepu191/tennis-tsm.git ~/tennis-tsm`

4. **Python.** Install on the login node (compute-node internet access is not documented):
   ```
   module load miniforge
   python -m venv ~/orcd/scratch/tsm-venv
   source ~/orcd/scratch/tsm-venv/bin/activate
   pip install -r ~/tennis-tsm/requirements.txt
   ```

5. **Kinetics checkpoint** (official TSM MobileNetV2, 69.5% on Kinetics-400; 11 MB), on the login node:
   ```
   mkdir -p ~/data/pretrained && cd ~/data/pretrained
   wget https://hanlab18.mit.edu/projects/tsm/models/TSM_kinetics_RGB_mobilenetv2_shift8_blockres_avg_segment8_e100_dense.pth
   ```

## Run

From `~/tennis-tsm` on the login node:
```
mkdir -p logs
sbatch scripts/orcd.sh mbv2_tsm_k400 0          # one job first; check logs/tsm-<jobid>.out
JOB_SCRIPT=scripts/orcd.sh scripts/submit_cv.sh mbv2_tsm_k400 mbv2_noshift_k400    # 10 jobs
squeue --me
```
Each job trains (about 10-15 min on an L40S), then scores val and test. `mit_normal_gpu` runs at
most 2 GPUs per user, so 10 jobs finish in roughly 1-1.5 h. `SEEDS="0 1 2"` gives 30 jobs, matching
the 3 seeds of the main `mbv2_*_hflip` runs.

## Results

```
python scripts/summarize.py mbv2_tsm_k400 mbv2_noshift_k400                 # val, paired by fold
python scripts/summarize.py --split test mbv2_tsm_k400 mbv2_noshift_k400
python scripts/summarize.py mbv2_tsm_k400 mbv2_tsm_hflip                    # Kinetics vs ImageNet start
```
`mbv2_{tsm,noshift}_k400_base` use the same Kinetics start with our normal recipe (as `mbv2_tsm_hflip`);
they beat the TSM-repo recipe above. All four were run with `SEEDS="- 1 2"` (15 jobs each).
Bring results home with `rsync -av <kerb>@orcd-login.mit.edu:tennis-tsm/results/ results/`, or commit
them on ORCD and push.

## Recipe (from the TSM repo, mit-han-lab/temporal-shift-module)

- Start: `TSM_kinetics_..._mobilenetv2_..._dense.pth` loaded into torchvision MobileNetV2
  (`models/build.py: load_tsm_kinetics`); the 400-class head is dropped, as `main.py --tune_from` does.
  No TSN (no-shift) MobileNetV2 Kinetics checkpoint exists, so the baseline starts from the same weights
  with the shift off.
- Partial BN (`ops/models.py TSN.train`, on by default): every BatchNorm after the first is frozen.
- Dropout 0.8 and lr 0.001 at batch 64, from the README's Kinetics -> UCF101 fine-tune; lr is linearly
  scaled to our batch of 8 (0.000125). The schedule stays our cosine; the repo's gradient clipping
  (`--gd 20`) is not used.
- The checkpoint's shift is bidirectional (offline); fine-tuning adapts it to our causal shift.
