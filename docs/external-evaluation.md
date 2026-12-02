# External tennis evaluation

This is a supplementary generalization benchmark: 25 clips from one unseen player
and indoor recording setup, with five clips each of forehand, backhand, serve,
volley, and smash. The source name `overhead` maps to the repository class `smash`.
Do not use these clips to train models, choose checkpoints, or tune preprocessing.
One correct clip changes accuracy by four percentage points; treat small differences cautiously.

## Current local state

- The remaining 25 MP4s were fully decoded and prepared into 2,526 JPEG frames.
- Removed clips: `forehand_06`, `backhand_06`, `volley_06`.
- Prepared dataset in this checkout: `recordings/recordings/external_tennis/prepared_25/`
  (the imported archive contains an extra `recordings/` directory).
- `manifest.csv` / `manifest.json` are the active 25-clip inventory. The original
  export manifests are preserved as historical records and still contain 28 entries.
- `contact_sheet.jpg` shows first/middle/last frames for all 25 clips.
- `preparation.json` records counts, source hashes, frame hashes, and preprocessing.
- Footage and prepared frames remain local and Git-ignored under `recordings/`.
- The 2026-12-02 evaluation uses all five available trained checkpoints: the four
  flip-trained MobileNet variants and ResNet-18 no-shift, all fold 0 / seed 0.
  See [the custom-data report](../results/external_tennis/custom_20261202/README.md)
  for measured results, THETIS comparisons, prediction files, and limitations.
  Synthetic test weights are only for software tests.

## Preprocessing and evaluation protocol

The follow-up [TSM diagnosis](../results/external_tennis/diagnosis_20261202/README.md)
found TF32-sensitive V3 predictions. The evaluator now defaults to full FP32 and
records cuDNN/matmul TF32 flags; `--allow-tf32` explicitly opts into reduced
precision. The original custom report used inherited GPU precision settings and
is retained as historical evidence. Full-FP32 MobileNet scores and preprocessing
sensitivity checks are documented in the diagnosis; original prefix curves were
not recomputed in that investigation.

The portrait videos are fitted into 256 × 256 squares with black side padding,
preserving the entire recorded image and aspect ratio. The model's existing
evaluation transform then resizes to its configured resolution and applies its
usual ImageNet normalization. All decoded source frames are retained; there is
no new temporal interpolation or FPS conversion. Padding cannot restore a racket
or body part already outside the original camera frame.

No random flips or crops occur at evaluation. The primary benchmark uses original
orientation. Optional `--mirror` results are a separate sensitivity analysis on
the same 25 clips, not 25 additional observations. Do not select whichever
orientation produces the higher score. If a checkpoint explicitly enables
handedness canonicalization, supply the recorded player's `--handedness L` or `R`;
the evaluator follows that checkpoint's policy.

The external subject uses a separate split with ID 1001. Shared THETIS splits and
class mappings remain unchanged. Checkpoints use their saved frame count and
model architecture, with inference weights loaded directly (no pretrained download).

Report full-clip accuracy, macro-F1, per-class recall, the confusion matrix, and
per-clip predictions. Stream and resampled-prefix curves are evaluated every 5%
of observed clip duration, not physical swing duration. Stream predictions only
use full-clip sampled frames before the actual time cutoff; before the first
sample is available, the model abstains and that clip counts as incorrect.
`coverage` records the fraction with a prediction. This is stricter than the
existing THETIS prefix script's at-least-one-frame convention. Early stream
curves are therefore not directly identical protocols.

This uses uniform sampling from already trimmed clips with known duration; it
does not evaluate action detection in an untrimmed live stream. Resample mode
uses the model's full frame budget inside each prefix and has a different
temporal sampling rate. The optional earliness statistic is the first grid point
with full prediction coverage and at least 90% of full-clip accuracy; it need not
remain above that threshold at later points.

## Commands

Run from the repository root. A Python 3.13 `.venv` is installed locally.
For another machine, install `requirements.txt`, Pillow, and FFmpeg (including ffprobe).

Preparation has already been run. To create a new version after changing clips:

```bash
.venv/bin/python data/prepare_external.py \
  --out recordings/external_tennis/prepared_25_v2
```

Existing output directories are refused to protect the frozen dataset. Deleted
manifest entries are excluded; unexpected unlabeled MP4s or unequal class counts
stop preparation. Original videos and export manifests are not rewritten.

Obtain the team's selected `best.pt` checkpoints. Prefer matched training folds
and seeds for each TSM/no-shift pair, without selecting on external accuracy:

| Backbone | TSM | No shift |
|---|---|---|
| MobileNetV2 | `mbv2_tsm_hflip` | `mbv2_noshift_hflip` |
| MobileNetV3-Small | `mbv3s_tsm` or `mbv3s_tsm_hflip` | `mbv3s_noshift` or `mbv3s_noshift_hflip` |

For V3, verify `train.hflip` in the saved checkpoint: older fixed-split runs with
the shorter names were trained without flips. The evaluator checks this setting
when reporting whether the core comparison is complete. The new Kinetics models,
16-frame models, and shift-fraction variants are additional experiments.

Example with one checkpoint per model (replace paths with actual files):

```bash
.venv/bin/python eval/external.py --device auto --checkpoints \
  checkpoints/mbv2_tsm_hflip_f0/best.pt \
  checkpoints/mbv2_noshift_hflip_f0/best.pt \
  checkpoints/mbv3s_tsm_f0/best.pt \
  checkpoints/mbv3s_noshift_f0/best.pt
```

For the imported folder layout in this checkout, also pass
`--data-root recordings/recordings/external_tennis/prepared_25`.

Pass multiple folds/seeds in the same command to evaluate all of them. `auto`
selects CUDA, then MPS, then CPU. The script is tested on CPU; MPS was unavailable
inside the agent's execution sandbox during preparation.

Each invocation creates a new directory under `results/external_tennis/` with
per-checkpoint metrics, prediction CSVs, prefix CSVs, confusion plots, a comparison
plot, and a summary CSV. The summary reports mean and population standard deviation
over the supplied checkpoints, not an ensemble or a confidence interval over
independent subjects. Compare matched fold/seed sets. Each real checkpoint evaluation
also appends a row to `results/runs.csv`. Results include checkpoint, dataset, and
evaluation-code hashes for provenance even while code is uncommitted.

```bash
.venv/bin/python -m pytest tests/ -q
```
