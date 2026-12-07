# tennis-tsm

Efficient tennis stroke recognition with causal Temporal Shift Modules (TSM).
MIT 6.5940 Project 1: Efficient Video Understanding.

**Team:** Carlos Sanchez, Collin Lung, Deepu Pradeep, Denley Kofoed.

We compare MobileNetV2 and MobileNetV3-Small with and without temporal shifts:
how accurately, how early, and at what computational cost can a lightweight
streaming model recognize forehand, backhand, serve, volley, and smash?

## One-command reproduction

Prerequisites: Git and Python with `venv` and `pip` (model tests used Python 3.13;
saved-result generation was also verified with Python 3.15). Python 3.13 is the
recommended interpreter for the full workflow. The wrapper creates `.venv-reproduce` and installs the dependencies
for the selected mode.

```bash
git clone https://github.com/pradeepu191/tennis-tsm.git
cd tennis-tsm
bash scripts/reproduce.sh saved
```

**Saved results:** regenerates CSV tables, accuracy and streaming-prefix figures,
paired comparisons, and an input-hash manifest from the committed results.
No dataset, trained weights, GPU, or training run is needed. Open
`results/reproduced/saved/report/README.md` for the generated tables.

**Train and evaluate from data:**

```bash
bash scripts/reproduce.sh full
```

This downloads THETIS RGB videos, extracts frames, trains the four primary
configs over five folds and three seeds, evaluates validation and held-out test
subjects, benchmarks CPU inference, and generates tables and figures. This is
**60 training runs of 25 epochs**, plus evaluation; use a GPU for practical
turnaround. RGB videos are about 3.5 GB; frames and checkpoints need additional
space. Internet is needed for dependencies, data and ImageNet initialization.
CUDA/MPS is selected automatically when available; CPU is supported.

New results use the `repro` tag, separate from historical untagged results.
Completed stages resume on rerun. Training interrupted mid-run restarts that run:
`best.pt` is not an optimizer-resume checkpoint and does not prove training finished.

Preview without installations, downloads, or training:

```bash
bash scripts/reproduce.sh full --dry-run
```

To use an existing environment, prefix commands with
`REPRO_PYTHON=.venv/bin/python`. See [the reproduction guide](docs/reproducibility.md)
for subsets, ablations, data paths, outputs, resumption and limitations.

## Saved results and their scope

These summarize existing evaluations; new training is not guaranteed to produce
identical floating-point values.

| Evaluation | Model | Runs | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| Validation CV | MobileNetV2 + TSM, hflip | 15 | 72.79% | 70.10% |
| Validation CV | MobileNetV2, no shift, hflip | 15 | 70.38% | 67.11% |
| Held-out test | MobileNetV2 + TSM, hflip | 15 | 70.69% | 65.75% |
| Held-out test | MobileNetV2, no shift, hflip | 15 | 67.27% | 62.09% |
| Validation CV | MobileNetV3-Small + TSM, untagged | 5 | 63.57% | 58.70% |
| Validation CV | MobileNetV3-Small, no shift, untagged | 5 | 65.65% | 60.88% |

V2 averages use five folds × three seeds. Untagged V3 CV uses five folds × one
seed. MPS runs remain separate cohorts. Held-out models share the same eight
test subjects: their spread measures training variation, not independent
test-set uncertainty. Average seeds within folds for paired validation comparisons.

Separate [recovered four-model held-out results](results/recovered_heldout_20261202/README.md)
contain one fold/seed per model and retain provenance caveats. They are not
combined with the 15-run V2 averages. Broad V3 held-out CV is absent. Separate
[custom-recording evaluations](results/external_tennis/custom_20261202/README.md)
and [full-FP32 corrections](results/external_tennis/diagnosis_20261202/README.md)
are available. Full mode runs a new balanced study including V3 test
evaluations; it does not imply these already exist in the historical results.

## Demo and checkpoints

**[Watch the 57-second demo](https://github.com/pradeepu191/tennis-tsm/releases/tag/demo-v1).**
The video compares four trained models on ten recorded clips, with the recorded
stroke shown separately from each prediction. It includes both correct and
incorrect predictions and is a recorded-clip replay, not a live-camera benchmark.

`demo/run_video.py` supports recorded videos and a webcam, displaying class
probabilities and inference latency. See [demo setup and poster rehearsal](demo/README.md).

The four trained MobileNet checkpoints are available in
[`mobilenet_checkpoints.zip`](exports/custom_20261202/mobilenet_checkpoints.zip).
The demo guide explains extraction, checkpoint hashes and how to regenerate the
comparison with `python demo/create_comparison.py`. Regeneration requires the
local original recordings and frozen prepared dataset; watching the release
video does not require Python or checkpoints.

```bash
# After installing requirements.txt and obtaining trained weights:
python demo/run_video.py --ckpt checkpoints/demo/best.pt --video clip.mp4 --check-only
python demo/run_video.py --ckpt checkpoints/demo/best.pt --webcam 0
```

Preflight checks decoding and inference; it does not establish accuracy or replace
live rehearsal. The five-class classifier has no background/no-stroke class,
so idle camera footage also receives a stroke label. Start with trimmed strokes.

## Repository map

| Path | Purpose |
|---|---|
| `configs/` | Defaults, primary models and ablations |
| `data/` | Labels, subject splits, download and frame extraction |
| `models/` | Backbones, causal shift and streaming feature caches |
| `train.py` | Training and best-validation checkpoint selection |
| `eval/` | Classification, prefixes, errors and external evaluation |
| `bench/` | CPU latency, throughput, memory, parameters and MACs |
| `scripts/reproduce.sh` | Setup and one-command reproduction |
| `demo/` | Recorded-video/webcam demo and rehearsal instructions |
| `results/` | Saved evaluations, benchmarks and recovered results |
| `tests/` | Model, data, evaluation, reproduction and demo checks |

## Protocol and development

- Keep the subject splits and label map fixed. Test subjects are excluded from
  every training/validation fold.
- Within a shift/no-shift pair, match the remaining configuration. See
  [the config matrix](configs/README.md); historical names sometimes predate
  current flip-augmentation defaults.
- Best checkpoint selection uses validation macro-F1. Test scores must not guide
  hyperparameter selection.
- Streaming prefix fractions refer to sampled frames in trimmed clips, including
  setup/follow-through; they are not exact fractions of the swing.
- Videos, personal recordings and weights stay outside Git.
  [External recordings](docs/external-evaluation.md) use a separate protocol.

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Saved-result generation and synthetic-weight demo execution can be tested without
training. Full-training reproduction and trained-model live rehearsal must be
verified separately. Cluster instructions: [ORCD](docs/orcd.md).

## License and attribution

Project code uses the [MIT License](LICENSE). Dataset, pretrained weights and
third-party dependencies retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).

Temporal shift and online MobileNetV2 design follow
[Lin et al., TSM: Temporal Shift Module for Efficient Video Understanding (ICCV 2019)](https://github.com/mit-han-lab/temporal-shift-module).
Dataset: [THETIS](https://github.com/THETIS-dataset/dataset).
