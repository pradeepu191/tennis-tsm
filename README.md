# tennis-tsm

Efficient real-time tennis stroke recognition with online (causal) Temporal Shift Modules.
MIT 6.5940 Project 1: Efficient Video Understanding.

Team: Carlos Sanchez, Collin Lung, Deepu Pradeep, Denley Kofoed

## Question

How accurately, how early, and at what computational cost can a lightweight streaming model recognize a tennis stroke?

## Layout

```
configs/     one YAML per experiment, all inherit from base.yaml
data/        label map, subject-disjoint splits, download + frame extraction
models/      backbones, causal temporal shift, streaming feature cache
train.py     fine-tuning entry point
eval/        classification metrics, prefix (early recognition) eval
bench/       latency, FPS, peak memory
demo/        recorded-video / webcam demo
results/     one row per run in runs.csv, plots regenerate from it
```

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/download_thetis.py --out /path/to/thetis      # videos stay out of git
python data/extract_frames.py --src /path/to/thetis --out /path/to/frames
```

Set `data.frames_root` in `configs/base.yaml` or pass `--frames-root`.

## Running

```
python train.py --config configs/mbv2_tsm.yaml
python eval/classify.py --config configs/mbv2_tsm.yaml --ckpt path/to/best.pt
python eval/prefix.py   --config configs/mbv2_tsm.yaml --ckpt path/to/best.pt
python bench/latency.py --config configs/mbv2_tsm.yaml
```

Early recognition from the swing onset instead of the clip start (heuristic, spot-check it):

```
python data/onset.py --frames-root /path/to/frames                          # writes onsets.csv
python data/onset.py --frames-root /path/to/frames --montage onsets.jpg     # visual spot-check
python eval/prefix.py --ckpt path/to/best.pt --align onset                  # + earliness json
```

Seeds and local runs: `train.py --seed N --tag mps` names the run `<config>_s<N>_mps` so it never
overwrites another run's results. `bash scripts/run_local.sh` trains and evaluates the whole queue
(resumable), then benchmarks. Demo on a recorded video:
`python demo/run_video.py --ckpt path/to/best.pt --video clip.mp4`.

## Rules that keep comparisons valid

1. Never edit `data/splits/subjects.json` or `data/label_map.yaml` without telling everyone. Every result depends on them.
2. A shift vs. no-shift pair must differ only in `model.shift`. Change anything else in `base.yaml` so both inherit it.
3. Every reported number gets a row in `results/runs.csv` with the config name and git commit.
4. No videos, frames, checkpoints, or recorded footage in git. Real-camera clips stay local (see proposal, Privacy).

## Experiment matrix

| Config | Backbone | Shift |
|---|---|---|
| mbv2_noshift | MobileNetV2 | none |
| mbv2_tsm | MobileNetV2 | causal, 1/8 |
| mbv3s_noshift | MobileNetV3-Small | none |
| mbv3s_tsm | MobileNetV3-Small | causal, 1/8 |

`*_pf` configs are the same models trained with `train.loss: per_frame` (cross-entropy on the
running causal prediction at every frame, for early recognition). Every new key defaults to the
original behaviour, so the four configs above are unchanged.

Ablations (frame count 8 vs 16, shift fraction) are overrides on `mbv2_tsm`.
Stretch: ResNet-18 reference, INT8 quantization, continuous-stream detection.

## Attribution

The temporal shift idea and online MobileNetV2 design follow
[mit-han-lab/temporal-shift-module](https://github.com/mit-han-lab/temporal-shift-module) (Lin et al., ICCV 2019).
If code is copied from that repo, keep its license header in the file.
Dataset: [THETIS](https://github.com/THETIS-dataset/dataset).
