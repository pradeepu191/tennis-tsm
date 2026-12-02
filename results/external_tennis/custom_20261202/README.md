# Custom tennis evaluation — 2026-12-02

**Precision follow-up:** these original scores used inherited CUDA TF32 settings.
Full FP32 changes V3 no-shift from 52% to 48% and V3 TSM from 40% to 36%, while
V2 scores are unchanged. See the [TSM diagnosis](../diagnosis_20261202/README.md)
for numerical checks and preprocessing sensitivity. Original results are preserved.

Evaluated all five available trained checkpoints on 25 unseen clips (five per class), using fold 0 / seed 0 weights selected before this evaluation. No training, checkpoint selection, mirroring, or preprocessing tuning used these recordings. ResNet-18 TSM and other historical configurations have no local trained checkpoints.

All 25 original MP4 hashes matched the frozen manifest and all 2,526 frames decoded successfully. The evaluator verified every prepared frame hash. First/middle/last contact-sheet frames were visually inspected. Portrait footage retains its aspect ratio with black square padding; the model uses its saved 8-frame, 224-pixel settings.

| Model | Correct | Custom accuracy | Custom macro-F1 | THETIS test accuracy | THETIS test macro-F1 | Accuracy change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| mbv2_noshift_hflip | 11/25 | 44.00% | 0.3500 | 67.01% | 0.5785 | -23.01 |
| mbv2_tsm_hflip | 5/25 | 20.00% | 0.0690 | 69.10% | 0.6308 | -49.10 |
| mbv3s_noshift_hflip | 13/25 | 52.00% | 0.4152 | 60.07% | 0.5576 | -8.07 |
| mbv3s_tsm_hflip | 10/25 | 40.00% | 0.2844 | 58.68% | 0.5371 | -18.68 |
| resnet18_noshift_hflip | 7/25 | 28.00% | 0.1943 | 66.67% | 0.6101 | -38.67 |

THETIS reference scores are existing 288-clip held-out results, not rerun here. Checkpoint SHA-256 values match those references. These are single-run comparisons, not cross-validation averages. Historical training commits were marked dirty; the recovered V3 no-shift reference retains its documented small historical macro-F1 discrepancy.

## Per-class recall

| Model | Forehand | Backhand | Serve | Volley | Smash |
|---|---:|---:|---:|---:|---:|
| mbv2_noshift_hflip | 0% | 20% | 100% | 100% | 0% |
| mbv2_tsm_hflip | 0% | 0% | 0% | 100% | 0% |
| mbv3s_noshift_hflip | 0% | 100% | 100% | 60% | 0% |
| mbv3s_tsm_hflip | 0% | 20% | 100% | 80% | 0% |
| resnet18_noshift_hflip | 0% | 0% | 100% | 40% | 0% |

## Interpretation and artifacts

This is one player in one indoor setup, with air swings and a background/framing unlike THETIS. Each correct clip changes accuracy by 4 percentage points and each class recall by 20 points. Results measure this small domain shift; they do not establish performance across new players or real matches.

Each `run_*` directory contains full metrics, confusion counts/plot, all 25 predictions, and stream/resampled-prefix curves at 5% intervals. Stream predictions abstain until a sampled frame is available; this differs from the historical THETIS at-least-one-frame convention. Prefix fractions refer to trimmed clip duration, not swing duration. The 90%-of-final earliness statistic is a first crossing, not sustained accuracy. No new latency benchmark was run.

![Custom comparison](report.png)

Reproduce from the repository root in PowerShell:

```powershell
$weights = @(Get-ChildItem checkpoints -Recurse -Filter best.pt | Sort-Object FullName | ForEach-Object { $_.FullName })
.venv-resnet/Scripts/python.exe eval/external.py --data-root recordings/recordings/external_tennis/prepared_25 --checkpoints @weights --out results/external_tennis/custom_rerun --device auto
```
