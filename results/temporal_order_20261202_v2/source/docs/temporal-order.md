# Full-clip temporal-order evaluation

Run from the repository root using an environment with the repository requirements,
Pillow, pytest, pandas and matplotlib. On this host use
`.venv-resnet/Scripts/python.exe` in place of `python`.

```powershell
python -m pytest tests/test_temporal_order.py -q
python eval/temporal_order.py --checkpoints checkpoints --frames-root data/frames --device cuda --out results/temporal_order_NEW_TAG
python scripts/report_temporal_order.py --input results/temporal_order_NEW_TAG --out results/temporal_order_NEW_TAG/poster
python scripts/audit_temporal_order.py --input results/temporal_order_NEW_TAG
```

Both commands require new output directories and never overwrite completed runs.
Evaluation does not train, download weights, modify checkpoints, or append to existing
results/runs.csv. CPU evaluation is supported with `--device cpu`; `--workers 0`
avoids subprocess data loading. `--split val` uses the checkpoint's development fold;
default `test` uses the fixed held-out subjects. The poster script is specialized to
the present test cohort with one matched run per backbone/initialization; use the
raw aggregate CSVs for a larger study and retain fold/seed variability separately.

The evaluator inventories every `.pt` checkpoint under `--checkpoints`, recording
its SHA-256, saved configuration, selected epoch, classes and training commit. It
evaluates all complete pairs whose training/data/model configurations and training
commit match after removing run names, runtime frame-root, evaluation/benchmark
settings and shift mode. Duplicate candidates for a pair cause an error; place a
chosen documented training cohort in a separate checkpoint directory rather than
selecting by test performance. ImageNet and Kinetics configurations cannot match.
Model loading uses the saved state strictly, with pretrained downloads disabled.

Ten shuffle seeds default to 1729 through 1738. Each seed and clip ID determine an
independent nonidentity permutation via SHA-256 and NumPy PCG64; identical IDs in
matched models receive the same ordering. Permutations may coincide by chance,
and this does not make repeated observations independent clips. All T repeated
positions are evaluated. Each condition's metrics are computed independently, then
averaged across its permutations/positions, with individual metrics retained.

`predictions.csv` contains subject, clip, label, condition, replicate, prediction
and full consensus logits. `replicate_metrics.json` contains accuracy, macro-F1,
recall, confusion and flip rate for each replicate. `aggregate.csv` contains means,
normal-minus-perturbed differences and descriptive replicate SDs. `per_class.csv`
contains recall degradation. Source snapshots, hashes, split/label hashes, frame
index hash, environment versions and checkpoint inventory provide provenance.
Historical normal test metrics are used only for reproduction checks, never as
perturbed results. Saved metrics must match within 1e-6; no-shift logits must agree
at atol=rtol=2e-5, a float32 accumulation tolerance, with measured errors retained.

The first local evaluation stopped on a MobileNetV3-Small no-shift historical
macro-F1 discrepancy. `scripts/check_temporal_reproduction.py` records the two
near-tie clips and full-cohort TF32 diagnostics. Full float32 retains the same
accuracy but changes macro-F1 by +0.0010223; TF32 explains one prediction change,
while the other remains an unresolved historical runtime/decode difference.
The completed experiment uses `--reference-metric-tolerance 0.002` and a required
`--reference-note` documenting that investigation. This is a tolerance of 0.2
percentage points on accuracy/F1, not a relaxation of within-run order invariance.
The other three models reproduce exactly in full float32. The incomplete first
experiment is preserved under `results/temporal_order_20261202`; use the completed
`results/temporal_order_20261202_v2` for analysis. The reference note and tolerance
are recorded in provenance and each model's check file.

To reproduce the completed local evaluation into a new directory:

```powershell
python eval/temporal_order.py --out results/temporal_order_REPRO --device cuda --reference-metric-tolerance 0.002 --reference-note "Two MBV3 no-shift near-tie historical prediction differences; identical accuracy and +0.0010223 macro-F1. See reproduction diagnostics. Other models reproduce exactly."
python scripts/audit_temporal_order.py --input results/temporal_order_REPRO
python scripts/report_temporal_order.py --input results/temporal_order_REPRO --out results/temporal_order_REPRO/poster
```

The reviewed local deliverables are in
`results/temporal_order_20261202_v2/poster_final/`. `poster/` retains the first
layout draft. Both contain the same scientific results; the final figures use a
shared drop-axis scale and move legends away from uncertainty bars.

Local coverage on 2026-12-02: two matched ImageNet pairs (MobileNetV2 and
MobileNetV3-Small), each fold 0 / seed 0. The sole ResNet-18 checkpoint has no TSM
partner. No Kinetics-trained checkpoints are available locally. Cluster scripts
document `checkpoints/<config>_f<fold>_s<seed>/best.pt` as the trained checkpoint
location on ORCD/Supercloud; `docs/orcd.md` describes cluster access. Existing
historical metrics do not establish that those checkpoint files remain available.
No remote credentials or trained-weight download manifest was found or used.

The training commits were recorded as dirty, so saved configs establish recipe
matching but cannot recover the exact original uncommitted training source or
independently certify the original split files. Current split/label hashes are
preserved and normal saved confusion matrices are checked as additional evidence.
This limitation should accompany claims of matched training provenance.
