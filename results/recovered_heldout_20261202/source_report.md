# Temporal-order evaluation

Evaluation only: four existing ImageNet checkpoints; MobileNetV2 and MobileNetV3-Small, each fold 0 / seed 0. All available exactly matched pairs were included without test-based selection. ResNet-18 has only no-shift weights; no Kinetics weights are present. This is not the five-fold, three-seed study.

## Protocol and checks

288 test clips from eight held-out subjects, eight uniformly sampled frames, 224-square center crop and ImageNet normalization. Perturbations follow deterministic preprocessing, retain labels, and use the same clip-ID/SHA-256-derived permutations for both models. Seeds 1729–1738 reject identity permutations. Every repeated-frame position is evaluated separately. Metrics are averaged across replicates; logits/predictions are never ensembled. Full-clip mode resets every temporal cache on every call; inference mode and fixed batch normalization are used.

Historical-reference metric tolerance: 0.002. Justification: MBV3 no-shift: accuracy identical; macro-F1 differs by 0.0010223 from two near-tie clips (margins 0.00475 and 0.00211). TF32 explains one flip, remaining historical runtime/decode difference unresolved. Diagnostic preserved in temporal_order_20261202. Full FP32 retained for all interventions; other models reproduce exactly.. No-shift order and repeated-versus-single logits must satisfy atol=rtol=2e-5. Batch isolation and exact repeated-call determinism are checked. Detailed measured errors and historical confusion differences are in each model checks.json. Unit tests independently cover permutation determinism, no-shift consensus, single-frame equivalence, poisoned-cache isolation, and matching rules.

## Results

| Model | Condition | Accuracy % | Macro-F1 % | Accuracy drop pp | F1 drop pp | Flips % |
|---|---|---:|---:|---:|---:|---:|
| V2 no shift | normal | 67.01 | 57.85 | 0.00 | 0.00 | 0.00 |
| V2 no shift | reversed | 67.01 | 57.85 | 0.00 | 0.00 | 0.00 |
| V2 no shift | shuffled | 67.01 | 57.85 | -0.00 | 0.00 | 0.00 |
| V2 no shift | repeated | 41.88 | 36.88 | 25.13 | 20.97 | 44.40 |
| V2 TSM | normal | 69.10 | 63.08 | 0.00 | 0.00 | 0.00 |
| V2 TSM | reversed | 62.85 | 57.12 | 6.25 | 5.95 | 10.07 |
| V2 TSM | shuffled | 63.68 | 56.40 | 5.42 | 6.67 | 13.75 |
| V2 TSM | repeated | 41.84 | 38.44 | 27.26 | 24.63 | 52.47 |
| V3-Small no shift | normal | 60.07 | 55.76 | 0.00 | 0.00 | 0.00 |
| V3-Small no shift | reversed | 60.07 | 55.76 | 0.00 | 0.00 | 0.00 |
| V3-Small no shift | shuffled | 60.07 | 55.76 | 0.00 | -0.00 | 0.00 |
| V3-Small no shift | repeated | 42.27 | 36.87 | 17.80 | 18.89 | 43.27 |
| V3-Small TSM | normal | 58.68 | 53.71 | 0.00 | 0.00 | 0.00 |
| V3-Small TSM | reversed | 54.86 | 49.88 | 3.82 | 3.83 | 10.42 |
| V3-Small TSM | shuffled | 55.38 | 47.55 | 3.30 | 6.16 | 11.77 |
| V3-Small TSM | repeated | 41.67 | 37.44 | 17.01 | 16.27 | 47.22 |

## Paired comparisons

- mobilenet_v2, normal: TSM minus no-shift advantage = +2.08 pp (95% subject-bootstrap interval -6.94 to +9.03).
- mobilenet_v2, reversed: TSM minus no-shift degradation = +6.25 pp (95% subject-bootstrap interval +2.78 to +9.72).
- mobilenet_v2, shuffled: TSM minus no-shift degradation = +5.42 pp (95% subject-bootstrap interval +2.84 to +7.47).
- mobilenet_v2, repeated: TSM minus no-shift degradation = +2.13 pp (95% subject-bootstrap interval -6.60 to +9.55).
- mobilenet_v3_small, normal: TSM minus no-shift advantage = -1.39 pp (95% subject-bootstrap interval -9.38 to +6.25).
- mobilenet_v3_small, reversed: TSM minus no-shift degradation = +3.82 pp (95% subject-bootstrap interval +1.39 to +6.60).
- mobilenet_v3_small, shuffled: TSM minus no-shift degradation = +3.30 pp (95% subject-bootstrap interval +0.45 to +5.83).
- mobilenet_v3_small, repeated: TSM minus no-shift degradation = -0.78 pp (95% subject-bootstrap interval -5.90 to +3.78).

For mobilenet_v2, the normal-order TSM accuracy advantage is +2.08 pp. It becomes -4.17 pp under reversal and -3.33 pp under shuffling. No-shift order invariance is an implementation control; these TSM changes are empirical findings.
TSM serve recall: normal 90.28%, reversed 83.33%, shuffled 89.31%, repeated 42.19%.
TSM smash recall: normal 25.00%, reversed 20.83%, shuffled 14.17%, repeated 24.48%.

For mobilenet_v3_small, the normal-order TSM accuracy advantage is -1.39 pp. It becomes -5.21 pp under reversal and -4.69 pp under shuffling. No-shift order invariance is an implementation control; these TSM changes are empirical findings.
TSM serve recall: normal 88.89%, reversed 84.72%, shuffled 90.28%, repeated 42.19%.
TSM smash recall: normal 25.00%, reversed 25.00%, shuffled 10.00%, repeated 28.12%.

## Interpretation and uncertainty

Reversal and shuffling isolate ordering of the sampled preprocessed frames, but also introduce distribution shift. TSM degradation supports temporal-structure sensitivity; sensitivity alone does not prove useful motion reasoning. Compare the size of that degradation with the normal-order TSM advantage above. Small drops do not establish that motion is irrelevant: appearance or coarse multi-frame evidence may suffice. Repeated-frame changes remove frame diversity as well as motion and are not a pure order intervention. Reversed full clips deliberately expose reordered full sequences; this is not early recognition or a live-causality test.

Intervals use 2,000 paired subject-cluster resamples, preserving every model, condition and replicate for each sampled subject. With only eight held-out subjects they are approximate and potentially unstable. They describe subject variability conditional on these fixed checkpoints; training-run variability cannot be estimated from one seed/fold. Shuffle metric SD and repeated-position metric SD are separate columns in aggregate.csv, not independent-sample standard errors. Repeated clip evaluations do not enlarge the sample size.

## All-class and representative-clip diagnostics

Training commits were recorded as dirty. Saved configurations establish matching initialization source and recipe but cannot recover the exact original uncommitted training code or independently certify historical split files. Current source/split/label hashes and saved-metric reproduction provide additional evidence, not a complete reconstruction of training provenance.

The heatmap includes every class, including serve and smash. Representative clips are selected by a fixed transparent rule: lexicographically first clip in each class and reversal-transition category, among normally correct TSM predictions. Counts and missing categories are retained in representative_clips.csv. Chronological contact sheets show all sampled positions; reversal consumes those same images backwards. These examples illustrate outcomes and are not frequency estimates or evidence selected for a large effect.

Visual review of the deterministic contact sheets shows preparation, swing and follow-through among the sampled positions. Overhead poses occur in both serves and smashes. For example, MobileNetV2 p44_smash_s3 changes from smash to serve when reversed, while p13_smash_s1 remains smash; MobileNetV3-Small p30_serflat_s3 changes from serve to smash, while p13_serflat_s1 remains serve. These observations do not reveal which features the networks use. The lexicographic rule often picks the same subject, so these are reproducible illustrations rather than a representative subject sample.

## Artifacts

Raw predictions and logits, every confusion matrix and recall vector, shuffle orders, sampled frame indices, saved configurations, checkpoint SHA-256 hashes, source snapshots/hashes and environment provenance are in the parent experiment directory. This report directory contains paired contrasts, subject intervals, examples, and three figure sets in PDF/SVG/400-dpi PNG. Existing results and checkpoints were preserved.
