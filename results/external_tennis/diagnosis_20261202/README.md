# Why TSM performs worse on the custom recordings

The evidence points to weak generalization to the new framing, viewpoint and motion distribution, amplified by a tiny evaluation set. It does **not** identify a broken temporal-shift implementation. One real numerical reproducibility issue was found and addressed: the external evaluator previously inherited CUDA TF32 settings.

## Numerical discrepancy and fix

The original evaluation used cuDNN TF32 enabled and matrix-multiplication TF32 disabled. Repeating that setup reproduced every original MobileNet prediction. Disabling TF32 changes a few V3 predictions:

| Model | Original custom accuracy | Full FP32 accuracy | Full FP32 macro-F1 |
|---|---:|---:|---:|
| V2 no shift | 44% | 44% | 0.3500 |
| V2 TSM | 20% | 20% | 0.0690 |
| V3-Small no shift | 52% | 48% | 0.3591 |
| V3-Small TSM | 40% | 36% | 0.2119 |

V3 no-shift changes predictions for `forehand_04` and `volley_04` (one net lost correct prediction); V3 TSM changes `backhand_01` (one lost correct prediction). With TF32, changing batch size from four to one changes one prediction for each V3 model. In FP32, all four models have identical predictions across those batch sizes, with maximum per-frame logit differences below 0.0000024. The no-shift advantage remains 24 percentage points for V2 and 12 for V3, so precision does not explain the TSM disadvantage.

`eval/external.py` now explicitly disables TF32 by default and records both precision flags in each metrics JSON. `--allow-tf32` opts into reduced precision for both backends; it is not an exact replay of the historical mixed backend defaults. Original results and weights remain preserved. The FP32 results above are full-clip diagnostic evaluations; the original early-recognition curves have not been replaced or rerun in FP32. ResNet was outside this TSM-pair diagnosis.

## Checks of how inference runs

- Checkpoint hashes match the original evaluation. Loading is strict; the saved class lists match `[forehand, backhand, serve, volley, smash]`.
- Both pairs have matching data and training configurations except the intended shift setting and run names. All use eight frames, 224-square inputs, ImageNet initialization, flip augmentation, fold 0 and seed 0. Validation macro-F1 selected different epochs: V2 no-shift/TSM 6/13; V3 no-shift/TSM 20/16. The external set selected none of them.
- V2 TSM contains ten causal shift modules and V3 TSM six. Their no-shift partners contain zero. Parameter counts are identical within each pair: 2,230,277 for V2 and 1,522,981 for V3. TSM does not make these models larger in trainable parameter count.
- All 25 clips were checked at batch sizes one and four. Five clips per TSM checkpoint, one from each class, were also checked frame-by-frame in streaming mode with cache resets. Stream/clip maximum logit differences were 0.0000117 for V2 and 0.0000448 for V3, with identical class predictions.
- Changing future frames did not change earlier outputs. No-shift consensus was invariant to reversal and shuffling. Frames are stacked chronologically; clip and time axes are not interchanged. Evaluation mode fixes BatchNorm and dropout; inference disables gradients.
- Both loaders decode JPEGs to RGB and apply the same ImageNet normalization. No RGB/BGR or label-order discrepancy was found. The special prefix abstention convention cannot explain full-clip accuracy.

Raw evidence: [checks](checks.json), [precision checks](precision_checks.json), [saved configurations](checkpoint_configs.json).

## The clearest mismatch is spatial preprocessing and recording conditions

THETIS frames are resized to a 256-pixel short side, then square-cropped. The custom portrait frame is fitted into a 256-square image: only 144 pixels contain the source image horizontally, leaving **43.75% black padding**. At the final model resolution, content occupies roughly 126 of 224 pixels across. The custom camera also looks upward and includes substantial ceiling; the sampled player and racket positions differ from the THETIS examples. This is a deliberate full-image-preserving preparation policy, not an accidental second crop, but it was not matched during training.

The [sampled-input comparison](sampled_inputs.jpg) shows the actual eight input frames for the first custom clip of every class beside fixed subject-6 THETIS examples. Neither the class nor example was selected for a large model effect.

Exploratory perturbations, all evaluated in full FP32 on the same 25 clips:

| Condition | V2 no shift | V2 TSM | V3 no shift | V3 TSM |
|---|---:|---:|---:|---:|
| Original framing/order | 44% | 20% | 48% | 36% |
| Reverse frame order | 44% | 20% | 48% | 40% |
| One fixed shuffled order | 44% | 24% | 48% | 36% |
| Repeat the fifth sampled frame eight times | 40% | 24% | 36% | 48% |
| Mirror horizontally | 44% | 36% | 28% | 48% |
| Sample central 75% of clip | 40% | 28% | 44% | 36% |
| Sample central 50% of clip | 44% | 16% | 40% | 36% |
| Replace black bars with reflected content | 60% | 20% | 20% | 20% |
| Remove bars and stretch content to square | 36% | 44% | 28% | 28% |
| Disable shifts in the same trained TSM weights | — | 20% | — | 40% |

There is no universal preprocessing fix in this table. Stretching alters body proportions; reflected padding duplicates content. These interventions diagnose sensitivity and must not be selected on these test labels and then reported as unbiased improvements. Mirroring changes which checkpoint wins despite flip augmentation: augmentation did not make the learned models exactly mirror-invariant.

Turning off the shift in the trained V2 TSM does not recover its separately trained no-shift partner's score. This suggests the learned representation, rather than an erroneous runtime shift operation alone, is responsible. Reversal/shuffling do not materially rescue V2 TSM. Repeating one frame helps V3 TSM, which is consistent with unhelpful temporal features here, but this also removes pose diversity and is not proof of a single mechanism.

## Timing and dataset size

Custom clips contain 81–105 frames over 2.7–3.5 seconds at 30 FPS. Eight-frame uniform sampling means adjacent model inputs are about **0.421 seconds apart on average**, not adjacent 30-FPS frames. The five displayed THETIS sources report 18–19 FPS and 4.06–4.89 seconds per clip. Sampling uses normalized clip position rather than a fixed physical time interval. This is a potential motion-rate mismatch, not a mistaken FPS conversion; central-window tests provide no consistent improvement. Source metadata for the examples is in [sampled_inputs.json](sampled_inputs.json).

Twenty-five test clips do not make an already-trained TSM overfit during evaluation. They make the estimate coarse: one correct prediction is four percentage points, and the 25 clips are clustered within one player and setting. Collecting more near-identical repetitions would not establish generalization to other people. Only one fold/seed per model is available, so this cannot establish that TSM generally hurts custom-data performance.

Small training data can still limit temporal generalization, despite TSM adding no parameters. The saved V2 training logs show approximately 98% training accuracy late in training versus approximately 64% validation accuracy. That is consistent with a generalization gap, but it does not isolate a TSM-specific cause. Even on THETIS these particular checkpoints had only a +2.08-point V2 TSM advantage and a -1.39-point V3 TSM advantage.

## Recommended next experiment

Use explicit full FP32 for reproducible comparisons. Collect a separate evaluation cohort with several players and sessions, landscape framing and a camera viewpoint/player scale closer to THETIS. If portrait deployment is required, define one aspect-preserving crop/padding policy and include that geometry in training augmentation, then retrain matched TSM/no-shift pairs across multiple seeds. Keep the current clips as a documented diagnostic set and reserve new recordings for evaluating the chosen pipeline. Do not select a checkpoint, mirror direction or crop by whichever scores highest on these 25 clips.

TSM exchanges features between neighboring sampled frames without adding trainable parameters; that temporal dependence can help in-distribution yet transfer poorly when spatial and temporal inputs change. This is the architectural rationale, not proof of the cause here. [Original TSM paper](https://arxiv.org/abs/1811.08383).

## Reproduction

Run `scripts/diagnose_custom_tsm.py` using the repository environment. It checks the four fixed MobileNet checkpoints, records historical and FP32 numerical behavior, and writes [all sensitivity results](sensitivity.csv) and [all per-clip predictions](predictions.csv). `scripts/inspect_custom_sampling.py` generates the example contact sheet and source metadata. No model was retrained; the frozen prepared dataset and checkpoint archives were not changed.
