# Configs

Every config inherits `base.yaml`. Flip augmentation is on by default.

| Config | Backbone | Shift | Frames | Flip | Role |
|---|---|---|---|---|---|
| mbv2_tsm_hflip | MobileNetV2 | causal 1/8 | 8 | yes | **main model** |
| mbv2_noshift_hflip | MobileNetV2 | none | 8 | yes | **main baseline** |
| mbv3s_tsm | MobileNetV3-Small | causal 1/8 | 8 | yes | second backbone |
| mbv3s_noshift | MobileNetV3-Small | none | 8 | yes | second backbone baseline |
| mbv2_tsm_t16 | MobileNetV2 | causal 1/8 | 16 | yes | frame-count ablation |
| mbv2_noshift_t16 | MobileNetV2 | none | 16 | yes | frame-count ablation baseline |
| mbv2_tsm_div4 | MobileNetV2 | causal 1/4 | 8 | yes | shift-fraction ablation |
| mbv2_tsm_div16 | MobileNetV2 | causal 1/16 | 8 | yes | shift-fraction ablation |
| mbv2_tsm | MobileNetV2 | causal 1/8 | 8 | no | handedness ablation ("before") |
| mbv2_noshift | MobileNetV2 | none | 8 | no | handedness ablation ("before") |

Run one experiment under 5-fold cross-validation on SuperCloud, then summarize:

```
scripts/submit_cv.sh mbv3s_tsm mbv3s_noshift
python scripts/summarize.py mbv3s_tsm mbv3s_noshift
```

`summarize.py` compares the first config against each of the others, matched fold by fold.
