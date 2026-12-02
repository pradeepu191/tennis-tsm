# Recovered held-out results

Recovered from `denley-dev` commit `e00b21df997ae50e23032380c79dd79a47fe61e9` on 2026-12-02.
Source: https://github.com/pradeepu191/tennis-tsm/tree/e00b21df997ae50e23032380c79dd79a47fe61e9/results/temporal_order_20261202_v2/

These are existing teammate results, not newly run model inference. `summary.csv` contains normal-order full-clip results for four ImageNet-initialized models, each fold 0 / seed 0, on the same 288 clips from eight test subjects. Accuracy and macro-F1 were independently recomputed from the committed per-clip predictions and match the aggregate metrics. Unique clip counts and test subject membership were checked.

Do not combine these single-run results with the separate 15-run V2 averages as though they came from the same experiment. The broader V3 five-fold held-out evaluation remains absent from the checked branches. No results for the 25 external recordings or trained checkpoints were found on the three remote branches, GitHub releases, or Actions artifacts.

The inventory identifies Denley's four checkpoint folders under `checkpoints/`, named `mbv2_noshift_hflip_f0_s0_local_cuda_20261201`, `mbv2_tsm_hflip_f0_s0_local_cuda_20261201`, `mbv3s_noshift_hflip_f0_s0_local_cuda_20261201`, and `mbv3s_tsm_hflip_f0_s0_local_cuda_20261201`, each containing `best.pt`. Request these files to evaluate the prepared 25 recordings; THETIS frames are unnecessary if reusing these held-out results.

Limitations: saved training commits are marked dirty. The source report documents an unresolved small V3 no-shift historical macro-F1 discrepancy (0.0010223) with unchanged accuracy. Preserve these qualifications with the recovered results.
