# Demo setup and poster rehearsal

The demo shows five stroke probabilities, the top prediction, and model latency.
It accepts recorded video or a webcam. Recorded input can also be displayed live.

## Obtain trained weights

Denley currently holds the trained weights; there is no public download yet.
Copy a trusted `best.pt` into `checkpoints/demo/best.pt`, or pass its actual path.
Checkpoints contain Python/PyTorch metadata; use files from the project team or
your own training. No retraining is needed to use Denley's existing model.

For the four-model external comparison, preserve these original folder names:

```text
checkpoints/mbv2_noshift_hflip_f0_s0_local_cuda_20261201/best.pt
checkpoints/mbv2_tsm_hflip_f0_s0_local_cuda_20261201/best.pt
checkpoints/mbv3s_noshift_hflip_f0_s0_local_cuda_20261201/best.pt
checkpoints/mbv3s_tsm_hflip_f0_s0_local_cuda_20261201/best.pt
```

The [recovered inventory](../results/recovered_heldout_20261202/summary.csv) records
SHA-256 hashes. On macOS, `shasum -a 256 /path/to/best.pt` verifies transferred
files. Weights and personal recordings are ignored by Git; approved weights can
be distributed separately as release assets rather than committed as binaries.

## Install and check

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo/run_video.py \
  --ckpt checkpoints/demo/best.pt --video /path/to/clip.mp4 --check-only
```

Preflight loads weights, decodes a frame, and checks finite logits with the
expected class count. It opens no display and writes no video. This verifies
execution, not accuracy. CPU and one inference thread are defaults; use
`--device mps` or `--device cuda` after testing on the presentation machine.

## Present live

```bash
# Webcam; press q in the window to exit:
python demo/run_video.py --ckpt checkpoints/demo/best.pt --webcam 0

# Live display of a recorded clip, also saving annotation and a timeline:
python demo/run_video.py --ckpt checkpoints/demo/best.pt \
  --video /path/to/clip.mp4 --display --out /path/to/annotated.mp4
```

Allow camera permission for the terminal/application running Python. Try
`--webcam 1` if the desired camera uses a different index. A desktop session and
GUI-capable OpenCV are required for display; use video preflight when headless.

Omit `--display` for export without a window. The output directory must exist.
Default output is `<input>_tsm.mp4`; `<output-stem>_timeline.csv` contains timestamps
and probabilities.

## Rehearsal sequence

1. Obtain Denley's checkpoint, select a trimmed clip, and run preflight on the
   actual presentation laptop.
2. Use `--display` to confirm readable labels/probabilities, framing and `q` exit.
   Check several stroke classes and common confusions.
3. Launch the webcam. Keep the player/racket inside the center crop and rehearse
   isolated strokes at the intended distance. Reopen the app between independent
   demonstrations to clear temporal history.
4. Keep a local clip and checkpoint as an offline backup. Install dependencies
   and transfer weights before the poster session.

There is **no idle/background class**: the model always predicts a stroke, even
when none occurs. This is not continuous event detection. It uses rolling logit
averaging and causal caches. Default sampling is about every 0.45 seconds when
the training frame index is unavailable; `--stride-sec` overrides it. Changing
cadence can change predictions. Use `--mirror` only after testing that choice.
Displayed model latency excludes decoding, rendering and the complete UI delay.

## Verification status

Automated tests use synthetic video and random weights for preflight, annotation
encoding and CSV output; they do not establish trained-model behavior.
Trained-weight verification and real webcam rehearsal remain pending until
Denley's files are available. No demo recording, upload or report video link has
been created as part of this work.
