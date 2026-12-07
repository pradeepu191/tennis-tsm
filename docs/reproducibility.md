# Reproducing the experiments

## Entry points

```bash
bash scripts/reproduce.sh saved                 # regenerate saved tables/figures
bash scripts/reproduce.sh full --dry-run        # inspect commands without side effects
bash scripts/reproduce.sh full                  # data, training, evaluation, timing, report
```

The wrapper installs dependencies into `.venv-reproduce`. Set `PYTHON=python3.13`
to choose the interpreter, `REPRO_VENV=/path/to/venv` to choose the environment
location, or `REPRO_PYTHON=/path/to/venv/bin/python` to reuse a prepared environment
without installing packages. Full mode needs Git, network access and storage for
videos/JPEGs/weights; a GPU is recommended. Saved mode only needs Matplotlib and
its dependencies. OpenCV decodes THETIS; FFmpeg is only needed for the separate
external-clip preparation workflow.

## Outputs

Saved mode writes `results/reproduced/saved/`; full mode defaults to
`results/reproduced/repro/`. Both contain `environment.json` (Python, platform,
installed versions, arguments and source hashes) and `report/`:

| Artifact | Meaning |
|---|---|
| `README.md` | Tables and interpretation limitations |
| `runs.csv` | Individual results, source files and training commits |
| `classification.csv`, `classification.png` | Mean and sample SD per config/split/tag/protocol |
| `early_recognition.csv`, `early_recognition.png` | Prefix results; plotted curves use streaming mode |
| `paired_*.txt` | Matched shift/no-shift comparisons, including seeds averaged within folds |
| `benchmarks.csv` | CPU benchmark records, never averaged across machines |
| `manifest.json` | SHA-256 hashes of result inputs |
| `recovered_heldout_20261202/` | Separate single-run evidence and caveats (saved mode only) |

Artifacts with no inputs are omitted. No classification results is an error,
not successful reproduction. Generated reports are Git-ignored; source evaluations
remain committed. Full mode writes raw results to
`results/<config>_f<fold>_s<seed>_<tag>_*`, weights to
`checkpoints/<config>_f<fold>_s<seed>_<tag>/best.pt`, and appends benchmark rows to
`results/runs.csv`. Logs and `state.json` live in the output directory.

## Subsets, ablations and existing data

```bash
# One pair, one fold/seed; still 25 epochs per model:
bash scripts/reproduce.sh full \
  --configs mbv2_tsm_hflip mbv2_noshift_hflip --folds 0 --seeds 0 --tag trial

# Reuse extracted data (index.csv skips download/extraction):
bash scripts/reproduce.sh full --frames-root /path/to/thetis_frames --device cuda

# Five-fold seed-0 frame-count and shift-fraction ablations:
bash scripts/reproduce.sh full \
  --configs mbv2_tsm_t16 mbv2_noshift_t16 mbv2_tsm_div4 mbv2_tsm_div16 \
  --seeds 0 --tag ablations
```

Options also include `--videos-root`, `--checkpoint-root`, `--out`, and `--workers`
(use 0 to diagnose data-loader problems). Full defaults are four primary configs,
five folds, three seeds and 25 epochs. This balanced 60-run study exceeds the
historical untagged V3 study (five validation runs, no broad held-out evaluation).
Use saved mode to reproduce historical numbers exactly from their artifacts.

## Resume and provenance

Re-run the same command to skip completed stages. A receipt is saved only after
a subprocess succeeds and expected outputs exist. Missing outputs invalidate
that stage and later receipts. Changed recipes/source hashes require a new output
directory and tag. Existing checkpoints without workflow receipts are not silently
overwritten. Do not edit artifacts during a run or run concurrent pipelines with
the same output/tag.

The saved plan retains download/extraction stages across interruptions, even if
partial directories or an unfinished index already exist. Before training, a
validation stage checks all 1,980 index entries, subject IDs, classes and complete
numbered, nonempty JPEG files. It also checks pre-existing user-supplied frames;
this is a structural completeness check, not a content checksum or decode of
every image.

`best.pt` can exist before the last epoch. Interrupted training restarts that run;
it is not marked finished merely because a checkpoint exists. The older
`scripts/run_local.sh` remains available, but use the new runner for reproduction.

Dependencies use compatible lower bounds rather than a historical exact lock.
The actual installed versions are recorded. Hardware, software and stochastic
training can change newly trained results. Historical dirty training commits
cannot be reconstructed solely from saved metrics; retain recovered-result caveats.

CPU timing uses one thread, 200 warm-up frames and 1,000 timed frames, plus clip
throughput. The benchmark uses an untrained architecture because weights do not
change architecture timing; it is not an accuracy evaluation. Compare timings
only with matching hardware and protocol.

## Report and submission

Include the repository URL and final artifact commit in the report. Once these
changes are published, this description is ready to adapt:

> Code and saved evaluation artifacts are available at
> https://github.com/pradeepu191/tennis-tsm. Run
> `bash scripts/reproduce.sh saved` to regenerate result tables and figures, or
> `bash scripts/reproduce.sh full` for THETIS preparation, training, evaluation
> and CPU benchmarking. The README documents dependencies, splits, outputs and
> historical reproduction limits.

The [demo video release](https://github.com/pradeepu191/tennis-tsm/releases/tag/demo-v1)
is available to link from the report. It shows four trained models on ten recorded
clips. Follow [the demo guide](../demo/README.md) for the uploaded checkpoints and
the comparison-video generation command. Real live rehearsal remains a
presentation-machine task.
