"""Rebuild saved results or run the complete THETIS experiment pipeline."""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = ["mbv2_tsm_hflip", "mbv2_noshift_hflip", "mbv3s_tsm", "mbv3s_noshift"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "full"], nargs="?", default="saved")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--tag", default="repro")
    parser.add_argument("--videos-root", type=Path, default=ROOT / "thetis")
    parser.add_argument("--frames-root", type=Path, default=ROOT / "frames")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.tag):
        parser.error("--tag must contain only letters, digits, underscores or hyphens")
    if args.workers < 0 or any(s < 0 for s in args.seeds):
        parser.error("workers and seeds must be nonnegative")
    for config in args.configs:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", config) or not (ROOT / "configs" / f"{config}.yaml").is_file():
            parser.error(f"unknown config: {config}")
    if len(set(args.configs)) != len(args.configs) or len(set(args.folds)) != len(args.folds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("configs, folds and seeds must not contain duplicates")
    args.out = (args.out or ROOT / "results" / "reproduced" / ("saved" if args.mode == "saved" else args.tag)).expanduser().resolve()
    for name in ("videos_root", "frames_root", "checkpoint_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def make_plan(args):
    """Build ordered commands; completion receipts, not best.pt, control resumption."""
    steps = []

    def add(name, script, *argv, outputs=()):
        steps.append(dict(id=name, command=[sys.executable, script, *map(str, argv)],
                          outputs=list(map(str, outputs))))

    if args.mode == "full":
        state_path = args.out / "state.json"
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        planned_ids = {step["id"] for step in previous.get("plan", [])}
        if "extract" in planned_ids or not (args.frames_root / "index.csv").is_file():
            if "download" in planned_ids or not (args.videos_root / "VIDEO_RGB").is_dir():
                add("download", "data/download_thetis.py", "--out", args.videos_root,
                    outputs=[args.videos_root / "VIDEO_RGB"])
            add("extract", "data/extract_frames.py", "--src", args.videos_root, "--out", args.frames_root,
                "--workers", max(1, args.workers), outputs=[args.frames_root / "index.csv"])
        add("validate-frames", "scripts/validate_frames.py", "--frames-root", args.frames_root,
            outputs=[args.frames_root / "index.csv"])
        for config in args.configs:
            for fold in args.folds:
                for seed in args.seeds:
                    name = f"{config}_f{fold}_s{seed}_{args.tag}"
                    ckpt = args.checkpoint_root / name / "best.pt"
                    add("train-" + name, "train.py", "--config", f"configs/{config}.yaml",
                        "--fold", fold, "--seed", seed, "--tag", args.tag, "--frames-root", args.frames_root,
                        "--out", args.checkpoint_root, "--device", args.device, "--workers", args.workers,
                        outputs=[ckpt])
                    for split in ("val", "test"):
                        for script, suffixes in (("classify", [f"_{split}.json"]),
                                                 ("prefix", [f"_prefix_{split}.csv", f"_earliness_{split}.json"])):
                            add(f"{script}-{name}-{split}", f"eval/{script}.py", "--ckpt", ckpt,
                                "--split", split, "--frames-root", args.frames_root, "--device", args.device,
                                outputs=[ROOT / "results" / (name + suffix) for suffix in suffixes])
            add("bench-" + config, "bench/latency.py", "--config", f"configs/{config}.yaml",
                "--threads", 1, "--warmup", 200, "--runs", 1000, "--notes", f"reproduce:{args.tag}",
                outputs=[ROOT / "results" / "runs.csv"])
    return steps


def execute(steps, out, recipe):
    """Run serially, stop on errors, and checkpoint successful stages for safe retries."""
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"recipe": recipe, "completed": {}}
    if state["recipe"] != recipe:
        raise ValueError("Output directory contains a different recipe; use a new --tag and --out.")
    state["plan"] = steps

    def save():
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)

    save()
    for step in steps:
        signature = hashlib.sha256(json.dumps(step, sort_keys=True).encode()).hexdigest()
        if state["completed"].get(step["id"]) == signature and all(Path(p).exists() for p in step["outputs"]):
            print("Already complete:", step["id"], flush=True)
            continue
        # Rerunning an upstream stage invalidates every downstream receipt.
        remaining = steps[steps.index(step):]
        for later in remaining:
            state["completed"].pop(later["id"], None)
        save()
        print("+", shlex.join(step["command"]), flush=True)
        with (out / f"{step['id']}.log").open("w") as log:
            proc = subprocess.Popen(step["command"], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                returncode = proc.wait()
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
            finally:
                proc.stdout.close()
        if returncode:
            raise subprocess.CalledProcessError(returncode, step["command"])
        if not all(Path(p).exists() for p in step["outputs"]):
            raise RuntimeError(f"{step['id']} exited successfully but expected outputs are missing")
        state["completed"][step["id"]] = signature
        save()


def main(argv=None):
    args = parse_args(argv)
    steps = make_plan(args)
    report = [sys.executable, "scripts/report_results.py", "--out", str(args.out / "report")]
    if args.mode == "full":
        report += ["--tag", args.tag]
    if args.dry_run:
        for step in steps:
            print(shlex.join(step["command"]))
        print(shlex.join(report))
        return 0
    source_paths = [*ROOT.glob("*.py"), *ROOT.glob("requirements*.txt")]
    for directory in ("configs", "models", "data", "eval", "bench", "scripts"):
        source_paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and p.suffix in {".py", ".yaml", ".json", ".csv"})
    recipe = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "dry_run"}
    recipe["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_paths)}
    if args.mode == "full":
        if not (args.out / "state.json").exists():
            existing = [p for s in steps if s["id"].startswith("train-") for p in s["outputs"] if Path(p).exists()]
            tagged_results = list((ROOT / "results").glob(f"*_{args.tag}_val.json"))
            if existing or tagged_results:
                raise ValueError("Checkpoints or results already exist without this workflow's receipts; choose a new --tag to avoid overwriting them.")
        execute(steps, args.out, recipe)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
    environment = dict(recipe=recipe, python=sys.version, platform=platform.platform(),
                       packages=subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    subprocess.run(report, cwd=ROOT, check=True)
    with (args.out / "report" / "classification.csv").open() as handle:
        cohorts = list(csv.DictReader(handle))
    for path in (args.out / "report").glob("paired_*.txt"):
        path.unlink()
    keys = {(r["config"], r["split"], r["tag"]) for r in cohorts if r["protocol"] == "cv"}
    for config, split, tag in sorted(keys):
        other = config.replace("_tsm", "_noshift")
        if other == config or (other, split, tag) not in keys:
            continue
        with (args.out / "report" / f"paired_{config}_{split}_{tag or 'untagged'}.txt").open("w") as handle:
            subprocess.run([sys.executable, "scripts/summarize.py", "--split", split,
                            "--tag", tag, config, other], cwd=ROOT, stdout=handle, check=True)
    print("Complete:", args.out / "report" / "README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
