"""Regenerate auditable tables and figures from saved evaluation files."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path


def digest(path):
    """Hash a source artifact without depending on its modification time."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_runs(results, tag=None):
    """Keep split, fixed/CV protocol and run tag separate; reject duplicate identities."""
    rows, seen = [], set()
    for path in sorted(results.glob("*.json")):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or not {"accuracy", "macro_f1", "split"} <= data.keys():
            continue
        name = path.stem.removesuffix("_" + data["split"])
        base = data.get("base_config") or re.split(r"_f\d+|_s\d+", name)[0]
        match = re.fullmatch(re.escape(base) + r"(?:_f(\d+))?(?:_s(\d+))?(?:_(.+))?", name)
        if match is None:
            raise ValueError(f"Cannot identify run: {path}")
        fold, seed, run_tag = match.groups()
        run_tag = run_tag or ""
        if tag is not None and run_tag != tag:
            continue
        fold = int(fold) if fold is not None else None
        seed = int(seed) if seed is not None else data.get("seed", 0)
        key = (base, data["split"], run_tag, fold, seed)
        if key in seen:
            raise ValueError(f"Duplicate run identity: {key}")
        seen.add(key)
        rows.append(dict(config=base, split=data["split"], tag=run_tag,
                         protocol="cv" if fold is not None else "fixed", fold=fold, seed=seed,
                         accuracy=data["accuracy"], macro_f1=data["macro_f1"],
                         train_commit=data.get("train_commit", "unknown"),
                         source=path.name, run=name))
    return rows


def aggregate(rows):
    """Compute descriptive mean/std within each comparable cohort."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("config", "split", "tag", "protocol"))].append(row)
    summary = []
    for key, values in sorted(groups.items()):
        row = dict(zip(("config", "split", "tag", "protocol"), key))
        row.update(runs=len(values), folds=len({v["fold"] for v in values if v["fold"] is not None}),
                   seeds=len({v["seed"] for v in values}))
        for metric in ("accuracy", "macro_f1"):
            numbers = [v[metric] for v in values]
            row[metric + "_mean"] = statistics.mean(numbers)
            row[metric + "_std"] = statistics.stdev(numbers) if len(numbers) > 1 else 0.0
        summary.append(row)
    return summary


def write_csv(path, rows):
    """Write a nonempty table with stable column order."""
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def build_report(results, out, tag=None):
    """Create a report without training, loading checkpoints, or changing source results."""
    results, out = results.resolve(), out.resolve()
    if out == results or out in results.parents:
        raise ValueError("Report output must not overwrite the source results directory or its parents")
    rows = collect_runs(results, tag)
    if not rows:
        raise ValueError("No classification results matched; evaluation must finish before reporting.")
    summary = aggregate(rows)
    out.mkdir(parents=True, exist_ok=True)
    # Remove only this generator's optional outputs so a later, smaller input set
    # cannot leave apparently current figures/tables from a previous invocation.
    for name in ("early_recognition.csv", "early_recognition.png", "benchmarks.csv"):
        (out / name).unlink(missing_ok=True)
    write_csv(out / "runs.csv", rows)
    write_csv(out / "classification.csv", summary)
    sources = {results / row["source"] for row in rows}
    prefixes = defaultdict(list)
    for row in rows:
        path = results / f"{row['run']}_prefix_{row['split']}.csv"
        if not path.exists():
            continue
        sources.add(path)
        with path.open() as handle:
            for entry in csv.DictReader(handle):
                key = tuple(row[k] for k in ("config", "split", "tag", "protocol"))
                prefixes[key + (entry["mode"], float(entry["fraction"]))].append(float(entry["accuracy"]))
    early = []
    for key, values in sorted(prefixes.items()):
        entry = dict(zip(("config", "split", "tag", "protocol", "mode", "fraction"), key))
        entry.update(runs=len(values), accuracy_mean=statistics.mean(values),
                     accuracy_std=statistics.stdev(values) if len(values) > 1 else 0.0)
        early.append(entry)
    write_csv(out / "early_recognition.csv", early)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['config']} | {r['split']} | {r['protocol']} | {r['tag'] or 'untagged'} (n={r['runs']})"
              for r in summary]
    fig, ax = plt.subplots(figsize=(12, max(4, len(summary) * 0.36)))
    ax.barh(labels, [r["accuracy_mean"] for r in summary],
            xerr=[r["accuracy_std"] for r in summary], color="#2a78d6", capsize=3)
    ax.set(xlim=(0, 1), xlabel="Accuracy (mean ± SD across runs; not confidence intervals)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "classification.png", dpi=160)
    plt.close(fig)
    if early:
        panels = sorted({(r["split"], r["tag"], r["protocol"]) for r in early if r["mode"] == "stream"})
        if panels:
            fig, axes = plt.subplots(len(panels), 1, figsize=(10, 4 * len(panels)), squeeze=False)
            for ax, panel in zip(axes[:, 0], panels):
                subset = [r for r in early if (r["split"], r["tag"], r["protocol"]) == panel and r["mode"] == "stream"]
                for config in sorted({r["config"] for r in subset}):
                    values = [r for r in subset if r["config"] == config]
                    ax.plot([r["fraction"] for r in values], [r["accuracy_mean"] for r in values],
                            marker="o", label=config)
                ax.set(title=f"{panel[0]} | {panel[2]} | {panel[1] or 'untagged'}",
                       xlabel="Fraction of sampled frames observed", ylabel="Mean streaming accuracy", ylim=(0, 1))
                ax.legend(fontsize=8)
                ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(out / "early_recognition.png", dpi=160)
            plt.close(fig)

    # Keep original benchmark records and recovered single-run results separate from CV averages.
    runs_csv = results / "runs.csv"
    if runs_csv.exists():
        with runs_csv.open() as handle:
            bench = [r for r in csv.DictReader(handle) if r["split"] == "bench"
                     and (tag is None or f"reproduce:{tag}" in r.get("notes", "").split("; "))]
        write_csv(out / "benchmarks.csv", bench)
        sources.add(runs_csv)
    recovered = results / "recovered_heldout_20261202"
    if tag is None and recovered.is_dir():
        target = out / recovered.name
        target.mkdir(exist_ok=True)
        for path in sorted(recovered.iterdir()):
            if path.is_file():
                shutil.copy2(path, target / path.name)
                sources.add(path)
    manifest = {str(p.relative_to(results)): digest(p) for p in sorted(sources)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Reproduced result tables", "", "Generated from saved artifacts; no model inference is implied.", "",
             "| Config | Split | Protocol | Tag | Runs | Accuracy | Macro-F1 |",
             "|---|---|---|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['config']} | {r['split']} | {r['protocol']} | {r['tag'] or 'untagged'} | "
                     f"{r['runs']} | {r['accuracy_mean']:.4f} | {r['macro_f1_mean']:.4f} |")
    lines += ["", "CSV tables retain full precision; manifest.json hashes every input artifact.",
              "Missing cohorts are absent, never zero-filled. Cohorts with different tags are kept separate.",
              "Standard deviations describe run variation. Held-out models share the same test subjects;",
              "their spread is not uncertainty over independent test sets. For paired comparisons use",
              "scripts/summarize.py, averaging seeds within each validation fold.",
              "Prefix curves use fractions of sampled frames; these are not fractions of the physical swing.",
              "Recovered single-run results and benchmark records are separate artifacts, not CV replicates.",
              "Benchmark timings are hardware-dependent; original hardware metadata may be incomplete.",
              "The recovered results README records dirty training commits and provenance limitations.", ""]
    (out / "README.md").write_text("\n".join(lines))
    print(f"Wrote {len(rows)} runs in {len(summary)} cohorts to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    build_report(args.results, args.out, args.tag)


if __name__ == "__main__":
    main()
