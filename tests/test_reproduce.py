"""Reproduction must isolate cohorts and recover interrupted workflows."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import report_results, reproduce


def result_file(root, name, config="model", fold=0, seed=0, accuracy=0.75):
    data = dict(config=name, base_config=config, fold=fold, seed=seed, split="val",
                accuracy=accuracy, macro_f1=accuracy, train_commit="abc",
                confusion=[[3, 1], [1, 3]])
    (root / f"{name}_val.json").write_text(json.dumps(data))


def test_saved_report_keeps_tags_and_fixed_split_separate(tmp_path):
    result_file(tmp_path, "model_f0")
    result_file(tmp_path, "model_f1_s0", fold=1, accuracy=0.5)
    result_file(tmp_path, "model_f0_s0_mps", accuracy=0.25)
    result_file(tmp_path, "model_s0_mps", fold=None, accuracy=0.125)
    rows = report_results.collect_runs(tmp_path)
    summary = report_results.aggregate(rows)
    assert len(summary) == 3
    cv = next(r for r in summary if r["tag"] == "" and r["protocol"] == "cv")
    assert cv["runs"] == 2
    assert cv["accuracy_mean"] == 0.625
    assert cv["folds"] == 2


def test_duplicate_run_identity_rejected(tmp_path):
    result_file(tmp_path, "model_f0")
    result_file(tmp_path, "model_f0_s0")
    with pytest.raises(ValueError, match="Duplicate"):
        report_results.collect_runs(tmp_path)


def test_empty_results_fail_instead_of_success(tmp_path):
    with pytest.raises(ValueError, match="No classification"):
        report_results.build_report(tmp_path, tmp_path / "out")


def test_report_writes_tables_plot_and_source_hashes(tmp_path):
    result_file(tmp_path, "model_f0")
    with (tmp_path / "model_f0_prefix_val.csv").open("w") as f:
        f.write("config,mode,fraction,accuracy,macro_f1\nmodel_f0,stream,0.5,0.5,0.4\n")
    out = tmp_path / "out"
    report_results.build_report(tmp_path, out)
    assert (out / "classification.png").stat().st_size > 100
    assert (out / "early_recognition.png").stat().st_size > 100
    assert "model_f0_val.json" in (out / "manifest.json").read_text()
    with (out / "classification.csv").open() as f:
        assert next(csv.DictReader(f))["accuracy_mean"] == "0.75"


def test_plan_evaluates_existing_checkpoint_and_never_mixes_old_results(tmp_path):
    args = reproduce.parse_args(["full", "--configs", "mbv2_tsm_hflip", "--folds", "0",
                                 "--seeds", "0", "--frames-root", str(tmp_path / "frames"),
                                 "--checkpoint-root", str(tmp_path / "weights"), "--tag", "trial"])
    name = "mbv2_tsm_hflip_f0_s0_trial"
    weights = tmp_path / "weights" / name
    weights.mkdir(parents=True)
    (weights / "best.pt").touch()
    # best.pt alone does NOT prove that training finished; it is written every best epoch.
    plan = reproduce.make_plan(args)
    assert any(s["id"] == f"train-{name}" for s in plan)
    assert any("eval/classify.py" in s["command"] for s in plan)
    assert any("eval/prefix.py" in s["command"] for s in plan)
    assert any("bench/latency.py" in s["command"] for s in plan)


def test_runner_only_marks_success_and_resumes_completed_steps(tmp_path):
    target = tmp_path / "value.txt"
    step = {"id": "write", "command": [sys.executable, "-c",
            "from pathlib import Path; import sys; p=Path(sys.argv[1]); p.write_text(p.read_text()+'x' if p.exists() else 'x')",
            str(target)], "outputs": [str(target)]}
    reproduce.execute([step], tmp_path, {})
    reproduce.execute([step], tmp_path, {})
    assert target.read_text() == "x"
    target.unlink()
    reproduce.execute([step], tmp_path, {})
    assert target.read_text() == "x"
    bad = {"id": "bad", "command": [sys.executable, "-c", "raise SystemExit(7)"], "outputs": []}
    with pytest.raises(subprocess.CalledProcessError):
        reproduce.execute([bad], tmp_path, {})
    assert "bad" not in json.loads((tmp_path / "state.json").read_text())["completed"]


def test_resume_rejects_changed_recipe(tmp_path):
    reproduce.execute([], tmp_path, {"seed": 0})
    with pytest.raises(ValueError, match="different recipe"):
        reproduce.execute([], tmp_path, {"seed": 1})


def test_invalid_tag_and_fold_rejected():
    for args in (["full", "--tag", "../bad"], ["full", "--folds", "5"], ["full", "--workers", "-1"]):
        with pytest.raises(SystemExit):
            reproduce.parse_args(args)


def test_dry_run_does_not_create_output(tmp_path):
    out = tmp_path / "output"
    assert reproduce.main(["full", "--dry-run", "--out", str(out), "--folds", "0", "--seeds", "0"]) == 0
    assert not out.exists()


def test_saved_entrypoint_produces_real_report_without_weights(tmp_path):
    assert reproduce.main(["saved", "--out", str(tmp_path)]) == 0
    report = tmp_path / "report"
    assert (report / "classification.png").is_file()
    assert (report / "paired_mbv2_tsm_hflip_test_untagged.txt").is_file()
    assert (report / "recovered_heldout_20261202/README.md").is_file()
    assert "python" in json.loads((tmp_path / "environment.json").read_text())


def test_report_cannot_overwrite_source(tmp_path):
    result_file(tmp_path, "model_f0")
    with pytest.raises(ValueError, match="overwrite"):
        report_results.build_report(tmp_path, tmp_path)


def test_changed_command_and_missing_output_do_not_get_success_receipts(tmp_path):
    step = {"id": "missing", "command": [sys.executable, "-c", "pass"],
            "outputs": [str(tmp_path / "missing.txt")]}
    with pytest.raises(RuntimeError, match="outputs are missing"):
        reproduce.execute([step], tmp_path, {})
    assert "missing" not in json.loads((tmp_path / "state.json").read_text())["completed"]


def test_interrupted_preparation_remains_in_plan_with_partial_index(tmp_path):
    args = reproduce.parse_args(["full", "--out", str(tmp_path / "out"),
                                 "--frames-root", str(tmp_path / "frames"),
                                 "--videos-root", str(tmp_path / "videos")])
    initial = reproduce.make_plan(args)
    args.out.mkdir()
    (args.out / "state.json").write_text(json.dumps({"plan": initial, "completed": {}}))
    args.frames_root.mkdir()
    (args.frames_root / "index.csv").touch()
    (args.videos_root / "VIDEO_RGB").mkdir(parents=True)
    resumed = reproduce.make_plan(args)
    assert [s["id"] for s in resumed[:3]] == ["download", "extract", "validate-frames"]


def test_existing_frames_must_be_validated_before_training(tmp_path):
    args = reproduce.parse_args(["full", "--frames-root", str(tmp_path)])
    (tmp_path / "index.csv").touch()
    assert reproduce.make_plan(args)[0]["id"] == "validate-frames"


def test_full_entrypoint_preserves_checkpoint_without_receipts(tmp_path):
    checkpoint = tmp_path / "weights/mbv2_tsm_hflip_f0_s0_keep/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"do not overwrite")
    with pytest.raises(ValueError, match="without this workflow's receipts"):
        reproduce.main(["full", "--configs", "mbv2_tsm_hflip", "--folds", "0", "--seeds", "0",
                        "--tag", "keep", "--out", str(tmp_path / "out"),
                        "--checkpoint-root", str(tmp_path / "weights")])
    assert checkpoint.read_bytes() == b"do not overwrite"
