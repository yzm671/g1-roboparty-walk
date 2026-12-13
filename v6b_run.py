"""V6-B restores the same immutable A1550 snapshot before each independent stage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess

from paired_walk import HERE, PLAN, inputs, command, check_stage, check_v5_assets
from v4_bank import digest, read, write
from v6a_run import PROFILE as PREVIOUS, V5, verify_pair_reports

PROFILE = read(HERE / "v6b.json")


def frozen(root, base, parent, assets):
    _, _, banks = inputs(root, base, assets)
    check_v5_assets(assets)
    assert read(parent / "final_status") == read(parent / "exit_code") == 0
    start = root / "outputs/g1_v6_contact/start_A_1550"
    assert (start / "run_path").read_text().strip() == str(parent)
    prior = read(start / "preflight.json")
    assert prior["commit"] == PROFILE["parent_commit"] and prior["profile"] == PREVIOUS
    assert PREVIOUS["seed"] == PLAN["seed"] == PROFILE["seed"] and PROFILE["resume_after"] == 1550
    report = read(start / "report.json")
    assert report == read(parent / "A/report.json") and report["passed"] and report["v6_arm"] == "A"
    assert report["source_sha256"] == PREVIOUS["source_sha256"] and not report["ramp_applied"]
    assert report["optimizer_steps_after"] == 31020 and report["last_checkpoint"] == "model_1550.pt"
    assert report["motion_sha256"] == PROFILE["train_sha256"] and report["manifest_sha256"] == V5["bank_b"]
    source = start / "model_1550.pt"
    teacher = start / "policy.pt"
    assert digest(source) == PROFILE["source_sha256"] == digest(parent / "A/ppo/model_1550.pt")
    assert digest(teacher) == PROFILE["teacher_sha256"] == digest(parent / "A/reviews/1550/policy.pt")
    return source, teacher, dict(A=banks["B"], B=banks["B"])


def make_command(root, dest, assets, files, device, stage):
    return command(root, dest, assets, files, device, stage, profile=PROFILE) + [
        "--v5",
        "--v6b-arm",
        stage[1],
    ]


def validate_pair(a, b, dest):
    assert a[-3:] == ["--v5", "--v6b-arm", "A"] and b[-3:] == ["--v5", "--v6b-arm", "B"]
    assert a[:4] == b[:4] and a[5:-1] == b[5:-1]
    assert Path(a[4]).parent == Path(b[4]).parent == dest and a[4] != b[4]
    assert a[a.index("--resume-after") + 1] == "1550" and "--v6-arm" not in a


def verified(dest, assets, files, device, stage):
    result = check_stage(dest, assets, files, device, stage, v5=True, profile=PROFILE)
    assert result["motion_sha256"] == PROFILE["train_sha256"] and result["manifest_sha256"] == V5["bank_b"]
    assert result["optimizer_steps_before"] == 31020 and result["first_iteration"] == 1551
    if stage[-1]:
        reviews = dest / stage[0] / "reviews"
        history = read(reviews / "state.json")["history"]
        assert len(history) == 2
        for row in history:
            test = read(reviews / str(row["iteration"]) / "results.json")
            assert test["extended"] == "v5" and len(test["results"]) == 5
            assert test["manifest_sha256"] == PLAN["original_manifest_sha256"]
            assert row["turns"]["total"] == 3
    return result


def reference(root, assets, teacher, dest):
    import unittest
    import torch
    from evaluate import evaluate
    from turn_review import review_turns
    from touchdown_review import replay

    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    tests = unittest.defaultTestLoader.discover(str(HERE), pattern="test_*.py")
    with (dest / "tests.log").open("w") as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(tests)
    assert result.wasSuccessful() and result.testsRun >= 23
    checks = dict(
        results=evaluate(root, teacher, split="dev", extended="v5"),
        turns=review_turns(root, teacher, assets / "turn_dev.json", extended="v5"),
    )
    for name, result in checks.items():
        assert result == read(teacher.parent / (name + ".json"))
        write(dest / ("start_" + name + ".json"), result)
    train = replay(root, teacher, "train")
    write(dest / "training_signal.json", train)
    signals = [row["signal"] for row in train.values() if row["result"]["success"]]
    assert signals and all(
        d["invalid"] == 0 and 0 < d["qualified_total"] <= d["total"] + 1e-4 for d in signals
    )
    print("A1550 matched on eight development clips. Signal replay:", list(train), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["reference", "cpu", "validate", "gpu"])
    for k in ("root", "base", "parent", "assets", "dest"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    root, assets, dest = a.root, a.assets, a.dest
    gpu = a.mode == "gpu"
    if gpu:
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        assert uuid.startswith("GPU-") and "," not in uuid
        assert read(dest / "task_metadata.json")["gpu_uuids"] == [uuid]
        assert read(dest / "preflight.json")["profile"] == PROFILE
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    files = frozen(root, a.base, a.parent, assets)
    if a.mode == "reference":
        reference(root, assets, files[1], dest)
        return
    cpu = a.mode == "cpu"
    device = "cpu" if cpu else "cuda:0"
    stages = PROFILE["cpu" if cpu else "gpu"]
    assert stages == PREVIOUS["cpu" if cpu else "gpu"]
    cmds = [make_command(root, dest, assets, files, device, s) for s in stages]
    validate_pair(*cmds[-2:], dest)
    if a.mode == "validate":
        write(dest / "gpu_commands.json", cmds)
        for stage in stages:
            print("Checked", stage, "from", files[0].name, flush=True)
        return

    def run(stage, cmd):
        name = stage[0]
        print("Starting", stage, "from", files[0].name, flush=True)
        if cpu:
            cwd = dest / ("runtime_" + name)
            cwd.mkdir()
            with (dest / (name + ".log")).open("w") as log:
                subprocess.run(cmd, check=True, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        else:
            subprocess.run(cmd, check=True)
            if (dest / "paused.json").exists():
                print("Paused after checkpoint", read(dest / "paused.json"), flush=True)
                raise SystemExit(0)
        report = verified(dest, assets, files, device, stage)
        print("Passed", name, report["last_checkpoint"], "entry", report["entry"], flush=True)
        return report

    if cpu:
        assert read(dest / "direct.json")["passed"] and read(dest / "training_signal.json")
        assert (dest / "tests.log").read_text().strip().endswith("OK")
        # Two fresh processes share no Python, optimizer, cache of observations or seeds.
        with ThreadPoolExecutor(max_workers=2) as pool:
            reports = list(pool.map(run, stages, cmds))
    else:
        assert read(dest / "gpu_commands.json") == cmds
        reports = [run(stage, cmd) for stage, cmd in zip(stages, cmds, strict=True)]
    verify_pair_reports(*reports[-2:], arm_key="v6b_arm")
    assert digest(files[0]) == PROFILE["source_sha256"]
    write(
        dest / ("smoke_summary.json" if cpu else "paired_summary.json"),
        {stage[0]: report for stage, report in zip(stages, reports, strict=True)},
    )
    print("Both arms independently restored from A1550", flush=True)


if __name__ == "__main__":
    main()
