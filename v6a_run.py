"""Matched V6-A experiment. No model or optimizer state passes between arms."""

import argparse
import os
from pathlib import Path
import subprocess

from paired_walk import HERE, PLAN, check_stage, check_v5_assets, command, inputs
from v4_bank import digest, read, write

PROFILE = read(HERE / "v6a.json")
V5 = read(HERE / "v5.json")


def frozen(root, base, parent, assets):
    # Verify the original V3 control and both versioned motion banks.
    _, _, banks = inputs(root, base, assets)
    check_v5_assets(assets)
    assert read(parent / "exit_code") == read(parent / "final_status") == 0
    previous = read(parent / "preflight.json")
    assert previous["commit"] == PROFILE["parent_commit"] and previous["profile"] == V5
    prior = read(parent / "formal/report.json")
    assert prior["passed"] and prior["checkpoint"] == prior["last_checkpoint"] == "model_1500.pt"
    assert prior["optimizer_steps_after"] == 30020 and prior["source_sha256"] == PLAN["source_sha256"]
    assert prior["seed"] == PROFILE["seed"] == PLAN["seed"]
    assert prior["motion_sha256"] == PROFILE["train_sha256"] and prior["manifest_sha256"] == V5["bank_b"]
    assert prior["motion_sha256"] == read(banks["B"] / "manifest.json")["train_sha256"]
    assert PROFILE["turn_dev"] == PLAN["turn_dev"] and PROFILE["resume_after"] == 1500
    source = parent / "formal/ppo/model_1500.pt"
    teacher = parent / "formal/reviews/1500/policy.pt"
    assert digest(source) == PROFILE["source_sha256"] and digest(teacher) == PROFILE["teacher_sha256"]
    # Both reward arms use exactly the same 65 clips in the same order.
    return source, teacher, {"A": banks["B"], "B": banks["B"]}


def make_command(root, dest, assets, files, device, stage):
    cmd = command(root, dest, assets, files, device, stage, profile=PROFILE)
    return cmd + ["--v5", "--v6-arm", stage[1]]


def validate_pair(first, second, dest):
    assert first[-2:] == ["--v6-arm", "A"] and second[-2:] == ["--v6-arm", "B"]
    assert Path(first[4]).parent == Path(second[4]).parent == dest and first[4] != second[4]
    assert first[:4] == second[:4] and first[5:-1] == second[5:-1]
    assert first[first.index("--resume-after") + 1] == "1500"
    assert first[first.index("--bank") + 1] == second[second.index("--bank") + 1]


def verified(dest, assets, files, device, stage):
    result = check_stage(dest, assets, files, device, stage, v5=True, profile=PROFILE)
    assert result["motion_sha256"] == PROFILE["train_sha256"] and result["manifest_sha256"] == V5["bank_b"]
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


def verify_pair_reports(a, b, arm_key="v6_arm"):
    assert a[arm_key] == "A" and b[arm_key] == "B"
    for key in (
        "device",
        "environments",
        "initial_frames",
        "motion_sha256",
        "source_sha256",
        "teacher_sha256",
        "seed",
        "resume_learning_rate",
        "optimizer_steps_before",
        "optimizer_steps_after",
        "events",
        "iterations_requested",
        "initial_action_std_mean",
    ):
        assert a[key] == b[key], key


def cpu_reference(root, parent, assets, teacher, dest):
    from evaluate import evaluate
    from turn_review import review_turns
    import torch

    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    checks = {
        "results": evaluate(root, teacher, split="dev", extended="v5"),
        "turns": review_turns(root, teacher, assets / "turn_dev.json", extended="v5"),
    }
    for key, value in checks.items():
        assert value == read(parent / "formal/reviews/1500" / (key + ".json"))
        write(dest / ("start_" + key + ".json"), value)
    print("V5 1500 matched on all eight development clips", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cpu", "validate", "gpu"])
    for arg in ("root", "base", "parent", "assets", "dest"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    dest, assets = a.dest, a.assets
    cpu = a.mode == "cpu"
    if a.mode == "gpu":
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        assert uuid.startswith("GPU-") and "," not in uuid
        assert read(dest / "task_metadata.json")["gpu_uuids"] == [uuid]
        assert read(dest / "preflight.json")["profile"] == PROFILE
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    files = frozen(a.root, a.base, a.parent, assets)
    stages = PROFILE["cpu" if cpu else "gpu"]
    assert stages == (
        [["smoke_A", "A", 80, 6, 4], ["smoke_B", "B", 80, 6, 4]]
        if cpu
        else [
            ["gpu_smoke", "B", 128, 16, 0],
            ["target_scale_probe", "B", 4096, 12, 0],
            ["A", "A", 4096, 50, 25],
            ["B", "B", 4096, 50, 25],
        ]
    )
    device = "cpu" if cpu else "cuda:0"
    commands = [make_command(a.root, dest, assets, files, device, stage) for stage in stages]
    validate_pair(*commands[-2:], dest)
    if a.mode == "validate":
        for stage in stages:
            print("Checked", stage, "from", files[0].name)
        write(dest / "gpu_commands.json", commands)
        return
    if cpu:
        cpu_reference(a.root, a.parent, assets, files[1], dest)
    else:
        assert read(dest / "gpu_commands.json") == commands
    reports = {}
    for stage, cmd in zip(stages, commands, strict=True):
        print("Starting", stage, "from", files[0].name, flush=True)
        subprocess.run(cmd, check=True)
        result = verified(dest, assets, files, device, stage)
        reports[stage[0]] = result
        print(
            "Passed",
            stage[0],
            result["last_checkpoint"],
            "warm start error",
            result["warm_start_max_action_error"],
            flush=True,
        )
    verify_pair_reports(*(reports[s[0]] for s in stages[-2:]))
    assert digest(files[0]) == PROFILE["source_sha256"]
    write(dest / ("smoke_summary.json" if cpu else "paired_summary.json"), reports)
    print("Both arms independently restored from 1500", flush=True)


if __name__ == "__main__":
    main()
