"""Paired V4 experiment. Every stage starts from the same frozen V3 PPO state."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from v4_bank import digest, read, write

HERE = Path(__file__).resolve().parent
PLAN = read(HERE / "v4.json")
START = PLAN["resume_after"]


def inputs(root, parent, assets):
    source = parent / f"formal/ppo/model_{START}.pt"
    teacher = parent / f"formal/reviews/{START}/policy.pt"
    assert digest(source) == PLAN["source_sha256"] and digest(teacher) == PLAN["teacher_sha256"]
    prior = read(parent / "formal/report.json")
    assert prior["passed"] and prior["checkpoint"] == source.name and prior["seed"] == PLAN["seed"]
    assert read(parent / "formal/reviews/state.json")["best"]["iteration"] == START
    assert read(parent / "exit_code") == 0 and read(parent / "final_status") == 0
    original = root / "data/g1_multi_v2"
    assert digest(original / "manifest.json") == PLAN["original_manifest_sha256"] == prior["manifest_sha256"]
    banks = {"A": original, "B": assets / "B_bank"}
    base = read(original / "manifest.json")
    for arm, bank in banks.items():
        m = read(bank / "manifest.json")
        assert m["train_count"] == (60 if arm == "A" else 65)
        assert m["scenes"][: len(base["scenes"])] == base["scenes"]
        assert digest(bank / "train.npz") == m["train_sha256"]
        assert digest(HERE / "scenes.json") == m["plan_sha256"]
        assert m["frames"] == 201 and m["fps"] == 50
    v4 = read(banks["B"] / "manifest.json")
    assert [r["name"] for r in v4["scenes"][len(base["scenes"]) :]] == PLAN["append"]
    assert [r["name"] for r in read(assets / "turn_dev.json")["clips"]] == PLAN["turn_dev"]
    assert shutil.disk_usage(root).free > 3 * 2**30
    return source, teacher, banks


def command(root, dest, assets, files, device, stage, *, profile=PLAN):
    name, arm, envs, updates, interval = stage
    start = profile["resume_after"]
    source, teacher, banks = files
    args = [
        sys.executable,
        "-B",
        HERE / "train.py",
        root,
        dest / name,
        "--source",
        source,
        "--teacher",
        teacher,
        "--bank",
        banks[arm],
        "--seed",
        profile["seed"],
        "--slip",
        "pressure",
        "--num-envs",
        envs,
        "--iterations",
        updates,
        "--device",
        device,
        "--resume-after",
        start,
    ]
    if interval:
        args.extend(["--review", "--interval", interval, "--turn-dev", assets / "turn_dev.json"])
    return list(map(str, args))


def check_stage(dest, assets, files, device, stage, *, v5=False, profile=PLAN):
    name, arm, envs, updates, interval = stage
    start = profile["resume_after"]
    report = read(dest / name / "report.json")
    manifest = read(files[2][arm] / "manifest.json")
    assert report["passed"] and report["device"] == device and report["environments"] == envs
    assert (
        report["motion_sha256"] == manifest["train_sha256"]
        and report["source_sha256"] == profile["source_sha256"]
    )
    assert report["clips"] == manifest["train_count"] == len(report["samples_per_clip"])
    assert min(report["samples_per_clip"]) > 0 and report["clip_end_count"] > 1
    assert report["seed"] == profile["seed"] and report["slip_mode"] == "pressure"
    assert report["actions"] == 29 and report.get("v5", False) == v5
    assert (report["observations"], report["critic"]) == ((171, 309) if v5 else (167, 305))
    if v5:
        if start == 1550:
            assert report["v6b_arm"] == arm and not report["v6_arm"]
            assert report["native_restore_checked"] and not report["zero_padded_policy_value_adam"]
            assert report["teacher_sha256"] == profile["teacher_sha256"]
            assert report["entry"]["qualified_total"] > 0 and report["entry"]["invalid"] == 0
            assert report["entry_applied"] == (arm == "B")
            if device == "cpu":
                assert report["entry_reset_checked"]
        elif start == 1500:
            assert report["v6_arm"] == arm and not report["zero_padded_policy_value_adam"]
            assert report["native_restore_checked"] and report["teacher_sha256"] == profile["teacher_sha256"]
            assert report["ramp_samples"] > 0 and report["ramp_total"] > 0
            assert (report["ramp_applied"] is True) == (arm == "B")
        else:
            assert report["zero_padded_policy_value_adam"]
        assert report["learned_preview_norm"] > 0 and report["preview_action_delta"] > 1e-7
        assert (
            min(report[k] for k in ("turn_weight_samples", "finish_weight_samples", "excess_slip_samples"))
            > 0
        )
        assert report["iterations_requested"] == updates
        if name == "formal" and report["updates_completed"] != updates:
            assert report["stop_reason"] in ("accepted_dev_twice", "dev_collapse", "dev_plateau")
            assert 0 < report["updates_completed"] < updates and report["updates_completed"] % interval == 0
            updates = report["updates_completed"]
    assert report["self_collision"] and len(report["events"]) == 9 and report["qualified_stances"] > 0
    assert report["invalid_force_samples"] == 0 and report["warm_start_max_action_error"] < 0.002
    assert report["optimizer_restore_checked"] and report["optimizer_states"] == 17
    assert report["first_iteration"] == start + 1 and report["updates_completed"] == updates
    assert (
        report["optimizer_steps_before"] == (start + 1) * 20
        and report["optimizer_steps_after"] == (start + 1 + updates) * 20
    )
    assert report["last_checkpoint"] == f"model_{start + updates}.pt"
    assert report["jit_checked"] and report["reload_and_step"] and report["updated_track_weight_norm"] > 0
    if device == "cpu":
        assert report["max_abs_onnx"] < 0.0001 and report["stance_reset_checked"]
        assert report["no_preview_leak"] and report["clip_terminal_checked"]
    if interval:
        reviews = dest / name / "reviews"
        state = read(reviews / "state.json")
        expected = [
            i for i in range(start + 1, start + updates + 1) if i % interval == 0 or i == start + updates
        ]
        assert [r["iteration"] for r in state["history"]] == expected and state["stop"]
        for i in expected:
            r = reviews / str(i)
            turns = read(r / "turns.json")
            assert turns["manifest_sha256"] == digest(assets / "turn_dev.json")
            assert (
                turns["policy_sha256"] == read(r / "results.json")["policy_sha256"] == digest(r / "policy.pt")
            )
            assert list(turns["results"]) == profile["turn_dev"]
    return report


def cpu_baseline(root, parent, assets, teacher, dest):
    import torch
    from evaluate import evaluate
    from turn_review import review_turns

    torch.set_num_threads(1)
    dev = evaluate(root, teacher, split="dev")
    assert dev == read(parent / f"formal/reviews/{START}/results.json")
    write(dest / "baseline.json", dev)
    turns = review_turns(root, teacher, assets / "turn_dev.json")
    write(dest / "baseline_turns.json", turns)
    print("Baseline turn metrics", turns["summary"], flush=True)


def check_v5_assets(assets):
    plan = read(HERE / "v5.json")
    assert plan["base"] == "v4.json" and digest(assets / "B_bank/manifest.json") == plan["bank_b"]
    for split in ("turn_dev", "blind"):
        assert digest(assets / (split + ".json")) == plan[split]


def main(v5=False):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cpu", "gpu", "validate"])
    for name in ("root", "parent", "assets", "dest"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    root, parent, assets, dest = args.root, args.parent, args.assets, args.dest
    gpu = args.mode != "cpu"
    if args.mode == "gpu":
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        assert (
            uuid.startswith("GPU-")
            and "," not in uuid
            and uuid == read(dest / "task_metadata.json")["gpu_uuids"][0]
        )
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    files = inputs(root, parent, assets)
    device = "cuda:0" if gpu else "cpu"
    stages = (read(HERE / "v5.json") if v5 else PLAN)["gpu" if gpu else "cpu"]
    commands = [command(root, dest, assets, files, device, stage) for stage in stages]
    if v5:
        check_v5_assets(assets)
        for cmd in commands:
            cmd.append("--v5")
    if args.mode == "validate":
        assert stages[:2] == [["gpu_smoke", "B", 128, 16, 0], ["target_scale_probe", "B", 4096, 12, 0]]
        if v5:
            assert stages[2:] == [["formal", "B", 4096, 200, 50]]
        else:
            assert stages[2:] == [["A", "A", 4096, 200, 100], ["B", "B", 4096, 200, 100]]
        for cmd, stage in zip(commands, stages, strict=True):
            assert cmd[cmd.index("--resume-after") + 1] == "1300"
            assert cmd[cmd.index("--bank") + 1] == str(files[2][stage[1]])
            print("Checked", stage, "from", files[0].name)
        write(dest / "gpu_commands.json", commands)
        return
    if gpu:
        assert read(dest / "gpu_commands.json") == commands
        gate = read(dest / "preflight.json")
        assert gate["turn_dev"] == digest(assets / "turn_dev.json") and gate["bank_b"] == digest(
            assets / "B_bank/manifest.json"
        )
    else:
        cpu_baseline(root, parent, assets, files[1], dest)
    for cmd, stage in zip(commands, stages, strict=True):
        print("Starting", stage, "from", files[0].name, flush=True)
        subprocess.run(cmd, check=True)
        report = check_stage(dest, assets, files, device, stage, v5=v5)
        print(
            "Passed",
            stage[0],
            report["last_checkpoint"],
            "minimum samples per clip",
            min(report["samples_per_clip"]),
            flush=True,
        )
    if not gpu:
        write(dest / "smoke_summary.json", {name: read(dest / name / "report.json") for name, *_ in stages})


if __name__ == "__main__":
    main()
