"""Validate CPU evidence against the archived code, choose a single GPU and describe the paired run."""

import argparse
from pathlib import Path
import shutil
import statistics
import subprocess
import time

from paired_walk import HERE, PLAN, check_stage, inputs
from v4_bank import digest, read, write


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def verify_runtime(root, assets, cpu, dest, checkout, *, allow_packaging=False):
    assert HERE == dest / "code"
    assert read(cpu / "exit") == read(assets / "build.exit") == read(assets / "blind.exit") == 0
    assert (cpu / "tests.log").read_text().strip().endswith("OK")
    assert shutil.disk_usage(root).free > 3 * 2**30
    prior = read(root / "outputs/g1_contact_audit/training_gate.json")
    assert prior["passing_full_cpu"]
    for path, revision in [
        ("repo", prior["source_commit"]),
        ("repo/robolab", "594049c69eba77c4193a4d8984285ec89460ba8a"),
        ("repo/rsl_rl", "9fb0cc653bc306c5c19288d0f72a8bfbfe459a74"),
    ]:
        assert git(root / path, "rev-parse", "HEAD") == revision
        assert not git(root / path, "status", "--porcelain", "--untracked-files=no")
    assert git(root / "data/g1_walk_pilot/unitree_ros", "rev-parse", "HEAD") == prior["unitree_ros_commit"]
    for path, expected in prior["files"].items():
        if not path.startswith("tmp/"):
            assert digest(root / path) == expected, path
    cpu_sha = (cpu / "commit").read_text().strip()
    commit = git(checkout, "rev-parse", "HEAD")
    assert not git(checkout, "status", "--porcelain")
    # Packaging code may be added after the smoke test. Verify the actual training tree byte for byte.
    for path in git(checkout, "ls-tree", "--name-only", cpu_sha).splitlines():
        if allow_packaging and path == "v4_preflight.py":
            continue  # Registration only, never imported by the smoke or PPO runner.
        if path.endswith((".py", ".json")):
            assert git(checkout, "rev-parse", cpu_sha + ":" + path) == git(
                checkout, "hash-object", HERE / path
            ), path
    return prior, cpu_sha, commit


def verify(root, parent, assets, cpu, dest, checkout, control=None):
    v5 = control is not None
    profile = read(HERE / "v5.json") if v5 else PLAN
    prior, cpu_sha, commit = verify_runtime(root, assets, cpu, dest, checkout, allow_packaging=v5)
    files = inputs(root, parent, assets)
    checked = {}
    for stage in profile["cpu"]:
        checked[stage[0]] = check_stage(cpu, assets, files, "cpu", stage, v5=v5)
    if v5:
        from paired_walk import check_v5_assets

        check_v5_assets(assets)
        assert profile["cpu"] == [["smoke", "B", 80, 6, 4]]
        assert read(control / "exit_code") == read(control / "final_status") == 0
        old = read(control / "preflight.json")
        assert old["commit"] == profile["control_commit"] and old["profile"] == PLAN
        for key in ("bank_b", "blind", "turn_dev"):
            assert old[key] == profile[key]
        assert old["baseline_turns"] == read(cpu / "baseline_turns.json")
        assert old["baseline"] == read(cpu / "baseline.json")
        previous = check_stage(control, assets, files, "cuda:0", PLAN["gpu"][-1])
        for key in ("seed", "resume_learning_rate", "source_sha256", "motion_sha256", "events"):
            assert previous[key] == checked["smoke"][key], key
        write(
            dest / "control.json",
            dict(
                commit=old["commit"],
                folder=str(control),
                paired_sha256=digest(control / "final/paired.json"),
                regression_sha256=digest(control / "final/regression.json"),
            ),
        )
    else:
        assert checked["smoke_A"]["resume_learning_rate"] == checked["smoke_B"]["resume_learning_rate"]
    assert read(cpu / "baseline.json") == read(parent / "formal/reviews/1300/results.json")
    assert read(cpu / "baseline_turns.json")["manifest_sha256"] == digest(assets / "turn_dev.json")
    assert read(cpu / "baseline_turns.json")["policy_sha256"] == PLAN["teacher_sha256"]
    for split in ("turn_dev", "blind"):
        spec = read(assets / (split + ".json"))
        assert spec["split"] == split and spec["clips"]
        for r in spec["clips"]:
            assert (
                digest(root / "data" / spec["directory"] / "refs" / (r["name"] + ".npz")) == r["ref_sha256"]
            )
    for row in read(files[2]["A"] / "manifest.json")["scenes"]:
        assert digest(files[2]["A"] / "refs" / (row["name"] + ".npz")) == row["ref_sha256"]
    hashes = {p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh", ".json")}
    gate = dict(
        commit=commit,
        upstream=prior["source_commit"],
        unitree=prior["unitree_ros_commit"],
        cpu_commit=cpu_sha,
        cpu=checked,
        profile=profile,
        baseline=read(cpu / "baseline.json"),
        baseline_turns=read(cpu / "baseline_turns.json"),
        turn_dev=digest(assets / "turn_dev.json"),
        blind=digest(assets / "blind.json"),
        bank_b=digest(assets / "B_bank/manifest.json"),
        files=hashes,
    )
    write(dest / "preflight.json", gate)
    print("CPU checks passed, frozen training inputs verified", commit, flush=True)
    return gate


def pick(dest, v5=False):
    samples = {}
    for n in range(5):
        text = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        for line in text.splitlines():
            idx, uuid, free, util = map(str.strip, line.split(","))
            samples.setdefault(uuid, dict(index=int(idx), free=[], util=[]))
            samples[uuid]["free"].append(int(free))
            samples[uuid]["util"].append(int(util))
        if n < 4:
            time.sleep(2)
    write(dest / "samples.json", samples)
    candidates = []
    for uuid, row in samples.items():
        free = min(row["free"])
        util = statistics.fmean(row["util"])
        print("GPU", row["index"], "min free MiB", free, "avg util %", round(util, 1), flush=True)
        if len(row["free"]) == 5 and free >= 20000 and util <= 45:
            candidates.append((v5 and free < 28000, util, -free, row["index"], uuid))
    if not candidates:
        raise SystemExit("No low-load device with sufficient memory in the current sample.")
    _, _, _, index, uuid = min(candidates)
    return index, uuid


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "parent", "assets", "cpu", "dest", "checkout"):
        p.add_argument(k, type=Path)
    p.add_argument("--control", type=Path, help="V4 reference run for V5")
    a = p.parse_args()
    v5 = a.control is not None
    gate = verify(a.root, a.parent, a.assets, a.cpu, a.dest, a.checkout, a.control)
    index, uuid = pick(a.dest, v5=v5)
    training = [
        "paired_walk.py",
        "train.py",
        "motion.py",
        "stance.py",
        "monitor.py",
        "evaluate.py",
        "turn_review.py",
        "v4_bank.py",
        "run_v5.sh" if v5 else "run_pair.sh",
    ]
    configs = [HERE / f for f in ("v4.json", "interface.json", "scenes.json", "v4_blind.json")]
    configs.extend(
        [
            a.dest / "gpu_commands.json",
            a.dest / "preflight.json",
            a.root / "data/g1_multi_v2/manifest.json",
            a.assets / "B_bank/manifest.json",
            a.assets / "turn_dev.json",
            a.assets / "blind.json",
        ]
    )
    if v5:
        training.extend(["v5.py", "v5_run.py", "v5_final.py"])
        configs.extend([HERE / "v5.json", a.dest / "control.json"])
    metadata = dict(
        task_name="G1 29 DoF V4 paired turn coverage",
        purpose="Pressure PPO from V3 1300, two independent 200-update runs with seed 43, checkpoint every 100. GPU smoke 128x16 and probe 4096x12 first.",
        git_commit=gate["commit"],
        upstream_commit=gate["upstream"],
        gpu_indices=[index],
        gpu_uuids=[uuid],
        training_files=[str(HERE / name) for name in training],
        configuration_files=list(map(str, configs)),
        dataset="LAFAN1 50 Hz 201 frames. A = 60 walks. B = 60 + 5 reversals. Original walk, four dev and three turn dev for monitoring.",
        input_checkpoint=str(a.parent / "formal/ppo/model_1300.pt"),
        input_sha256=PLAN["source_sha256"],
        manifest_sha256=PLAN["original_manifest_sha256"],
        bank_b_sha256=gate["bank_b"],
        log_path=str(a.dest),
    )
    if v5:
        metadata.update(
            task_name="G1 29 DoF V5 tracking and stance",
            purpose="Resume V3 1300 with post-step tracking, velocity preview and stance excess cost. GPU smoke 128x16, probe 4096x12, formal up to 4096x200, review every 50.",
            dataset="LAFAN1, V4 B bank, 60 walks + 5 reversals. Seed 43. Monitor original, four dev and three turn dev.",
            manifest_sha256=gate["bank_b"],
        )
    write(a.dest / "task_metadata.json", metadata)
    (a.dest / "gpu_uuid").write_text(uuid + "\n")
    print("Selected GPU", index, uuid, flush=True)


if __name__ == "__main__":
    main()
