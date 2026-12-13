"""Check the CPU pair and the archived V6-A training tree before registration."""

import argparse
from pathlib import Path

from v4_bank import digest, read, write
from v4_preflight import pick, verify_runtime
from v6a_run import HERE, PROFILE, V5, frozen, verified, verify_pair_reports
from paired_walk import PLAN


def verify(root, base, parent, assets, cpu, dest, checkout):
    prior, cpu_sha, commit = verify_runtime(root, assets, cpu, dest, checkout, allow_packaging=True)
    files = frozen(root, base, parent, assets)
    pair = {stage[0]: verified(cpu, assets, files, "cpu", stage) for stage in PROFILE["cpu"]}
    verify_pair_reports(pair["smoke_A"], pair["smoke_B"])
    assert pair == read(cpu / "smoke_summary.json")
    source = parent / "formal/reviews/1500"
    for kind in ("turns", "results"):
        reference = read(cpu / f"start_{kind}.json")
        assert reference == read(source / (kind + ".json"))
        assert reference["policy_sha256"] == PROFILE["teacher_sha256"]
    for split in ("turn_dev", "blind"):
        spec = read(assets / (split + ".json"))
        assert spec["split"] == split and spec["clips"]
        for row in spec["clips"]:
            path = root / "data" / spec["directory"] / "refs" / (row["name"] + ".npz")
            assert digest(path) == row["ref_sha256"]
    original = root / "data/g1_multi_v2"
    for row in read(original / "manifest.json")["scenes"]:
        assert digest(original / "refs" / (row["name"] + ".npz")) == row["ref_sha256"]
    gate = dict(
        commit=commit,
        upstream=prior["source_commit"],
        unitree=prior["unitree_ros_commit"],
        cpu_commit=cpu_sha,
        cpu=pair,
        profile=PROFILE,
        baseline_1300_sha256=PLAN["source_sha256"],
        start_1500_sha256=digest(files[0]),
        baseline=read(cpu / "start_results.json"),
        baseline_turns=read(cpu / "start_turns.json"),
        turn_dev=V5["turn_dev"],
        blind=V5["blind"],
        bank_b=V5["bank_b"],
        files={p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh", ".json")},
    )
    write(dest / "preflight.json", gate)
    print(
        "CPU pair verified. Identical 1500 policy, optimizer, seed, bank and sampling start.",
        commit,
        flush=True,
    )
    return gate


def main():
    parser = argparse.ArgumentParser()
    for key in ("root", "base", "parent", "assets", "cpu", "dest", "checkout"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    gate = verify(**vars(args))
    dest = args.dest
    training = [
        "paired_walk.py",
        "v6a_run.py",
        "v6a_preflight.py",
        "v6a_final.py",
        "v4_preflight.py",
        "train.py",
        "motion.py",
        "stance.py",
        "v5.py",
        "v6_cost.py",
        "monitor.py",
        "evaluate.py",
        "turn_review.py",
        "v4_bank.py",
        "run_v6a.sh",
        "paired_final.py",
        "v5_final.py",
    ]
    configs = [
        HERE / f for f in ("v4.json", "v5.json", "v6a.json", "interface.json", "scenes.json", "v4_blind.json")
    ]
    configs += [
        dest / "gpu_commands.json",
        dest / "preflight.json",
        args.root / "data/g1_multi_v2/manifest.json",
        args.assets / "B_bank/manifest.json",
        args.assets / "turn_dev.json",
        args.assets / "blind.json",
    ]
    assert all((HERE / name).is_file() for name in training) and all(path.is_file() for path in configs)
    index, uuid = pick(dest, v5=True)
    metadata = dict(
        task_name="G1 V6-A paired stance slip",
        purpose="Native PPO 1500, V5 control vs incremental stance cost. B smoke 128x16 and probe 4096x12, then independent 4096x50 A and B, review every 25.",
        git_commit=gate["commit"],
        upstream_commit=gate["upstream"],
        gpu_indices=[index],
        gpu_uuids=[uuid],
        training_files=[str(HERE / name) for name in training],
        configuration_files=list(map(str, configs)),
        dataset="G1 29 DoF, LAFAN1 65 clips, 201 frames at 50 Hz, same bank and seed 43 in both arms.",
        input_checkpoint=str(args.parent / "formal/ppo/model_1500.pt"),
        input_sha256=PROFILE["source_sha256"],
        manifest_sha256=gate["bank_b"],
        log_path=str(dest),
    )
    write(dest / "task_metadata.json", metadata)
    (dest / "gpu_uuid").write_text(uuid + "\n")
    print("Selected GPU", index, uuid, flush=True)


if __name__ == "__main__":
    main()
