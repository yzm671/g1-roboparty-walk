"""Require verified direct Newton measurements, matched control and entry runs and immutable inputs."""

from pathlib import Path
import argparse

from paired_walk import HERE, PLAN
from v4_bank import digest, read, write
from v4_preflight import verify_runtime, pick
from v6a_run import verify_pair_reports
from v6b_run import PROFILE, PREVIOUS, V5, frozen, verified
from verify_v6b1 import verify as check_direct


def verify(root, base, parent, assets, cpu, dest, checkout):
    prior, cpu_sha, commit = verify_runtime(root, assets, cpu, dest, checkout)
    files = frozen(root, base, parent, assets)
    pair = {s[0]: verified(cpu, assets, files, "cpu", s) for s in PROFILE["cpu"]}
    verify_pair_reports(pair["smoke_A"], pair["smoke_B"], "v6b_arm")
    assert read(cpu / "smoke_summary.json") == pair
    start = files[0].parent
    for kind in ("turns", "results"):
        item = read(cpu / f"start_{kind}.json")
        assert item == read(start / (kind + ".json")) and item["policy_sha256"] == PROFILE["teacher_sha256"]
    probe = Path((cpu / "source_probe").read_text().strip())
    mj = Path((start.parent / "latest_mj").read_text().strip())
    direct = check_direct(probe, mj / "data")
    assert direct == read(cpu / "direct.json") and read(probe / "exit") == 0
    assert direct["forces"]["ankle_only"]["mean_N"] < direct["forces"]["baseline"]["mean_N"]
    signal = read(cpu / "training_signal.json")
    assert signal and all(t.startswith("train") for t in signal)
    for split in ("turn_dev", "blind"):
        spec = read(assets / (split + ".json"))
        assert spec["split"] == split and spec["clips"]
        for row in spec["clips"]:
            assert (
                digest(root / "data" / spec["directory"] / "refs" / (row["name"] + ".npz"))
                == row["ref_sha256"]
            )
    bank = root / "data/g1_multi_v2"
    for row in read(bank / "manifest.json")["scenes"]:
        assert digest(bank / "refs" / (row["name"] + ".npz")) == row["ref_sha256"]
    gate = dict(
        commit=commit,
        upstream=prior["source_commit"],
        unitree=prior["unitree_ros_commit"],
        cpu_commit=cpu_sha,
        cpu=pair,
        profile=PROFILE,
        direct=direct,
        training_signal=signal,
        baseline_1300_sha256=PLAN["source_sha256"],
        baseline_1500_sha256=PREVIOUS["source_sha256"],
        start_1550_sha256=digest(files[0]),
        baseline=read(cpu / "start_results.json"),
        baseline_turns=read(cpu / "start_turns.json"),
        turn_dev=V5["turn_dev"],
        blind=V5["blind"],
        bank_b=V5["bank_b"],
        files={p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh", ".json")},
    )
    write(dest / "preflight.json", gate)
    return gate, files


def main():
    parser = argparse.ArgumentParser()
    for k in ("root", "base", "parent", "assets", "cpu", "dest", "checkout"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    gate, files = verify(**vars(a))
    dest = a.dest
    training = [
        str(HERE / name)
        for name in sorted(gate["files"])
        if name.endswith((".py", ".sh"))
        and not name.startswith("test_")
        and (
            name
            in [
                "train.py",
                "motion.py",
                "stance.py",
                "monitor.py",
                "touchdown.py",
                "touchdown_review.py",
                "paired_walk.py",
                "paired_final.py",
                "v4_bank.py",
                "v4_preflight.py",
                "v5.py",
                "v5_final.py",
                "v6a_run.py",
                "v6a_final.py",
                "turn_review.py",
                "evaluate.py",
                "contact_metrics.py",
                "verify_v6b1.py",
                "audit_contact_mj.py",
                "audit_contact_substeps.py",
                "run_v6b.sh",
            ]
            or name.startswith("v6b_")
        )
    ]
    configs = [
        HERE / f
        for f in (
            "v4.json",
            "v5.json",
            "v6a.json",
            "v6b.json",
            "interface.json",
            "scenes.json",
            "v4_blind.json",
        )
    ]
    configs.extend(
        [
            dest / "gpu_commands.json",
            dest / "preflight.json",
            a.root / "data/g1_multi_v2/manifest.json",
            a.assets / "B_bank/manifest.json",
            a.assets / "turn_dev.json",
            a.assets / "blind.json",
            a.cpu / "direct.json",
        ]
    )
    assert all(p.is_file() for p in configs)
    index, uuid = pick(dest, v5=True)
    meta = dict(
        task_name="G1 V6-B paired touchdown",
        purpose="Restore A1550 independently. B smoke 128x16 and probe 4096x12, then paired 4096x50 with reviews at 1575 and 1600. Only B adds a bounded first-40-ms term.",
        git_commit=gate["commit"],
        upstream_commit=gate["upstream"],
        gpu_indices=[index],
        gpu_uuids=[uuid],
        training_files=training,
        configuration_files=list(map(str, configs)),
        dataset="Unitree G1 29 DoF, LAFAN1, 65 clips at 50 Hz, 201 samples each, seed 43.",
        input_checkpoint=str(files[0]),
        input_sha256=PROFILE["source_sha256"],
        manifest_sha256=gate["bank_b"],
        log_path=str(dest),
    )
    write(dest / "task_metadata.json", meta)
    (dest / "gpu_uuid").write_text(uuid + "\n")
    print("Verified CPU pair, direct constraints and source A1550. Selected GPU", index, uuid, flush=True)


if __name__ == "__main__":
    main()
