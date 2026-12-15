"""Validate one immutable motion bank through the actual Newton training path."""

from pathlib import Path
import os
import sys
import subprocess
from paired_walk import HERE, check_stage
from v4_bank import digest, read, write
from v6b_run import PROFILE, V5, make_command, frozen

PIN = read(HERE / "v14.json")
CPU = ["smoke", "A", 128, 2, 2]
GPU = [["gpu_smoke", "A", 128, 2, 2], ["pilot", "A", 512, 2, 2]]


def inputs(root, base, parent, assets, build):
    source, teacher, _ = frozen(root, base, parent, assets)
    gate = read(build / "build.json")
    assert read(build / "exit") == 0 and gate["passed"] and gate["audit_hz"] == 500
    assert gate["checked_poses"] + gate["checked_interpolated"] == PIN["clips"] * 2001
    assert gate["final_collisions"] == 0 and gate["expanded"]["clips"] == PIN["clips"]
    bank = build / "bank"
    for name in ("manifest", "train"):
        k = name + "_sha256"
        file = bank / ("manifest.json" if name == "manifest" else "train.npz")
        assert digest(file) == gate[k] == PIN[k]
    manifest = read(bank / "manifest.json")
    assert manifest["parent_manifest_sha256"] == V5["bank_b"]
    assert manifest["parent_train_sha256"] == PROFILE["train_sha256"]
    assert manifest["audit_sha256"] == digest(build / "audit.json")
    records = read(build / "audit.json")
    train = [x for x in manifest["scenes"] if x["split"] == "train"]
    assert [x["name"] for x in train] == list(records) and len(train) == PIN["clips"]
    assert all(not x["after"]["pairs"] for x in records.values())
    assert [x for x in manifest["scenes"] if x["split"] != "train"] == [
        x for x in read(assets / "B_bank/manifest.json")["scenes"] if x["split"] != "train"
    ]
    for row in train:
        assert digest(build / "refs" / (row["name"] + ".npz")) == row["ref_sha256"]
    return source, teacher, dict(A=bank)


def command(root, dest, assets, files, device, stage):
    return make_command(root, dest, assets, files, device, stage) + ["--v14"]


def verified(dest, assets, files, device, stage):
    report = check_stage(dest, assets, files, device, stage, v5=True, profile=PROFILE)
    assert report["manifest_sha256"] == PIN["manifest_sha256"]
    assert report["motion_sha256"] == PIN["train_sha256"] and report["clips"] == PIN["clips"]
    assert report["first_iteration"] == 1551 and report["optimizer_steps_before"] == 31020
    assert not report["entry_applied"] and "crossing" not in report and "physics_slip" not in report
    if device == "cpu":
        assert regression(dest, stage) is None, (
            "CPU smoke regressed on the original walk or development clips"
        )
    return report


def regression(dest, stage):
    from v8_run import probe_gate

    folder = dest / stage[0] / "reviews" / str(PROFILE["resume_after"] + stage[3])
    walk = read(folder / "results.json")
    turns = read(folder / "turns.json")
    if turns["summary"]["complete"] != 3:
        return dict(reason="turn_termination")
    return probe_gate(walk)


def replay(root, assets, build, policy):
    import torch
    from evaluate import INTERFACE, simulate, evaluate
    from turn_review import review_turns
    from v6a_final import metrics
    from v8_audit import model
    from v8_review import Trace
    from v8_run import probe_gate

    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    walk = evaluate(root, policy, "dev", "v5")
    turns = review_turns(root, policy, assets / "turn_dev.json", extended="v5")
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    audit = read(build / "audit.json")
    clips = {}
    for i, (name, info) in enumerate(audit.items()):
        if i < 65 and not any(e[2] for e in info["events"]["crossing"]):
            continue
        tap = Trace()
        result = simulate(
            actor, read(INTERFACE), model(root), build / "refs" / (name + ".npz"), "v5", substep_observer=tap
        )
        clips[name] = dict(
            **result, samples=len(tap.self_contact), self_contact_samples=sum(tap.self_contact)
        )
    return dict(
        walk=walk,
        turns=turns,
        dev=metrics(walk, turns),
        pause=probe_gate(walk),
        diagnostic=clips,
        complete=sum(v["success"] for v in clips.values()),
        total=len(clips),
        self_contact_samples=sum(v["self_contact_samples"] for v in clips.values()),
    )


def run(root, base, parent, assets, build, dest):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    files = inputs(root, base, parent, assets, build)
    (dest / "build_path").write_text(str(build) + "\n")
    cmd = command(root, dest, assets, files, "cpu", CPU)
    write(dest / "command.json", cmd)
    print("Geometry and hashes passed. CPU Newton", CPU, flush=True)
    with (dest / "smoke.log").open("w") as log:
        subprocess.run(cmd, cwd=dest, check=True, stdout=log, stderr=subprocess.STDOUT)
    result = verified(dest, assets, files, "cpu", CPU)
    write(dest / "smoke_summary.json", result)
    print("Newton passed. Replaying frozen A1550.", flush=True)
    ref = replay(root, assets, build, files[1])
    write(dest / "baseline.json", ref)
    assert ref["walk"] == read(files[1].parent / "results.json") and ref["turns"] == read(
        files[1].parent / "turns.json"
    )
    assert not ref["pause"] and ref["dev"]["completed_turns"] == 3
    print(
        "A1550 dev replicated", ref["dev"], "training diagnostics", ref["complete"], ref["total"], flush=True
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
