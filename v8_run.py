"""A single V8 crossover continuation with a fixed ceiling and post-release CPU regression."""

import os
from pathlib import Path
import subprocess
import sys
from paired_walk import HERE, check_stage
from v4_bank import digest, read, write
from v4_preflight import verify_runtime, pick
from v6b_run import frozen, make_command, verified, PROFILE
from v8_cpu import CPU
from v7_run import replacements

STAGES = [
    ["gpu_smoke", "A", 128, 16, 0],
    ["target_scale_probe", "A", 4096, 12, 0],
    ["formal", "A", 4096, 25, 25],
]


def prepare(root, base, parent, assets, cpu, dest, checkout):
    prior, cpu_sha, commit = verify_runtime(root, assets, cpu, dest, checkout)
    files = frozen(root, base, parent, assets)
    smoke = verified(cpu, assets, files, "cpu", CPU)
    assert smoke == read(cpu / "smoke_summary.json")
    baseline = read(cpu / "baseline.json")
    assert baseline["events"] == smoke["crossing"]["events"]
    assert baseline["teacher_sha"] == digest(files[1]) and baseline["train_sha"] == PROFILE["train_sha256"]
    assert baseline["xml_sha"] == digest(
        root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    )
    assert smoke["crossing"]["steps"] == 144 and not smoke["crossing"]["invalid"]
    assert "physics_slip" not in smoke and not smoke["entry_applied"]
    assert all(sum(v) > 0 for v in smoke["crossing"]["draws_left_right"])
    audit = Path((root / "outputs/g1_v7/latest_audit").read_text().strip())
    assert read(audit / "exit") == 0
    ref = read(audit / "reference.json")
    assert len(ref) == 9 and len(replacements(ref)) == 2
    assert (audit / "commit").read_text().strip() == "00a39cd3dd873964a15215ad601a04093b430d89"
    for name, row in ref.items():
        assert row["seeded_sha"] == digest(audit / (name + ".npz"))
        assert row["old_sha"] == digest(root / "data/g1_multi_v2/refs" / (name + ".npz"))
    control = Path((root / "outputs/g1_v6b/latest_run").read_text().strip())
    assert read(control / "exit_code") == read(control / "final_status") == 0
    check_stage(control, assets, files, "cuda:0", PROFILE["gpu"][2], v5=True, profile=PROFILE)
    snapshots = {p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".py", ".json", ".sh")}
    gate = dict(
        commit=commit,
        upstream=prior["source_commit"],
        cpu_commit=cpu_sha,
        files=snapshots,
        cpu=smoke,
        restart=baseline["summary"],
        stages=STAGES,
        audit=str(audit),
        reference_sha=digest(audit / "reference.json"),
        control=str(control),
        start=PROFILE["source_sha256"],
        train=PROFILE["train_sha256"],
    )
    write(dest / "preflight.json", gate)
    write(dest / "gpu_commands.json", [command(root, dest, assets, files, s) for s in STAGES])
    pick(dest, v5=True)
    samples = read(dest / "samples.json")
    ready = [
        (-min(x["free"]), x["index"], uid)
        for uid, x in samples.items()
        if len(x["free"]) == 5 and min(x["free"]) > 40000 and max(x["util"]) == 0
    ]
    if not ready:
        raise SystemExit("No idle GPU above 40000 MiB")
    _, index, uuid = min(ready)
    configs = [HERE / name for name in snapshots if name.endswith(".json")]
    configs.extend(
        [
            dest / "preflight.json",
            dest / "gpu_commands.json",
            assets / "B_bank/manifest.json",
            assets / "turn_dev.json",
            cpu / "baseline.json",
            cpu / "smoke_summary.json",
        ]
    )
    meta = dict(
        task_name="G1 V8 crossover starts",
        purpose="Restore A1550 before each stage. 128x16 smoke, 4096x12 probe and a single 4096x25 continuation with signed ankle tracking, 100/200/400 ms curriculum.",
        git_commit=commit,
        upstream_commit=gate["upstream"],
        gpu_indices=[index],
        gpu_uuids=[uuid],
        training_files=[
            str(HERE / name)
            for name in snapshots
            if name.endswith((".py", ".sh")) and not name.startswith("test_")
        ],
        configuration_files=list(map(str, configs)),
        dataset="G1 29 DoF, 65 LAFAN1 training clips, 50 Hz, seed 43.",
        input_checkpoint=str(files[0]),
        input_sha256=gate["start"],
        manifest_sha256=smoke["manifest_sha256"],
        log_path=str(dest),
    )
    write(dest / "task_metadata.json", meta)
    (dest / "gpu_uuid").write_text(uuid + "\n")
    print("Verified CPU crossover events, smoke and source. GPU", index, uuid, flush=True)


def command(root, dest, assets, files, stage):
    return make_command(root, dest, assets, files, "cuda:0", stage) + ["--crossing"]


def probe_gate(probe):
    rows = probe["results"]
    assert set(rows) == {"original", "dev_00", "dev_01", "dev_02", "dev_03"}
    failed = [name for name, row in rows.items() if not row["success"]]
    if failed:
        return dict(reason="early_termination", clips=failed)
    original = rows["original"]
    if not original["pass"]:
        exceeded = {
            k: original[k]
            for k, limit in probe["limits"].items()
            if original[k] is None or original[k] > limit
        }
        return dict(reason="original_walk_regression", exceeded=exceeded, limits=probe["limits"])
    return None


def gpu(root, base, parent, assets, dest):
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    assert (
        uuid.startswith("GPU-")
        and "," not in uuid
        and read(dest / "task_metadata.json")["gpu_uuids"] == [uuid]
    )
    files = frozen(root, base, parent, assets)
    cmds = [command(root, dest, assets, files, s) for s in STAGES]
    assert cmds == read(dest / "gpu_commands.json") and read(dest / "preflight.json")["stages"] == STAGES
    results = {}
    for stage, cmd in zip(STAGES, cmds, strict=True):
        name = stage[0]
        print("Restoring A1550", stage, flush=True)
        subprocess.run(cmd, check=True)
        report = check_stage(dest, assets, files, "cuda:0", stage, v5=True, profile=PROFILE)
        sensor = report["crossing"]
        assert sensor["events"] == read(dest / "preflight.json")["cpu"]["crossing"]["events"]
        assert sensor["steps"] == stage[3] * 24 and sensor["invalid"] == 0
        assert all(min(v) > 0 for v in sensor["draws_left_right"]) and "physics_slip" not in report
        assert report["first_iteration"] == 1551 and not report["entry_applied"]
        results[name] = report
        write(dest / "stages.json", results)
        if name == "target_scale_probe":
            import torch
            from evaluate import evaluate

            torch.set_num_threads(1)
            probe = evaluate(root, dest / name / "ppo/exported/policy.pt", "dev", "v5")
            write(dest / "probe_dev.json", probe)
            pause = probe_gate(probe)
            if pause:
                write(dest / "paused.json", dict(stage=name, **pause))
                print("Stopped before formal training", pause, flush=True)
                break
        print("Passed", name, report["last_checkpoint"], sensor, flush=True)
        if (dest / "paused.json").exists():
            break


def final(root, base, parent, assets, dest):
    import torch
    from v6a_final import metrics, compare
    from v5_final import regression
    from evaluate import evaluate, simulate, INTERFACE
    from touchdown_review import replay
    from v8_review import inspect_clip, compare_crossing
    from v8_audit import restart

    torch.set_num_threads(1)
    assert not torch.cuda.is_available() and read(dest / "exit_code") == 0
    gate = read(dest / "preflight.json")
    assert read(dest / "stages.json")["formal"]["last_checkpoint"] == "model_1575.pt"
    audit = Path(gate["audit"])
    assert digest(audit / "reference.json") == gate["reference_sha"]
    targets = read(audit / "reference.json")
    teacher = frozen(root, base, parent, assets)[1]
    out = dest / "final"
    out.mkdir(exist_ok=True)
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    rows = {}
    for label, policy in [
        ("A1550", teacher),
        ("control1575", Path(gate["control"]) / "A/reviews/1575/policy.pt"),
        ("V8_1575", dest / "formal/reviews/1575/policy.pt"),
    ]:
        walk = read(policy.parent / "results.json")
        turns = read(policy.parent / "turns.json")
        assert digest(policy) == walk["policy_sha256"] == turns["policy_sha256"]
        nominal = metrics(walk, turns)
        dense = replay(root, policy, "dev", walk)
        write(out / (label + "_500hz.json"), dense)
        noisy = evaluate(root, policy, "dev", "v5", PROFILE["seed"])
        write(out / (label + "_perturbed.json"), noisy)
        item = dict(policy=str(policy), sha256=digest(policy), original=walk["results"]["original"])
        legacy = regression(root, assets, out, label, item)
        # Keep the archived inputs byte-identical wherever the IK did not change.
        corrected = read(out / (label + "_test.json"))
        actor = torch.jit.load(str(policy), map_location="cpu").eval()
        starts = restart(root, assets, actor)
        assert starts["events"] == gate["cpu"]["crossing"]["events"]
        if label == "A1550":
            assert starts["summary"] == gate["restart"]
        write(out / (label + "_restarts.json"), starts)
        cross = dict(restart=starts["summary"])
        for scene in ("dev_00", "dev_02"):
            result = inspect_clip(root, actor, scene)
            assert result["metrics"] == walk["results"][scene]
            cross[scene] = result
        write(out / (label + "_crossing.json"), cross)
        print("Crossover", label, cross["restart"], cross["dev_00"].get("summary"), flush=True)
        changes = []
        for name in replacements(targets):
            r = targets[name]
            f = audit / (name + ".npz")
            assert digest(f) == r["seeded_sha"]
            changes.append(name)
            corrected["results"][name] = simulate(actor, read(INTERFACE), asset, f, "v5")
        corrected.update(split="test_seeded_v7", replaced=changes, reference_sha=gate["reference_sha"])
        write(out / (label + "_test_seeded_v7.json"), corrected)
        rows[label] = dict(
            metrics=nominal,
            crossing=cross,
            legacy=legacy,
            policy=str(policy),
            sha256=digest(policy),
            peaks={k: r.get("high_peak_cm") for k, r in dense.items()},
        )
    checks = {}
    for label in ("A1550", "control1575"):
        checks[label] = compare(rows[label]["metrics"], rows["V8_1575"]["metrics"])
        checks[label]["crossing"] = compare_crossing(rows[label]["crossing"], rows["V8_1575"]["crossing"])
        checks[label]["high_peak_lower"] = all(
            rows["V8_1575"]["peaks"][k] is not None
            and rows[label]["peaks"][k] is not None
            and rows["V8_1575"]["peaks"][k] < rows[label]["peaks"][k]
            for k in ("dev_00", "dev_02")
        )
        checks[label]["all_checks"] = checks[label]["improved"] and all(checks[label]["crossing"].values())
    write(out / "summary.json", dict(rows=rows, checks=checks, keep_baseline=True))
    print("V8 stopped at the fixed budget. See final/summary.json", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "gpu": gpu, "final": final}[sys.argv[1]](*map(Path, sys.argv[2:]))
