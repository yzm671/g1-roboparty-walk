"""Two updates per stage. Stop on any original walk or completion regression."""

import os
from pathlib import Path
import subprocess
import sys

from paired_walk import HERE
from v4_bank import read, write, digest
from v4_preflight import verify_runtime, pick
from v14_cpu import CPU, GPU, PIN, command, inputs, regression, replay, verified


def evidence(root, base, parent, assets, cpu):
    assert read(cpu / "exit") == 0
    build = Path((cpu / "build_path").read_text().strip())
    files = inputs(root, base, parent, assets, build)
    smoke = verified(cpu, assets, files, "cpu", CPU)
    assert smoke == read(cpu / "smoke_summary.json")
    ref = read(cpu / "baseline.json")
    assert ref["walk"] == read(files[1].parent / "results.json") and ref["turns"] == read(
        files[1].parent / "turns.json"
    )
    assert not ref["pause"] and ref["dev"]["completed_turns"] == 3
    return build, files, smoke


def prepare(root, base, parent, assets, cpu, dest, checkout):
    prior, cpu_sha, commit = verify_runtime(root, assets, cpu, dest, checkout)
    build, files, smoke = evidence(root, base, parent, assets, cpu)
    snapshots = {p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".py", ".json", ".sh")}
    gate = dict(
        commit=commit,
        upstream=prior["source_commit"],
        cpu_commit=cpu_sha,
        files=snapshots,
        cpu=smoke,
        stages=GPU,
        build=str(build),
        pin=PIN,
        start=digest(files[0]),
        reference=digest(cpu / "baseline.json"),
    )
    write(dest / "preflight.json", gate)
    write(dest / "gpu_commands.json", [command(root, dest, assets, files, "cuda:0", s) for s in GPU])
    pick(dest, v5=True)
    ready = [
        (max(x["util"]), -min(x["free"]), x["index"], uid)
        for uid, x in read(dest / "samples.json").items()
        if len(x["free"]) == len(x["util"]) == 5 and min(x["free"]) > 32000 and max(x["util"]) <= 20
    ]
    if not ready:
        raise SystemExit("No low-load GPU with over 32000 MiB free across all five samples")
    _, _, index, uuid = min(ready)
    configs = [HERE / n for n in snapshots if n.endswith(".json")]
    configs += [
        dest / "preflight.json",
        dest / "gpu_commands.json",
        build / "bank/manifest.json",
        build / "build.json",
        assets / "turn_dev.json",
        cpu / "baseline.json",
        cpu / "smoke_summary.json",
    ]
    meta = dict(
        task_name="G1 V14 repaired motion pilot",
        purpose="A1550 native restore. 128x2 smoke, regression gate, independent 512x2 pilot only. No formal training.",
        git_commit=commit,
        upstream_commit=gate["upstream"],
        gpu_indices=[index],
        gpu_uuids=[uuid],
        training_files=[
            str(HERE / n) for n in snapshots if n.endswith((".py", ".sh")) and not n.startswith("test_")
        ],
        configuration_files=list(map(str, configs)),
        dataset="G1 29 DoF V14, 79 training clips, 50 Hz, seed 43.",
        input_checkpoint=str(files[0]),
        input_sha256=gate["start"],
        manifest_sha256=PIN["manifest_sha256"],
        log_path=str(dest),
    )
    write(dest / "task_metadata.json", meta)
    (dest / "gpu_uuid").write_text(uuid + "\n")
    print("Verified V14 CPU evidence, code and pilot commands. GPU", index, uuid, flush=True)


def gpu(root, base, parent, assets, cpu, dest):
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    assert (
        uuid.startswith("GPU-")
        and "," not in uuid
        and read(dest / "task_metadata.json")["gpu_uuids"] == [uuid]
    )
    build, files, smoke = evidence(root, base, parent, assets, cpu)
    gate = read(dest / "preflight.json")
    assert (
        gate["build"] == str(build) and gate["stages"] == GPU and gate["pin"] == PIN and gate["cpu"] == smoke
    )
    assert gate["reference"] == digest(cpu / "baseline.json")
    cmds = [command(root, dest, assets, files, "cuda:0", s) for s in GPU]
    assert cmds == read(dest / "gpu_commands.json")
    results = {}
    for cmd, stage in zip(cmds, GPU, strict=True):
        print("Restoring A1550", stage, flush=True)
        subprocess.run(cmd, cwd=dest, check=True)
        row = verified(dest, assets, files, "cuda:0", stage)
        results[stage[0]] = row
        write(dest / "stages.json", results)
        print("Verified", stage[0], row["last_checkpoint"], flush=True)
        reason = regression(dest, stage)
        if reason:
            write(dest / "paused.json", dict(stage=stage[0], **reason))
            print("Regression gate stopped the run", reason, flush=True)
            break


def final(root, base, parent, assets, cpu, dest):
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and read(dest / "exit_code") == 0
    build, files, _ = evidence(root, base, parent, assets, cpu)
    stages = read(dest / "stages.json")
    stage = GPU[-1] if "pilot" in stages else GPU[0]
    report = verified(dest, assets, files, "cuda:0", stage)
    assert report == stages[stage[0]]
    ref = read(cpu / "baseline.json")
    assert digest(cpu / "baseline.json") == read(dest / "preflight.json")["reference"]
    pilot = replay(root, assets, build, dest / stage[0] / "ppo/exported/policy.pt")
    write(dest / (stage[0] + "_eval.json"), pilot)
    assert list(ref["diagnostic"]) == list(pilot["diagnostic"])
    paired = [
        name for name, r in ref["diagnostic"].items() if r["success"] and pilot["diagnostic"][name]["success"]
    ]

    def summary(row):
        return dict(
            dev=row["dev"],
            completed=row["complete"],
            total=row["total"],
            paired_contacts=sum(row["diagnostic"][k]["self_contact_samples"] for k in paired),
            paired_samples=sum(row["diagnostic"][k]["samples"] for k in paired),
            failed=[k for k, v in row["diagnostic"].items() if not v["success"]],
        )

    comparison = dict(
        A1550=summary(ref),
        evaluated_stage=stage[0],
        candidate=summary(pilot),
        paired=paired,
        stopped_by=regression(dest, stage),
        formal=False,
        checkpoint=report["last_checkpoint"],
    )
    write(dest / "comparison.json", comparison)
    print(comparison, flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "gpu": gpu, "final": final}[sys.argv[1]](*map(Path, sys.argv[2:]))
