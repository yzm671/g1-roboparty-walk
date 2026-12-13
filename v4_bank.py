"""Freeze independent G1 turn evaluation windows and append five training clips to a private bank."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
FIXED = {"fps", "quaternion_order", "joint_names", "body_names"}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distinct(row, others):
    # Exclude even simultaneous takes by another actor, including 60 warmup and 121 motion frames.
    for old in others:
        if old["source"].split("_")[0] == row["source"].split("_")[0]:
            assert abs(row["start"] - old["start"]) >= 181, (row["name"], old["name"])


def blind(root, output, base, previous):
    from analyze_review import load

    plan = read(HERE / "v4_blind.json")
    occupied = base["scenes"] + previous["clips"]
    for name, src, start in plan:
        assert src.endswith("_subject5") and name.startswith("blind_")
        item = dict(name=name, source=src + ".bvh", start=start)
        distinct(item, occupied)
        occupied.append(item)
    work = Path(tempfile.mkdtemp(prefix="g1_candidate_v4_", dir=root / "data"))
    print("Blind references", work, flush=True)
    (work / "refs").mkdir()
    for name in ("ik.py", "prepare.py", "quality.py"):
        shutil.copyfile(HERE / name, work / name)
    write(work / "scenes.json", plan)
    env = dict(os.environ, MULTI_DATA=str(work), CUDA_VISIBLE_DEVICES="")
    subprocess.run([env["GMR_PYTHON"], "-IB", work / "ik.py"], env=env, check=True)
    subprocess.run([sys.executable, "-B", work / "prepare.py", "--screen-only"], env=env, check=True)
    from probe_candidates import turning

    selected = []
    for row in read(work / "quality.json"):
        name = row["name"]
        q = row["seeded"]
        path = work / "refs" / (name + ".npz")
        turn = turning(load(path))
        valid = (
            q["high_slip_frac"] <= 0.2
            and q["support_v50"] <= 0.12
            and q["peak_joint_v"] <= 20
            and turn["reversal_delta_v"] >= 0.6
        )
        print(name, "eligible", valid, turn["reversal_delta_v"], q["high_slip_frac"], flush=True)
        if valid:
            selected.append(dict(**read(path.with_suffix(".json")), ref_sha256=digest(path), **turn))
    assert selected, "No valid unseen turns"
    write(output / "blind.json", dict(split="blind", directory=work.name, clips=selected))


def build(root, output, base, previous, plan):
    from analyze_review import load

    review = root / "outputs/g1_v3_review"
    assert digest(review / "shortlist.json") == plan["shortlist_sha256"]
    extra = read(review / "shortlist.json")
    assert previous["directory"] == extra["directory"]
    directory = root / "data" / extra["directory"]
    probe = read(review / "probe.json")
    assert probe["policy_sha256"] == plan["teacher_sha256"]
    assert [r["name"] for r in extra["clips"]] == plan["append"]
    pool = {r["name"]: r for r in previous["clips"] if r["passed"]}
    checks = {r["name"]: r for r in read(directory / "quality.json")}
    paths = []
    dev = []
    training = [x for x in base["scenes"] if x["split"] == "train"]
    assert len(training) == base["train_count"] == 60
    for name in plan["append"] + plan["turn_dev"]:
        row = pool[name]
        path = directory / "refs" / (name + ".npz")
        meta = read(path.with_suffix(".json"))
        verified = probe["results"][name]
        assert checks[name]["split"] == "train" and verified["ref_sha256"] == digest(path)
        assert meta["start"] == row["start"] and meta["source"] == row["source"] + ".bvh"
        assert meta["sha256"] == verified["source_sha256"] and meta["ik_warmup_frames"] == 60
        assert meta["source"] in {i["source"] for i in training}
        if name in plan["append"]:
            frozen = extra["clips"][len(paths)]
            assert all(meta[k] == frozen[k] for k in ("name", "source", "start", "end"))
            assert frozen["ref_sha256"] == digest(path) and frozen["source_sha256"] == meta["sha256"]
            distinct(
                meta,
                [x for x in base["scenes"] if x["split"] != "train" or x["source"] == meta["source"]]
                + extra["clips"][: len(paths)],
            )
            paths.append(path)
        else:
            distinct(meta, base["scenes"] + extra["clips"] + dev)
            assert verified["reversal_delta_v"] > 1
            dev.append(dict(**meta, ref_sha256=digest(path), reversal_centers=verified["reversal_centers"]))
    assert len(dev) == 3 and len(paths) == 5
    original = root / "data/g1_multi_v2/train.npz"
    assert digest(original) == base["train_sha256"]
    arrays = load(original)
    addition = [load(p) for p in paths]
    for clip in addition:
        assert clip.keys() == arrays.keys()
        for key, x in clip.items():
            assert x.dtype == arrays[key].dtype
            if key in FIXED:
                np.testing.assert_array_equal(x, arrays[key])
            else:
                assert x.shape == (201, *arrays[key].shape[1:]) and np.isfinite(x).all()
    bank = output / "B_bank"
    bank.mkdir()
    merged = {
        k: v if k in FIXED else np.concatenate([v] + [m[k] for m in addition]) for k, v in arrays.items()
    }
    np.savez_compressed(bank / "train.npz", **merged)
    for k, v in load(bank / "train.npz").items():
        if k not in FIXED:
            assert len(v) == 65 * 201
            np.testing.assert_array_equal(v[: 60 * 201], arrays[k])
            for j, clip in enumerate(addition, 60):
                np.testing.assert_array_equal(v[j * 201 : (j + 1) * 201], clip[k])
    manifest = dict(
        base,
        train_count=65,
        train_sha256=digest(bank / "train.npz"),
        parent_manifest_sha256=plan["original_manifest_sha256"],
        scenes=base["scenes"] + [dict(x, split="train") for x in extra["clips"]],
    )
    write(bank / "manifest.json", manifest)
    write(output / "turn_dev.json", dict(split="turn_dev", directory=directory.name, clips=dev))
    print(
        "Verified all 60 original and 5 appended motion arrays, plus 3 separate development turns.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["build", "blind"])
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plan = read(HERE / "v4.json")
    manifest = args.root / "data/g1_multi_v2/manifest.json"
    assert digest(manifest) == plan["original_manifest_sha256"]
    previous = read(args.root / "outputs/g1_v3_review/candidates.json")
    if args.mode == "blind":
        blind(args.root, args.output, read(manifest), previous)
    else:
        build(args.root, args.output, read(manifest), previous, plan)
