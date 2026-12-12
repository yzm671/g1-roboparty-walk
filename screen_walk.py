"""Screen new training-only windows. Do not modify the current training or evaluation bank."""

import argparse
from pathlib import Path
import os
import json
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from analyze_review import command_stats, load


def windows(bank, lafan):
    old = bank["scenes"]
    train = {r["source"] for r in old if r["split"] == "train"}
    excluded = {r["source"].split("_")[-1] for r in old if r["split"] in ("test", "holdout")}
    used = [(r["source"], r["start"]) for r in old]
    reserved = [(r["source"].split("_")[0], r["start"]) for r in old if r["split"] != "train"]
    pool = []
    for src in sorted(train):
        assert src.split("_")[-1] not in excluded
        lines = (lafan / src).read_text().splitlines()
        n = next(j for j, s in enumerate(lines) if s.startswith("Frames:"))
        assert abs(float(lines[n + 1].split(":")[1]) * 30 - 1) < 1e-4
        root = (
            np.array(
                [list(map(float, line.split(maxsplit=3)[:3])) for line in lines[n + 2 :] if line.strip()]
            )
            / 100
        )
        for i in range(60, len(root) - 120, 15):
            if any(a == src and abs(i - b) < 181 for a, b in used):
                continue
            # Also exclude synchronous windows of other subjects from reserved scenes.
            if any(g == src.split("_")[0] and abs(i - b) < 181 for g, b in reserved):
                continue
            xy = root[i : i + 121, ::2]
            v = (xy[6:] - xy[:-6]) / 0.2
            dv = np.linalg.norm(v[12:] - v[:-12], axis=1)
            speed = np.linalg.norm(v, axis=1)
            if not 0.3 < speed.mean() < 1.7 or speed.max() > 2.4:
                continue
            # Prefer changes away from clip boundaries.
            score = float(dv[12:-12].max())
            pool.append((score, src, i, float(speed.max())))
    chosen = []
    for score, src, i, peak in sorted(pool, reverse=True):
        if any(a == src and abs(i - b) < 181 for a, b in used):
            continue
        used.append((src, i))
        chosen.append([f"train_extra_{len(chosen):02d}", Path(src).stem, i])
        if len(chosen) >= 20:
            break
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("lafan", type=Path)
    p.add_argument("gmr_python", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    bank = args.root / "data/g1_multi_v2"
    original = json.loads((bank / "manifest.json").read_text())
    scenes = windows(original, args.lafan)
    assert scenes
    work = Path(tempfile.mkdtemp(prefix="g1_candidate_", dir=args.root / "data"))
    print("Screening", len(scenes), "under", work, flush=True)
    (work / "refs").mkdir()
    here = Path(__file__).resolve().parent
    for f in ("ik.py", "prepare.py", "quality.py"):
        shutil.copyfile(here / f, work / f)
    (work / "scenes.json").write_text(json.dumps(scenes, indent=2))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MULTI_DATA=str(work), LAFAN_DIR=str(args.lafan))
    subprocess.run([args.gmr_python, "-IB", work / "ik.py"], env=env, check=True)
    subprocess.run([sys.executable, "-B", work / "prepare.py", "--screen-only"], env=env, check=True)
    quality = json.loads((work / "quality.json").read_text())
    prior = [
        command_stats(load(bank / "refs" / (r["name"] + ".npz")))["delta_v"]
        for r in original["scenes"]
        if r["split"] == "train"
    ]
    rows = []
    for q, (name, src, start) in zip(quality, scenes, strict=True):
        assert q["name"] == name
        stats = command_stats(load(work / "refs" / (name + ".npz")))
        rows.append(
            dict(
                name=name,
                source=src,
                start=start,
                passed=q["split"] == "train",
                extends_coverage=stats["delta_v"] > max(prior),
                **stats,
                **q["seeded"],
            )
        )
    report = dict(directory=work.name, train_max=max(prior), clips=rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Passed and above previous maximum:", sum(r["passed"] and r["extends_coverage"] for r in rows))


if __name__ == "__main__":
    main()
