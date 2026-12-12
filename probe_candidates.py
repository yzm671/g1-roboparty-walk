"""Probe the chosen V3 policy on eligible training-source windows without changing selection."""

import argparse
from pathlib import Path

import numpy as np
import torch

from analyze_review import command_stats, load
from evaluate import INTERFACE, read, sha, simulate, write


def turning(z):
    """Measure speed-vector change at comparable nonzero speeds, excluding near-stops."""
    p = z["body_pos_w"][:, z["body_names"].tolist().index("pelvis"), :2].astype(float)
    v = (p[10:] - p[:-10]) / 0.2
    a, b = v[:-20], v[20:]
    va, vb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    dv = np.linalg.norm(b - a, axis=1)
    angle = np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=1) / np.maximum(va * vb, 1e-9), -1, 1)))
    valid = (va >= 0.25) & (vb >= 0.25)
    flip = valid & (angle >= 90)
    peak = int(dv.argmax())
    j = int(np.where(flip, dv, 0).argmax()) if flip.any() else None
    return dict(
        peak_angle_deg=float(angle[peak]) if valid[peak] else None,
        reversal_delta_v=float(dv[j]) if j is not None else 0.0,
        reversal_angle_deg=float(angle[j]) if j is not None else None,
        reversal_centers=[j + 5, j + 25] if j is not None else None,
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "extension", "work"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    work = args.work
    bank = args.root / "data/g1_multi_v2"
    model = args.root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    meta = read(work / "frames/diagnostics.json")
    assert sha(bank / "manifest.json") == meta["manifest"]
    manifest = read(bank / "manifest.json")
    assert sha(model) == manifest["xml_sha256"]
    it = read(INTERFACE)
    policy = args.extension / "formal/reviews/1300/policy.pt"
    assert sha(policy) == meta["policies"]["1300"]["sha256"]
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    selection = read(work / "candidates.json")
    path = args.root / "data" / selection["directory"]
    assert path.name.startswith("g1_candidate_") and path.parent == bank.parent
    original = {}
    for row in manifest["scenes"]:
        if row["split"] == "train" or row["name"] == "holdout_01":
            f = bank / "refs" / (row["name"] + ".npz")
            assert sha(f) == row["ref_sha256"]
            original[row["name"]] = turning(load(f))
    results = {}
    for row in selection["clips"]:
        if not row["passed"]:
            continue
        name = row["name"]
        f = path / "refs" / (name + ".npz")
        z = load(f)
        assert abs(command_stats(z)["delta_v"] - row["delta_v"]) < 1e-8
        info = read(f.with_suffix(".json"))
        assert info["source"] == row["source"] + ".bvh" and info["start"] == row["start"]
        result = simulate(actor, it, model, f, extended="preview", seed=None)
        results[name] = dict(**turning(z), ref_sha256=sha(f), source_sha256=info["sha256"], **result)
        print(name, result["steps"], result["endpoint_cm"], flush=True)
    write(work / "probe.json", dict(policy_sha256=sha(policy), original=original, results=results))


if __name__ == "__main__":
    main()
