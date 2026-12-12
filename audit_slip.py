"""Replay only training/development references. Compare support definitions on identical states."""

import argparse
from pathlib import Path
import numpy as np
import torch
import mujoco as mj
from evaluate import simulate, read, write, sha, INTERFACE


class Audit:
    def __init__(self):
        self.steps = []

    def __call__(self, m, d, floor, feet, forces, speeds):
        rows = []
        for side, bid in enumerate(feet):
            ids = np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
            assert len(ids) == 4
            load = np.zeros(4)
            for j, con in enumerate(d.contact):
                a, b = con.geom
                if floor not in (a, b):
                    continue
                geom = b if a == floor else a
                if geom in ids:
                    f = np.empty(6)
                    mj.mj_contactForce(m, d, j, f)
                    load[ids == geom] += abs(f[0])
            np.testing.assert_allclose(load.sum(), forces[side], atol=1e-6)
            pos = d.geom_xpos[ids].copy()
            pos[:, 2] -= m.geom_size[ids, 0]
            jac = np.empty((3, m.nv))
            vel = []
            for point in pos:
                mj.mj_jac(m, d, jac, None, point, bid)
                vel.append((jac @ d.qvel)[:2])
            vel = np.array(vel)
            near = pos[:, 2] < 0.006
            v2 = np.sum(vel**2, axis=1)
            ref = speeds[side]
            proxy = float(np.linalg.norm(load @ vel / max(load.sum(), 1e-8))) if load.sum() >= 20 else 0.0
            rows.append(
                [int(near.sum()), float(np.sum(near * v2 / (v2 + 0.16**2))), load.sum(), ref or 0.0, proxy]
            )
        self.steps.append(rows)

    def summary(self):
        arr = np.asarray(self.steps)
        count, loss, force, speed, proxy = np.moveaxis(arr, 2, 0)
        loaded = force >= 20
        used = np.zeros_like(loaded)
        for i in range(2):
            edges = np.flatnonzero(np.diff(np.r_[False, loaded[:, i], False]))
            for a, b in zip(edges[::2], edges[1::2]):
                if b - a >= 5:
                    used[a:b, i] = True
        cost = loss / np.maximum(count.sum(1, keepdims=True), 1)
        near = count > 0
        return dict(
            near_foot_frames=int(near.sum()),
            loaded_foot_frames=int(loaded.sum()),
            near_without_load=int((near & ~loaded).sum()),
            load_not_near=int((loaded & ~near).sum()),
            original_cost=float(cost.sum()),
            cost_outside_stance=float(cost[~used].sum()),
            error_sum_m_s=float(np.abs(speed - proxy)[loaded].sum()),
            peak_error_m_s=float(np.abs(speed - proxy).max()),
            stance_frames=int(used.sum()),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("actor", type=Path)
    p.add_argument("output", type=Path)
    arg = p.parse_args()
    root = arg.root
    it = read(INTERFACE)
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    bank = root / "data/g1_multi_v2"
    refs = {"original": root / "outputs/g1_walk_pilot/g1_walk_official_50hz.npz"}
    manifest = read(bank / "manifest.json")
    for entry in manifest["scenes"]:
        if entry["split"] == "dev" or entry["name"] in (
            "train_00",
            "train_03",
            "train_07",
            "train_10",
            "train_11",
            "train_13",
            "train_28",
            "train_42",
        ):
            path = bank / "refs" / (entry["name"] + ".npz")
            assert sha(path) == entry["ref_sha256"]
            refs[entry["name"]] = path
    actor = torch.jit.load(str(arg.actor), map_location="cpu").eval()
    rows = {}
    for name, path in refs.items():
        audit = Audit()
        result = simulate(actor, it, asset, path, extended="preview", observer=audit)
        rows[name] = dict(**audit.summary(), steps=result["steps"], max_slip_cm=result["max_slip_cm"])
        print(name, result["steps"], flush=True)
    sums = {
        k: sum(row[k] for row in rows.values())
        for k in (
            "near_foot_frames",
            "loaded_foot_frames",
            "near_without_load",
            "load_not_near",
            "original_cost",
            "cost_outside_stance",
            "error_sum_m_s",
            "stance_frames",
        )
    }
    summary = dict(
        **sums,
        outside_fraction=sums["cost_outside_stance"] / sums["original_cost"],
        mae_m_s=sums["error_sum_m_s"] / sums["loaded_foot_frames"],
    )
    print(summary, flush=True)
    write(arg.output, dict(actor_sha256=sha(arg.actor), summary=summary, rows=rows))


if __name__ == "__main__":
    main()
