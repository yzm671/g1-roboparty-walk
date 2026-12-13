"""Compare contact integration on identical physical time windows at 500 vs 50 Hz."""

import argparse
from pathlib import Path

import mujoco as mj
import torch
import numpy as np

from audit_contact_mj import POLICIES, SCENES
from evaluate import INTERFACE, read, sha, simulate, contacts, write


class Substeps:
    def __init__(self):
        self.rows = []

    def __call__(self, m, d, floor, feet):
        if not self.rows:
            assert abs(m.opt.timestep - 0.002) < 1e-9
            assert m.na == 0 and m.nmocap == 0
            self.copy = mj.MjData(m)
        # A second forward computation in scratch space preserves the simulated trajectory.
        aux = self.copy
        aux.qpos[:] = d.qpos
        aux.qvel[:] = d.qvel
        aux.ctrl[:] = d.ctrl
        aux.qacc_warmstart[:] = d.qacc_warmstart
        aux.time = d.time
        mj.mj_forward(m, aux)
        forces, speeds, _ = contacts(m, aux, floor, feet)
        self.rows.append((forces, [v or 0.0 for v in speeds]))


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "run", "capture", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    review = read(a.capture / "verified.json")
    a.out.mkdir()
    it = read(INTERFACE)
    asset = a.root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(asset) == review["model"]
    errors = {}
    for arm, expected in POLICIES.items():
        path = a.run / arm / "reviews/1550/policy.pt"
        assert sha(path) == expected
        actor = torch.jit.load(str(path), map_location="cpu").eval()
        for name in SCENES:
            key = arm + "_" + name
            ref = a.root / "data/g1_multi_v2/refs" / (name + ".npz")
            assert sha(ref) == review["rows"][key]["ref_sha"]
            collect = Substeps()
            result = simulate(actor, it, asset, ref, extended="v5", substep_observer=collect)
            assert result == review["rows"][key]["result"]
            f, v = np.asarray(collect.rows).transpose(1, 0, 2)
            assert f.shape == v.shape == (2010, 2) and np.isfinite(f).all() and np.isfinite(v).all()
            with np.load(a.capture / (key + ".npz"), allow_pickle=False) as baseline:
                errors[key] = dict(
                    force=float(abs(f[9::10] - baseline["force"]).max()),
                    speed=float(abs(v[9::10] - baseline["speed"]).max()),
                )
            print(key, errors[key], flush=True)
            assert errors[key]["force"] < 1e-4 and errors[key]["speed"] < 1e-6
            np.savez_compressed(a.out / (key + ".npz"), force=f, speed=v)
    write(a.out / "checks.json", errors)


if __name__ == "__main__":
    main()
