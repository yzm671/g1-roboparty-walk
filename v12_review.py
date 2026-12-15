"""Retain the joint path when viable and recheck it after the actual transfer.

Use neither the seed nor a future measurement for branch choice. Save world
joint positions and measured contact for a frame-synchronous CPU viewer.
"""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from evaluate import read, write, sha
from v11_entry import setup
from v12_dev import run_one, SEEDS
from v12_joint import Joint


def recheck(rows):
    valid = [j for j, x in enumerate(rows) if x["complete"]]
    passed = [i for i in valid if rows[i]["consecutive"] >= 5]
    if 0 in passed or not valid:
        return 0
    return min(passed or valid, key=lambda i: rows[i]["cost"])


class Recorder(Joint):
    select = staticmethod(recheck)

    def __init__(self, *args):
        super().__init__(*args)
        self.frames = []
        self.path = []

    def configure(self, path, adaptive):
        if not adaptive:
            self.lock(path)
            return
        a, b = self.windows
        for k, i in zip((a, b), path, strict=True):
            end, w, opts = self.windows[k]
            candidates = (opts[i],)
            if k == b:
                candidates += tuple(p for j, p in enumerate(opts) if j != i)
            self.windows[k] = (end, w, candidates)
        self.path = path

    def observe(self, m, d, floor, feet, forces, speed):
        super().observe(m, d, floor, feet, forces, speed)
        if not self.frames:
            self.names = [m.body(i).name for i in range(1, m.nbody)]
            self.parents = (m.body_parentid[1:] - 1).tolist()
            self.foot_ids = np.array(
                [
                    np.flatnonzero((m.geom_bodyid == i) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
                    for i in feet
                ]
            )
            assert self.foot_ids.shape == (2, 4)
            self.offsets = m.geom_pos[self.foot_ids]
        self.frames.append(
            dict(
                p=np.round(d.xpos[1:], 5).tolist(),
                feet=np.round(d.geom_xpos[self.foot_ids], 5).tolist(),
                load=np.round(forces, 2).tolist(),
                speed=[None if x is None else round(x, 4) for x in speed],
                tilt=round(
                    float(np.degrees(np.arccos(np.clip(d.xmat[m.body("torso_link").id, 8], -1, 1)))), 2
                ),
            )
        )

    def reference(self, data):
        names = data["body_names"].tolist()
        ids = [names.index(n) for n in self.names]
        legs = [names.index(t + "_ankle_roll_link") for t in ("left", "right")]
        ref = []
        for k in range(201):
            t = min(200, k + 1)
            p = data["body_pos_w"][t].astype(float)
            q = data["body_quat_w"][t]
            xy = [p[j] + R.from_quat(q[j]).apply(offset) for j, offset in zip(legs, self.offsets)]
            ref.append(dict(p=p[ids].round(5).tolist(), feet=np.round(xy, 5).tolist()))
        return ref


def main(root, out, joint, paired):
    assert all((src / "exit").read_text().strip() == "0" for src in (joint, paired))
    comp = setup(root, out, "review")
    assert read(out / "input.json") == read(joint / "input.json")
    previous = read(joint / "joint.json")
    assert sha(paired / "dev.json") == previous["paired"]
    v11 = read(paired / "dev.json")
    path = previous["path"]
    runs = []
    for seed in (*SEEDS, *range(48, 53)):
        info = dict(seed=seed)
        capture = {}
        for name in ("baseline", "fixed", "adaptive"):
            if seed in SEEDS and seed not in (None, 47) and name != "adaptive":
                i = SEEDS.index(seed)
                info[name] = v11[i]["baseline"] if name == "baseline" else previous["runs"][i]
                continue
            controllers = []

            def make(*args):
                ctrl = Recorder(*args)
                ctrl.configure([0, 0] if name == "baseline" else path, name == "adaptive")
                controllers.append(ctrl)
                return ctrl

            row = run_one(root, comp, seed, cls=make)
            ctrl = controllers[0]
            if seed in (None, 47) and name != "adaptive":
                i = SEEDS.index(seed)
                old = v11[i]["baseline"] if name == "baseline" else previous["runs"][i]
                assert all(old[key] == row[key] for key in ("counts", "contacts", "result"))
            info[name] = row
            if seed in (None, 47):
                capture[name] = ctrl.frames
                if name == "adaptive":
                    capture.update(reference=ctrl.reference(comp[2]), parents=ctrl.parents, names=ctrl.names)
                    write(out / ("nominal.json" if seed is None else "pulse.json"), capture)
        if seed is None:
            assert info["fixed"]["result"] == info["adaptive"]["result"]
        runs.append(info)
        write(out / "review.json", dict(source=sha(joint / "joint.json"), runs=runs))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
