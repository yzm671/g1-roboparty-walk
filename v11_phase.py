"""Localize the sliding impulse by reference phase and loaded sole region.

All comparisons are exact replays of the release experiment. No new actions
or seed selection. The reference defines phase boundaries before replay.
"""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from evaluate import read, write, sha
from v9_eval import Trace
from v11_entry import setup
from v11_transfer import trial
from v11_release import Release


def phases(speed, e):
    a, b = e["begin"], e["stop"]
    peak = int(a + np.argmax(speed[a:b]))
    descent = next(i for i in range(peak, b) if speed[i] < 1.0)
    assert a < peak < descent < b
    return [e["start"] - 20, a, peak, descent, b, e["k"] + 5]


class SoleTrace(Trace):
    def __init__(self, side):
        super().__init__()
        self.side = side
        self.detail = []

    def __call__(self, m, d, floor, feet):
        super().__call__(m, d, floor, feet)
        bid = feet[self.side]
        if not self.detail:
            self.ids = np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
            assert len(self.ids) == 4
            self.offsets = m.geom_pos[self.ids]
            self.radii = m.geom_size[self.ids, 0]
        z = self.copy.geom_xpos[self.ids, 2] - self.radii
        forces = np.zeros(2)
        for j, c in enumerate(self.copy.contact):
            if floor not in c.geom:
                continue
            gid = c.geom[1] if c.geom[0] == floor else c.geom[0]
            if m.geom_bodyid[gid] != bid:
                continue
            assert gid in self.ids
            cf = np.zeros(6)
            mj.mj_contactForce(m, self.copy, j, cf)
            forces[int(m.geom_pos[gid, 0] > 0)] += abs(cf[0])
        assert abs(sum(forces) - self.rows[-1][0][self.side]) < 1e-6
        self.detail.append([float(z.min()), *forces.tolist()])


def stats(tap, bounds, data):
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    z, heel, toe = np.array(tap.detail).T
    name = ("left", "right")[tap.side] + "_ankle_roll_link"
    k = data["body_names"].tolist().index(name)
    ref = np.array(
        [
            min(p[2] + R.from_quat(q).apply(tap.offsets)[:, 2] - tap.radii)
            for p, q in zip(data["body_pos_w"][:, k], data["body_quat_w"][:, k])
        ]
    )
    rows = []
    for i, j in zip(bounds, bounds[1:]):
        sl = slice(i * 10, j * 10)
        load = f[sl, tap.side] >= 20
        other = f[sl, 1 - tap.side] >= 20
        slip = v[sl, tap.side] * 0.2
        front = toe[sl] > heel[sl]
        rows.append(
            dict(
                start=i,
                stop=j,
                loaded_ms=int(2 * load.sum()),
                duration_ms=(j - i) * 20,
                swing_cm=float(slip.sum()),
                forefoot_dominant_cm=float(slip[front].sum()),
                double_cm=float(slip[other].sum()),
                clearance_mm=float(np.median(z[sl]) * 1000),
                ref_mm=float(np.median(ref[i + 1 : j + 1]) * 1000),
                max_cm_s=float(100 * v[sl, tap.side].max()),
            )
        )
    return rows


def main(root, out, source):
    assert (source / "exit").read_text().strip() == "0"
    components = setup(root, out, "phase")
    _, _, data, tasks, _, _ = components
    e = tasks[1]
    assert e["swing"] == 1
    k = data["body_names"].tolist().index("right_ankle_roll_link")
    bounds = phases(np.linalg.norm(data["body_lin_vel_w"][:, k], axis=1), e)
    rows = []
    for old in read(source / "release.json"):
        cfg = old["config"]
        if cfg["gate"] == "lift" or (cfg["mode"] == 6) != (cfg["axes"] == "lateral"):
            continue
        tap = SoleTrace(e["swing"])

        def make(*args):
            ctrl = Release(*args)
            ctrl.tap = tap
            return ctrl

        x = trial(root, components, cfg, old["seed"], cls=make)
        assert all(old[key] == v for key, v in x.items())
        parts = stats(tap, bounds, data)
        assert abs(sum(r["swing_cm"] for r in parts[1:4]) - old["slip"]["swing_cm"]) < 1e-7
        rows.append(dict(config=cfg, seed=x["seed"], phases=parts))
    assert len(rows) == 18
    write(out / "phase.json", dict(source=sha(source / "release.json"), bounds=bounds, rows=rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
