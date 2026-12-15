"""Paired test of the reference forefoot height on the G1 swing ankle only."""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from evaluate import read, write, sha
from v11_entry import setup
from v11_transfer import trial
from v11_release import Release
from v11_phase import SoleTrace, stats, phases


def ankle_step(jacobian, gap):
    # A single 20 ms preview in the vertical direction. No downward command.
    if abs(jacobian) < 0.04 or gap <= 0:
        return 0.0
    return float(np.clip(gap / jacobian, -0.22, 0.22))


class Forefoot(Release):
    def __init__(self, actor, it, data, tasks, fixed, config):
        super().__init__(actor, it, data, tasks, fixed, config)
        self.data = data
        self.tap = SoleTrace(self.e["swing"])
        self.deltas = []
        self.col = it["act_joint_names"].index("right_ankle_pitch_joint")
        self.foot = data["body_names"].tolist().index("right_ankle_roll_link")
        self.bounds = phases(np.linalg.norm(data["body_lin_vel_w"][:, self.foot], axis=1), self.e)

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        base = super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)
        _, a, _, b, _last, _end = self.bounds
        if not a <= k < b:
            return base
        bid = feet[1]
        joint = self.it["act_joint_names"][self.col]
        dof = m.jnt_dofadr[m.joint(joint).id]
        ids = self.tap.ids[self.tap.offsets[:, 0] > 0]
        assert len(ids) == 2
        r = R.from_quat(self.data["body_quat_w"][k + 1, self.foot])
        ref = (
            self.data["body_pos_w"][k + 1, self.foot, 2]
            + r.apply(m.geom_pos[ids])[:, 2]
            - m.geom_size[ids, 0]
        )
        gid = ids[np.argmin(d.geom_xpos[ids, 2] - m.geom_size[ids, 0])]
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, d.geom_xpos[gid], bid)
        predicted = d.geom_xpos[gid, 2] - m.geom_size[gid, 0] + 0.02 * (jac[2] @ d.qvel)
        q = ankle_step(jac[2, dof], float(ref.min() - predicted))
        scale = self.it["action_scale"][self.col]
        motor = self.it["motors"][joint]
        lim = 0.25 * motor["max_torque"] / motor["kp"]
        old = float(base[self.col] - act[self.col]) * scale
        delta = float(np.clip(old + q, -lim, lim) - old)
        self.deltas.append(delta)
        if delta:
            base = base.copy()
            base[self.col] += delta / scale
        return base


def main(root, out, source):
    components = setup(root, out, "forefoot")
    assert (source / "exit").read_text().strip() == "0"
    parts = read(source / "phase.json")
    rows = []
    for old in parts["rows"]:
        if old["config"]["mode"] != 6:
            continue
        ctrl = Forefoot(*components[:4], components[-1], old["config"])
        row = trial(root, components, old["config"], old["seed"], cls=lambda *args: ctrl)
        assert ctrl.bounds == parts["bounds"]
        row["ankle_delta_rad"] = ctrl.deltas
        if row["result"]["steps"] >= ctrl.bounds[-1]:
            row["phases"] = stats(ctrl.tap, ctrl.bounds, components[2])
            assert row["phases"][0] == old["phases"][0]
        rows.append(row)
    assert len(rows) == 12
    write(out / "forefoot.json", dict(source=sha(source / "phase.json"), rows=rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
