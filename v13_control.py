"""Paired, bounded tests of heading transport, guide cutoff and support yaw."""

from itertools import product
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from evaluate import write, read, contacts
from v9_support import assistance
from v10_plan import OPTIONS
from v11_entry import heading
from v11_transfer import schedule_entry
from v12_timing import Window, Profile
from v13_audit import Replay, angle, load, run


def cutoff(e, extend):
    return max(e["stop"], e["k"] + 1) if extend else e["stop"]


def yaw_signal(m, d, ref, k):
    R = d.xmat[m.body("pelvis").id].reshape(3, 3)
    axis = R[:, 0]
    rate = np.cross(R @ d.qvel[3:6], axis)
    actual = (axis[0] * rate[1] - axis[1] * rate[0]) / max(1.0e-8, axis[:2] @ axis[:2])
    omega = angle(ref[k + 1] - ref[k]) * 50
    z = np.zeros(m.nv)
    z[3:6] = R[2, :]
    Mz = np.empty(m.nv)
    mj.mj_mulM(m, d, Mz, z)
    return (z @ Mz) * (angle(ref[k] - heading(d)) / 0.16**2 + 2 * (omega - actual) / 0.16)


def support_yaw(m, d, feet, loads, it, moment):
    out = np.zeros(29)
    jac = np.empty((3, m.nv))
    for j, bid in enumerate(feet):
        if loads[j] < 20:
            continue
        mj.mj_jacBody(m, d, None, jac, bid)
        # Only apply internal joint torque. Request a bounded opposing
        # moment at the loaded leg, scaled by measured normal force.
        cap = 0.025 * loads[j]
        tau = -jac[2] * np.clip(moment * loads[j] / sum(loads), -cap, cap)
        prefix = ("left_", "right_")[j]
        for col, n in enumerate(it["act_joint_names"]):
            if n.startswith(tuple(prefix + s + "_" for s in ("hip", "knee", "ankle"))):
                motor = it["motors"][n]
                out[col] = tau[m.jnt_dofadr[m.joint(n).id]] / (motor["kp"] * it["action_scale"][col])
    return out


class Guide(Window):
    def __init__(self, data, it, e, world, extend, pre=None):
        super().__init__(data, it, e, pre)
        self.world = world
        self.timed = dict(e, stop=cutoff(e, extend))

    def guide(self, profile, m, d, feet, loads, k):
        if k >= self.timed["stop"]:
            return super().guide(profile, m, d, feet, loads, k)
        mode, amount, _ = OPTIONS[profile.option]
        return amount * assistance(
            m, d, feet, self.ref, k, self.timed, mode, self.it, loads, world=self.world
        )


class Controlled(Replay):
    def __init__(self, components, world, extend, turn):
        super().__init__(components)
        self.turn = turn
        self.all_windows = [
            Guide(
                self.data,
                self.it,
                e,
                self.ref_diff if world else None,
                extend,
                schedule_entry(self.data, self.tasks, i) if i == 2 else None,
            )
            for i, e in enumerate(self.tasks)
        ]
        self.windows = self.all_windows[1:]
        self.initial = Profile("first", 11)

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        first = self.all_windows[0]
        # Advance the inherited V10 schedule even when this step is overridden.
        raw = super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)
        if 1 <= k < first.timed["stop"]:
            raw = first.action(self.initial, m, d, floor, feet, k, act)
        if self.turn:
            for w in self.all_windows:
                e = w.e
                if e["begin"] <= k < e["end"] and k < 200:
                    force = contacts(m, d, floor, feet)[0]
                    amount = min(1.0, (k - e["begin"] + 1) / 4, (e["end"] - k) / 4)
                    u = support_yaw(m, d, feet, force, self.it, yaw_signal(m, d, self.ref_yaw, k))
                    bound = w.limits / w.scales
                    return act + np.clip(raw - act + amount * u, -bound, bound).astype(np.float32)
        return raw


def main(root, out, review, audit):
    components, old = load(root, out, review, "factorial")
    assert (audit / "exit").read_text().strip() == "0"
    nominal = read(audit / "audit.json")["rows"][0]["fixed"]
    assert nominal["result"] == old[0]["fixed"]["result"]
    rows = []
    for mask in product((False, True), repeat=3):
        ctrl = Controlled(components, *mask)
        r = run(root, components, ctrl)
        if not any(mask):
            assert r == nominal
        print(mask, r["result"]["steps"], r["local"], r["projected"], r["result"]["max_slip_cm"], flush=True)
        rows.append(dict(mask=mask, **r))
        write(out / "factor.json", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
