"""Paired pre-step interventions with untouched dynamics and feedback.

A diagnostic for dev_00. Every row starts at frame zero, including the two
unmodified controls. No transplanted states or oracle observations here.
"""

from pathlib import Path
import sys
import itertools
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from evaluate import simulate, write, read, contacts
from v8_audit import model
from v9_support import basis, clip_norm, assistance, SWING_SPEED
from v9_eval import Trace, describe, contact_stats
from v10_sequence import Sequence, data_path
from v11_entry import setup, heading

AXES = {"off": (0, 0), "forward": (1, 0), "lateral": (0, 1), "both": (1, 1)}


def schedule_entry(data, tasks, idx):
    prev, e = tasks[idx - 1 : idx + 1]
    side = 1 - e["swing"]
    name = ("left", "right")[side] + "_ankle_roll_link"
    j = data["body_names"].tolist().index(name)
    speed = np.linalg.norm(data["body_lin_vel_w"][:, j], axis=-1)
    # Wait for the preceding event's +/-100 ms measurement to close.
    a, b = prev["end"] + 5, e["start"] - 20
    assert 0 < a < b < e["begin"]
    k = a + int(np.argmax(speed[a:b]))
    stop = k
    while stop < b and speed[stop] > SWING_SPEED:
        stop += 1
    assert a < stop < b
    return dict(begin=a, stop=stop, swing=side, entry=b, peak=k)


def demand(v, goal, yaw, axes, mass):
    frame = basis(yaw)
    local = (frame.T @ v)[:2]
    force = mass * (goal - local) * AXES[axes] / 0.18
    return frame[:2, :2] @ clip_norm(force, 0.16 * mass * 9.81)


def support(m, d, feet, it, loads, force):
    # A desired ground reaction translates to opposite J^T F on the loaded leg.
    # Weight by measured normal force and cap requests by load and motor limits.
    out = np.zeros(29)
    for i, bid in enumerate(feet):
        if loads[i] < 20:
            continue
        p = d.xpos[bid].copy()
        p[2] = 0.0
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, p, bid)
        part = clip_norm(force * loads[i] / max(sum(loads), 1), 0.2 * loads[i])
        tau = -jac[:2].T @ part
        for j, name in enumerate(it["act_joint_names"]):
            prefix = ("left_", "right_")[i]
            if name.startswith(tuple(prefix + x + "_" for x in ("hip", "knee", "ankle"))):
                motor = it["motors"][name]
                cap = 0.2 * motor["max_torque"]
                out[j] = np.clip(tau[m.jnt_dofadr[m.joint(name).id]], -cap, cap) / (
                    motor["kp"] * it["action_scale"][j]
                )
    return out


class Transfer(Sequence):
    def __init__(self, actor, it, data, tasks, fixed, config):
        path = list(fixed)
        path[1] = config["mode"]
        super().__init__(actor, it, data, tasks, Trace(), path)
        self.config = config
        self.pre = schedule_entry(data, tasks, 1)
        self.trace = []
        pel = data["body_names"].tolist().index("pelvis")
        yaw = R.from_quat(data["body_quat_w"][:, pel]).as_euler("ZYX")[:, 0]
        self.goal = np.array([(basis(y).T @ v)[:2] for y, v in zip(yaw, data["body_lin_vel_w"][:, pel])])

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        base = super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)
        pre = self.pre
        if not pre["begin"] <= k <= pre["entry"]:
            return base
        loads = contacts(m, d, floor, feet)[0]
        yaw = heading(d)
        error = (basis(yaw).T @ d.qvel[:3])[:2] - self.goal[k]
        u = np.zeros(29)
        if k < pre["stop"] and self.config["swing"] != "base":
            u += assistance(m, d, feet, self.ref, k, pre, self.config["swing"], self.it, loads)
        if pre["peak"] <= k < pre["entry"] and self.config["axes"] != "off":
            f = demand(d.qvel[:3], self.goal[k], yaw, self.config["axes"], m.body_mass.sum())
            u += min(1, (k - pre["peak"] + 1) / 4, (pre["entry"] - k) / 4) * support(
                m, d, feet, self.it, loads, f
            )
        # Bound the sum with the outgoing V10 brake (the two may overlap).
        if np.any(u):
            for j, name in enumerate(self.it["act_joint_names"]):
                motor = self.it["motors"][name]
                limit = 0.25 * motor["max_torque"] / (motor["kp"] * self.it["action_scale"][j])
                delta = float(base[j] - act[j])
                u[j] = np.clip(u[j] + delta, -limit, limit) - delta
        self.trace.append(
            dict(k=k, loads=list(map(float, loads)), error=error.tolist(), effort=float(np.linalg.norm(u)))
        )
        return base + u.astype(np.float32)


def trial(root, components, config, seed=None, cls=Transfer):
    actor, it, data, tasks, seq, fixed = components
    ctrl = cls(actor, it, data, tasks, fixed, config)
    r = simulate(
        actor,
        it,
        model(root),
        data_path(root, "dev_00"),
        "v5",
        seed=seed,
        planner=ctrl,
        observer=ctrl.observe,
        substep_observer=ctrl.tap,
    )
    f, v = np.asarray(ctrl.tap.rows).transpose(1, 0, 2)
    c = contact_stats(f, v, ctrl.tap.touch, 0)
    events = [describe(e, ctrl, ctrl.tap, 0, r["termination"]) for e in tasks]
    counts = [x.get("consecutive", 0) for x in events]
    peak = ctrl.pre["entry"]
    side = ctrl.pre["swing"]
    first = next((z["k"] for z in ctrl.trace if z["loads"][side] >= 20), None)
    entry_error = float(np.linalg.norm(ctrl.trace[-1]["error"])) if r["steps"] >= peak + 1 else None
    result = dict(
        config=config,
        seed=seed,
        result=r,
        contacts=c,
        counts=counts,
        events=events,
        entry_error=entry_error,
        first_load=first,
        pre=ctrl.pre,
        trace=ctrl.trace,
    )
    print(
        config,
        seed,
        r["steps"],
        counts,
        first,
        round(entry_error or 0, 3),
        round(c["peak_cm"] or 0, 2),
        round(c["all_cm"], 1),
        c["self_samples"],
        flush=True,
    )
    return result


def main(root, out):
    components = setup(root, out, "transfer")
    *_, seq, fixed = components
    baseline = read(seq / "sequence.json")["dev_00"]["nominal"]
    rows = []
    for swing, axes, mode in itertools.product(("base", "lift", "both"), AXES, (fixed[1], 6)):
        row = trial(root, components, dict(mode=mode, swing=swing, axes=axes))
        if not rows:
            assert row["result"] == baseline["result"] and row["contacts"] == baseline["contacts"]
        assert row["events"][0]["consecutive"] == baseline["events"][0]["consecutive"]
        rows.append(row)
        write(out / "transfer.json", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
