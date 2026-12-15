"""CPU-only interventions on the frozen G1 policy. Never modifies simulator state."""

import numpy as np
import torch
import mujoco as mj

from contact_metrics import segments
from v7_event import actual_spacing, reference_spacing, crossings

ARMS = ("base", "lift", "guide", "both", "free")
SWING_SPEED = 0.55


def classify(event, speed):
    # Classify the moving foot at entry, not the ankle in front at the peak.
    a = event["start"]
    median = np.median(speed[a - 5 : a + 6], axis=0)
    s = int(median.argmax())
    if median[s] < 0.60 or median[1 - s] > SWING_SPEED or median[s] < 3 * median[1 - s]:
        return None
    front = 0 if event["x"] > 0 else 1
    return dict(**event, swing=s, front=front, behind=s != front, median_m_s=median.tolist())


def schedule(data):
    names = data["body_names"].tolist()
    feet = [names.index(n + "_ankle_roll_link") for n in ("left", "right")]
    xy = reference_spacing(data)
    p = data["body_pos_w"][:, feet].astype(float)
    speed = np.linalg.norm(data["body_lin_vel_w"][:, feet], axis=2)
    ref = np.column_stack((xy, p[:, 0, 2] - p[:, 1, 2]))
    result = []
    for e in crossings(xy):
        if e["start"] < 5 or e["y"] > -0.1:
            continue
        task = classify(e, speed)
        if task is None:
            continue
        s = task["swing"]
        a = e["start"]
        # Offline feedforward schedule. One contiguous swing around the crossing.
        intervals = [(int(i), int(j)) for i, j in segments(speed[:, s] > SWING_SPEED) if i <= a < j]
        if not intervals:
            continue
        i, j = intervals[0]
        task.update(begin=max(i, a - 15), stop=min(j, e["k"] + 1))
        result.append(task)
    return ref, result


def basis(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def clip_norm(v, limit):
    return v * min(1.0, limit / max(np.linalg.norm(v), 1.0e-8))


def can_guide(loads, s):
    return loads[s] < 20 <= loads[1 - s]


def assistance(m, d, feet, ref, t, e, mode, it, loads, *, world=None):
    # At time t use the latest post-physics state. No pose reset, extra ground
    # forces or control frequency changes. The PD actuator limits still apply.
    a, b = e["begin"], e["stop"]
    s = e["swing"]
    w = min(1.0, (t - a + 1) / 4, (b - t) / 4)
    if w <= 0 or mode == "base":
        return np.zeros(29)
    rot = d.xmat[m.body("pelvis").id]
    R = basis(np.arctan2(rot[3], rot[0]))
    j = np.empty((2, 3, m.nv))
    for side, bid in enumerate(feet):
        mj.mj_jacBody(m, d, j[side], None, bid)
    diff = d.xpos[feet[s]] - d.xpos[feet[1 - s]]
    vel = (j[s] - j[1 - s]) @ d.qvel
    sign = 1 - 2 * s
    p = sign * (R @ ref[t])
    v = sign * (R @ (ref[t + 1] - ref[t])) * 50
    frame = rot.reshape(3, 3)
    axis = frame[:, 0]
    rate = np.cross(frame @ d.qvel[3:6], axis)
    yaw_rate = (axis[0] * rate[1] - axis[1] * rate[0]) / max(1.0e-8, axis[:2] @ axis[:2])
    v[:2] += yaw_rate * np.array([-p[1], p[0]])
    if world is not None:
        # A world-frame difference already contains the reference rotation.
        p = sign * world[t]
        v = sign * (world[t + 1] - world[t]) * 50
    torque = np.zeros(m.nv)
    if mode in ("guide", "both") or (mode == "free" and can_guide(loads, s)):
        force = clip_norm(750 * (p - diff)[:2] + 38 * (v - vel)[:2], 85.0)
        torque += j[s, :2].T @ force
    if mode in ("lift", "both", "free"):
        ids = np.flatnonzero((m.geom_bodyid == feet[s]) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
        assert len(ids) == 4
        bottom = d.geom_xpos[ids, 2] - m.geom_size[ids, 0]
        low = ids[bottom.argmin()]
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, d.geom_xpos[low], feet[s])
        zspeed = jac[2] @ d.qvel
        force_z = np.clip(2000 * (0.04 - bottom.min()) - 50 * zspeed, 0, 95)
        torque += jac[2] * force_z
    names = it["act_joint_names"]
    prefix = ("left_", "right_")[s]
    u = np.zeros(29)
    for col, n in enumerate(names):
        if not n.startswith(tuple(prefix + k + "_" for k in ("hip", "knee", "ankle"))):
            continue
        motor = it["motors"][n]
        lim = 0.25 * motor["max_torque"]
        tau = torque[m.jnt_dofadr[m.joint(n).id]]
        u[col] = w * np.clip(tau, -lim, lim) / (motor["kp"] * it["action_scale"][col])
    assert np.isfinite(u).all() and np.count_nonzero(u) <= 6
    return u


class Assist:
    def __init__(self, actor, data, first, tasks, it, mode):
        assert mode in ARMS
        self.actor = actor
        self.t = first
        self.tasks = tasks
        self.it = it
        self.mode = mode
        self.ref = schedule(data)[0]
        self.delta = np.zeros(29)
        self.changes = []
        self.actual = []
        self.contact = []

    def __call__(self, x):
        raw = self.actor(x)
        self.changes.append(float(np.linalg.norm(self.delta)))
        return raw + torch.as_tensor(self.delta, dtype=raw.dtype)

    def observe(self, m, d, floor, feet, forces, speed):
        self.t += 1
        self.actual.append(actual_spacing(m, d, feet))
        self.contact.append(forces)
        self.delta = np.zeros(29)
        if self.t >= 200:
            return
        events = [e for e in self.tasks if e["begin"] <= self.t < e["stop"]]
        if len(events) == 1:
            self.delta = assistance(m, d, feet, self.ref, self.t, events[0], self.mode, self.it, forces)
