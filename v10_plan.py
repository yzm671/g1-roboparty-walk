"""CPU event planning on the original G1 dynamics and a frozen actor.

The planner sees the current simulator state and a finite reference. Hypothetical
rollouts never see future perturbations or the actual future state.
"""

import numpy as np
import mujoco as mj
import torch

from contact_metrics import segments, integral_cm
from evaluate import contacts
from v7_event import actual_spacing
from v9_support import assistance, clip_norm, schedule
from v9_eval import Trace, contact_stats

TAIL = 32
# No correction, single components, smaller and full virtual forces.
PROFILES = (
    ("base", 0.0),
    ("lift", 1.0),
    ("guide", 0.5),
    ("guide", 1.0),
    ("both", 0.5),
    ("both", 1.0),
    ("free", 0.5),
    ("free", 1.0),
)
OPTIONS = [(mode, amount, brake) for mode, amount in PROFILES for brake in (False, True)]


def windows(events, first, cap):
    starts = [max(first + 1, e["begin"]) for e in events]
    out = {}
    for i, e in enumerate(events):
        begin = starts[i]
        stop = min(cap, starts[i + 1] if i + 1 < len(events) else cap, e["stop"] + TAIL)
        if begin < e["start"] and stop >= e["end"]:
            out[begin] = (e, stop)
    return out


def brake(m, d, bid, side, it):
    # Slow the lowest sole sphere tangentially only in terminal descent.
    # Compute its surface velocity, including the foot's angular velocity.
    out = np.zeros(29)
    ids = np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
    assert len(ids) == 4
    z = d.geom_xpos[ids, 2] - m.geom_size[ids, 0]
    p = d.geom_xpos[ids[z.argmin()]].copy()
    p[2] = z.min()
    if p[2] > 0.065:
        return out
    jac = np.empty((3, m.nv))
    mj.mj_jac(m, d, jac, None, p, bid)
    vel = jac @ d.qvel
    if vel[2] >= -0.05 or p[2] > -0.10 * vel[2]:
        return out
    force = clip_norm(-40 * vel[:2], 52.0)
    tau = jac[:2].T @ force
    prefix = ("left_", "right_")[side]
    for j, n in enumerate(it["act_joint_names"]):
        if n.startswith(tuple(prefix + t + "_" for t in ("hip", "knee", "ankle"))):
            motor = it["motors"][n]
            lim = 0.2 * motor["max_torque"]
            out[j] = np.clip(tau[m.jnt_dofadr[m.joint(n).id]], -lim, lim) / (
                motor["kp"] * it["action_scale"][j]
            )
    return out


def residual(option, m, d, feet, loads, it, ref, event, t):
    mode, scale, damp = option
    if t < event["stop"]:
        return scale * assistance(m, d, feet, ref, t, event, mode, it, loads)
    v = np.zeros(29)
    if damp and t < event["stop"] + TAIL:
        for j, bid in enumerate(feet):
            if loads[j] < 20:
                v += brake(m, d, bid, j, it)
    return v


def landing(f, v, touch, side, begin):
    result = contact_stats(f, v, touch, 1 - side)
    # Landing is a fresh contact on the original support side. Never count
    # a stance already loaded at the branch boundary as a new landing.
    arrivals = []
    for a, b in segments(f[:, side] >= 20):
        if a == 0 or b - a < 21:
            continue
        arrivals.append(
            dict(
                ms=int(begin * 20 + 2 * (a + 1)),
                duration_ms=int(2 * (b - a - 1)),
                entry_cm=integral_cm(v[a : a + 21, side], 500),
                speed_m_s=float(v[a, side]),
                open_end=bool(b == len(f)),
            )
        )
    x = f[9::10]
    y = v[9::10]
    low = [integral_cm(y[a:b, j], 50) for j in range(2) for a, b in segments(x[:, j] >= 20) if b - a >= 5]
    result.update(
        arrivals=arrivals,
        entry_cm=max((a["entry_cm"] for a in arrivals), default=0.0),
        peak50_cm=max(low, default=0.0),
    )
    return result


def objective(row):
    # Terms use cm and 2 ms contact counts. Keep the scoring rule identical
    # on all clips, including incomplete lookahead near the end of the bank.
    peak = row["peak_cm"] or 0.0
    return (
        row["rms_cm"] / 10
        + row["root_cm"] / 15
        + row["end_cm"] / 20
        + 0.35 * row["all_cm"]
        + 0.15 * row["short_cm"]
        + 0.6 * row["entry_cm"]
        + max(peak, row["peak50_cm"]) / 2
        + row["self_samples"] / 20
        - 2.5 * min(1.0, row["consecutive"] / 5)
    )


def select(rows):
    # Compare each intervention to an unmodified continuation of exactly
    # the same state. Keep the native action if all viable branches regress.
    base = rows[0]
    viable = []
    for j, r in enumerate(rows):
        if not r["complete"]:
            continue
        if base["complete"] and j:
            if r["self_samples"] > base["self_samples"]:
                continue
            if r["all_cm"] > base["all_cm"]:
                continue
            if (r["peak_cm"] or 0.0) > max(2.0, base["peak_cm"] or 0.0):
                continue
            if r["peak50_cm"] > max(2.0, base["peak50_cm"]):
                continue
            if r["entry_cm"] > max(2.0, base["entry_cm"]):
                continue
            if min(r["consecutive"], 5) < min(base["consecutive"], 5):
                continue
            if r["rms_cm"] > base["rms_cm"]:
                continue
        viable.append(j)
    return min(viable, key=lambda i: rows[i]["cost"], default=0), viable


class LandingPlan:
    def __init__(self, actor, it, data, events, first, cap):
        self.actor, self.it = actor, it
        self.first = first
        self.ref = schedule(data)[0]
        self.root = data["body_pos_w"][:, data["body_names"].tolist().index("pelvis")]
        self.windows = windows(events, first, cap)
        self.active = None
        self.plans = []
        self.expected = {}
        self.changes = []
        self.actual = []

    def branch(self, m, d, floor, feet, act, observe, advance, terminate, t, event, end, option):
        sim = self.sim
        mj.mj_copyData(sim, m, d)
        tap = Trace()
        xy = []
        errors = []
        state = []
        last = None
        for j in range(t, end):
            if j > t:
                ob = observe(j - self.first, sim, last)
                raw = self.actor(torch.from_numpy(ob[None]))[0].numpy()
            else:
                raw = act
            loads = contacts(m, sim, floor, feet)[0]
            u = residual(option, m, sim, feet, loads, self.it, self.ref, event, j)
            last = raw + u.astype(np.float32)
            advance(sim, last, tap)
            if not np.isfinite(sim.qpos).all() or not np.isfinite(sim.qvel).all():
                raise FloatingPointError("invalid candidate state")
            fail = terminate(sim, j - self.first, contacts(m, sim, floor, feet)[2])
            if fail:
                return dict(complete=False, reason=fail, at=j + 1), []
            xy.append(actual_spacing(m, sim, feet))
            errors.append(100 * float(np.linalg.norm(sim.qpos[:2] - self.root[min(j + 1, 200), :2])))
            state.append(np.r_[sim.qpos, sim.qvel])
        x = np.array(xy)
        a, b = event["start"], event["end"]
        w = x[max(0, a - 5 - t - 1) : b + 5 - t]
        aligned = (w[:, 0] * event["x"] > 0) & (w[:, 1] < 0)
        delta = x[a - t - 1 : b - t] - self.ref[a : b + 1, :2]
        assert len(delta) == b - a + 1
        f, v = np.asarray(tap.rows).transpose(1, 0, 2)
        r = landing(f, v, tap.touch, 1 - event["swing"], t)
        r.update(
            complete=True,
            root_cm=float(np.mean(errors)),
            end_cm=errors[-1],
            rms_cm=float(100 * np.sqrt((delta**2).sum(1).mean())),
            consecutive=max((int(q - p) for p, q in segments(aligned)), default=0),
        )
        r["cost"] = objective(r)
        self.segment = last, tap, errors
        return r, state

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        t = k + self.first
        if t in self.windows:
            e, end = self.windows[t]
            if not hasattr(self, "sim"):
                self.sim = mj.MjData(m)
            rows = []
            states = []
            for option in OPTIONS:
                row, q = self.branch(m, d, floor, feet, act, observe, advance, terminate, t, e, end, option)
                rows.append(row)
                states.append(q)
            pick, viable = select(rows)
            self.plans.append(
                dict(
                    start=e["start"],
                    begin=t,
                    end=end,
                    tail_ms=(end - e["stop"]) * 20,
                    truncated=end < e["stop"] + TAIL,
                    selected=pick,
                    feasible=viable,
                    rows=rows,
                )
            )
            self.active = (e, end, OPTIONS[pick])
            self.expected.update({t + i + 1: st for i, st in enumerate(states[pick])})
        if self.active is None or t >= self.active[1]:
            self.changes.append(0.0)
            return act
        e, end, option = self.active
        u = residual(option, m, d, feet, contacts(m, d, floor, feet)[0], self.it, self.ref, e, t)
        self.changes.append(float(np.linalg.norm(u)))
        return act + u.astype(np.float32)

    def observe(self, m, d, floor, feet, forces, speed):
        self.actual.append(actual_spacing(m, d, feet))
        t = self.first + len(self.actual)
        if t in self.expected:
            error = float(np.max(np.abs(self.expected.pop(t) - np.r_[d.qpos, d.qvel])))
            self.plans[-1]["max_error"] = max(error, self.plans[-1].get("max_error", 0.0))
