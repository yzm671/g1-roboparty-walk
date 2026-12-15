"""Offline, state-conditioned transfer planning. Only bounded PD commands are changed."""

from dataclasses import dataclass, asdict
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from evaluate import contacts
from contact_metrics import segments
from v9_support import basis, clip_norm, schedule
from v10_plan import residual, OPTIONS, landing
from v11_transfer import demand, support
from v11_entry import heading
from v11_forefoot import ankle_step


@dataclass(frozen=True)
class Profile:
    name: str
    option: int
    clear: str = "none"
    wait: bool = False
    slow: bool = False
    transfer: bool = False


# Matched V10 / V11 controls, then coupled clearance and braking hypotheses.
NATIVE = Profile("native", 0)
PRIOR = Profile("v10", 9)
GUIDE = Profile("guide", 6)
ANKLE = Profile("ankle", 6, "ankle")
WAIT = Profile("wait", 6, "ankle", True)
COUPLED = Profile("coupled", 6, "leg", True, True)
FLOW = Profile("flow", 6, "leg", True, False)
BRAKE = Profile("brake", 6, "ankle", True, True)
ARMS = (GUIDE, ANKLE, WAIT, BRAKE, COUPLED, FLOW)


def brake_weight(height, vertical, loaded, terminal):
    # Earlier of imminent contact and reference deceleration. Avoid accelerating a planted sole.
    if loaded:
        return 1.0
    if vertical >= 0 or height > 0.065:
        return 0.0
    t = max(0.0, height) / (-vertical)
    return float(np.clip(1 - t / (0.10 if terminal else 0.04), 0.0, 1.0))


def motion_bounds(speed, e):
    a, b = e["begin"], e["stop"]
    peak = a + int(np.argmax(speed[a:b]))
    slow = next((j for j in range(peak, b) if speed[j] < 1.0), b)
    return peak, slow


class Window:
    def __init__(self, data, it, event, pre=None):
        self.e, self.it, self.pre = event, it, pre
        self.ref = schedule(data)[0]
        self.side = event["swing"]
        prefix = ("left_", "right_")[self.side]
        self.names = it["act_joint_names"]
        self.joints = [
            j
            for j, n in enumerate(self.names)
            if n.startswith(tuple(prefix + x + "_" for x in ("hip", "knee", "ankle")))
        ]
        assert len(self.joints) == 6
        self.ankle = self.names.index(prefix + "ankle_pitch_joint")
        self.limits = np.array(
            [0.25 * it["motors"][n]["max_torque"] / it["motors"][n]["kp"] for n in self.names]
        )
        self.scales = np.asarray(it["action_scale"])
        names = data["body_names"].tolist()
        foot = names.index(prefix + "ankle_roll_link")
        self.pos = data["body_pos_w"][:, foot]
        self.rot = R.from_quat(data["body_quat_w"][:, foot])
        self.speed = np.linalg.norm(data["body_lin_vel_w"][:, foot], axis=-1)
        self.peak, self.slow = motion_bounds(self.speed, event)
        pelvis = names.index("pelvis")
        self.root = data["body_pos_w"][:, pelvis]
        yaw = R.from_quat(data["body_quat_w"][:, pelvis]).as_euler("ZYX")[:, 0]
        self.goal = np.array([(basis(y).T @ v)[:2] for y, v in zip(yaw, data["body_lin_vel_w"][:, pelvis])])

    def sole(self, m, d, bid, k):
        ids = np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
        assert len(ids) == 4
        z = d.geom_xpos[ids, 2] - m.geom_size[ids, 0]
        ref = self.pos[k + 1, 2] + self.rot[k + 1].apply(m.geom_pos[ids])[:, 2] - m.geom_size[ids, 0]
        return ids, z, ref

    def adjust(self, m, d, bid, k, profile, loaded, stance, base, act):
        ids, z, ref = self.sole(m, d, bid, k)
        cols = self.joints
        dofs = [m.jnt_dofadr[m.joint(self.names[i]).id] for i in cols]
        jac = np.empty((3, m.nv))
        delta = np.zeros(29)
        if k < self.slow and profile.clear == "ankle":
            front = np.flatnonzero(m.geom_pos[ids, 0] > 0)
            i = front[np.argmin(z[front])]
            mj.mj_jac(m, d, jac, None, d.geom_xpos[ids[i]], bid)
            predicted = z[i] + 0.02 * (jac[2] @ d.qvel)
            delta[self.ankle] = ankle_step(jac[2, dofs[cols.index(self.ankle)]], ref[front].min() - predicted)
        if k < self.slow and profile.clear == "leg" and stance:
            # Raise the whole sole from the two lowest front/rear points.
            # Limit knee/hip changes and let ankle pitch correct front-rear tilt.
            rows = []
            gaps = []
            for positive in [True, False]:
                pair = np.flatnonzero((m.geom_pos[ids, 0] > 0) == positive)
                i = pair[np.argmin(z[pair])]
                mj.mj_jac(m, d, jac, None, d.geom_xpos[ids[i]], bid)
                rows.append(jac[2, dofs])
                predicted = z[i] + 0.02 * (jac[2] @ d.qvel)
                gaps.append(np.clip(ref[pair].min() - predicted, 0, 0.03))
            J = np.array(rows)
            delta[cols] = np.clip(J.T @ np.linalg.solve(J @ J.T + 0.06**2 * np.eye(2), gaps), -0.16, 0.16)
        if profile.slow:
            i = int(z.argmin())
            point = d.geom_xpos[ids[i]].copy()
            point[2] = z[i]
            mj.mj_jac(m, d, jac, None, point, bid)
            vel = jac @ d.qvel
            w = brake_weight(z[i], vel[2], loaded, k >= self.slow)
            if w:
                # Reduce the horizontal guide before touchdown and oppose the
                # current *surface* velocity, including ankle rotation.
                tau = jac[:2, dofs].T @ clip_norm(-40 * vel[:2], 52.0)
                for j, t in zip(cols, tau):
                    delta[j] += w * (
                        t / self.it["motors"][self.names[j]]["kp"] - float(base[j] - act[j]) * self.scales[j]
                    )
        new = base.copy()
        for j in cols:
            if delta[j]:
                old = float(base[j] - act[j]) * self.scales[j]
                # V11 adds a Python scalar to a float32 action. NumPy float64
                # addition rounds at a different point in the closed loop.
                increment = float(np.clip(old + delta[j], -self.limits[j], self.limits[j]) - old)
                new[j] += increment / float(self.scales[j])
        return new

    def guide(self, profile, m, d, feet, loads, k):
        return residual(OPTIONS[profile.option], m, d, feet, loads, self.it, self.ref, self.e, k)

    def action(self, profile, m, d, floor, feet, k, act, previous=None):
        e = self.e
        loads = contacts(m, d, floor, feet)[0]
        if k < e["begin"]:
            base = act if previous is None else previous[0].action(previous[1], m, d, floor, feet, k, act)
            if self.pre and profile.transfer and self.pre["peak"] <= k < self.pre["entry"]:
                f = demand(d.qvel[:3], self.goal[k], heading(d), "lateral", m.body_mass.sum())
                w = min(1, (k - self.pre["peak"] + 1) / 4, (self.pre["entry"] - k) / 4)
                cmd = base - act + w * support(m, d, feet, self.it, loads, f)
                cap = self.limits / self.scales
                return act + np.clip(cmd, -cap, cap).astype(np.float32)
            return base
        u = self.guide(profile, m, d, feet, loads, k)
        base = act + u.astype(np.float32)
        if profile.clear == "none":
            return base
        loaded = loads[self.side] >= 20
        if profile.wait and loaded:
            base = act
        if k >= e["stop"] and (not profile.slow or k >= e["k"] + 5 or loaded):
            return base
        return self.adjust(m, d, feet[self.side], k, profile, loaded, loads[1 - self.side] >= 20, base, act)


def transfer_stats(tap, first, e):
    """Right endpoints at 2 ms. Preserve brief re-contacts as well as landings."""
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    s = e["swing"]
    a = max(0, (e["begin"] - first) * 10)
    b = min(len(f), (e["k"] + 5 - first) * 10)
    assert b > a
    load = f[:, s] >= 20
    support_mask = f[:, 1 - s] >= 20
    arrivals = []
    for p, q in segments(load):
        if p == 0 or not a <= p < b:
            continue
        arrivals.append(
            dict(
                ms=int(first * 20 + 2 * (p + 1)),
                samples=int(q - p),
                speed=float(v[p, s]),
                supported=bool(support_mask[p]),
                cm=float(0.2 * v[p : min(q, p + 20), s].sum()),
            )
        )
    early = slice(a, b)
    return dict(
        arrivals=arrivals,
        first_speed=arrivals[0]["speed"] if arrivals else None,
        peak_entry=max((r["speed"] for r in arrivals), default=0.0),
        loaded_ms=int(2 * load[early].sum()),
        support_ms=int(2 * support_mask[early].sum()),
        swing_cm=float(0.2 * v[early, s].sum()),
        stance_cm=float(0.2 * v[early, 1 - s].sum()),
        double_cm=float(0.2 * v[early, s][support_mask[early]].sum()),
    )


def score(tap, first, w, xy, errors, profile):
    e = w.e
    x = np.asarray(xy)
    a, b = e["start"], e["end"]
    delta = x[a - first - 1 : b - first] - w.ref[a : b + 1, :2]
    assert len(delta) == b - a + 1
    cropped = x[max(0, a - first - 6) : min(200, b + 5) - first]
    right = (cropped[:, 0] * e["x"] > 0) & (cropped[:, 1] < 0)
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    r = landing(f, v, tap.touch, w.side, first)
    r.pop("arrivals")
    transfer = transfer_stats(tap, first, e)
    r.update(
        complete=True,
        profile=asdict(profile),
        transfer=transfer,
        consecutive=max((int(j - i) for i, j in segments(right)), default=0),
        depth_cm=float(-100 * min(cropped[right, 1], default=0.0)),
        rms_cm=float(100 * np.sqrt((delta**2).sum(1).mean())),
        root_cm=float(np.mean(errors)),
        end_cm=errors[-1],
    )
    # Include the approach, both feet and the landing tail. A longer crossing
    # than the acceptance threshold cannot compensate for excess slip.
    r["cost"] = (
        r["all_cm"] / 8
        + max(r["peak_cm"] or 0, r["peak50_cm"]) / 2
        + r["rms_cm"] / 8
        + r["root_cm"] / 15
        + r["end_cm"] / 12
        + r["self_samples"] / 20
        + transfer["double_cm"] / 5
        + transfer["peak_entry"] * 0.6
        + 4.0 * max(0, 1 - r["consecutive"] / 5)
        + max(0, 1 - r["depth_cm"] / 10)
    )
    return r


def choose(rows):
    complete = [j for j, r in enumerate(rows) if r["complete"]]
    if not complete:
        return 0
    base = rows[0]
    if base["complete"]:
        complete = [i for i in complete if min(5, rows[i]["consecutive"]) >= min(5, base["consecutive"])]
    return min(complete, key=lambda i: rows[i]["cost"])
