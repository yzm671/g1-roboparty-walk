"""Constrained pose repair on the unmodified G1 collision model."""

import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from v13_retarget import Retarget


def reflect(q, names):
    """Sagittal reflection. All G1 pitch/knee/elbow axes are parallel to local Y."""
    out = q.copy()
    out[:, [1, 4, 6]] *= -1
    for j, n in enumerate(names):
        other = n.replace("left_", "right_") if n.startswith("left_") else n.replace("right_", "left_")
        sign = -1 if "roll" in n or "yaw" in n else 1
        out[:, 7 + j] = sign * q[:, 7 + names.index(other)]
    return out


def samples(q, rate=2):
    points = np.empty((rate * (len(q) - 1) + 1, q.shape[1]))
    points[::rate] = q
    a = q[:-1, 3:7]
    b = q[1:, 3:7]
    b = np.where((a * b).sum(1, keepdims=True) < 0, -b, b)
    for j in range(1, rate):
        points[j::rate] = ((rate - j) * q[:-1] + j * q[1:]) / rate
        mid = (rate - j) * a + j * b
        points[j::rate, 3:7] = mid / np.linalg.norm(mid, axis=1, keepdims=True)
    return points


def envelope(x):
    # Carry a brief correction across multiple samples, without averaging away its peak.
    t = np.arange(len(x))
    spread = np.exp(-0.5 * ((t[:, None] - t[None, :]) / 6) ** 2)
    return (spread[:, :, None] * x[None, :, :]).max(1)


class Repair(Retarget):
    def __init__(self, m, data):
        super().__init__(m, data)
        self.floor = m.geom("floor").id
        self.arms = [self.names.index(s + "_shoulder_roll_joint") + 7 for s in ("left", "right")]
        self.arm_bodies = {
            m.body(i).id: int(m.body(i).name.startswith("right_"))
            for i in range(1, m.nbody)
            if any(k in m.body(i).name for k in ("shoulder", "elbow", "wrist", "hand"))
        }
        assert self.legs == list(range(6, 18))
        self.torso = m.body("torso_link").id

    def contacts(self, row):
        self.d.qpos[:] = row
        mj.mj_fwdPosition(self.m, self.d)
        return [c for c in self.d.contact if self.floor not in c.geom]

    def audit(self, q, rate=2):
        pairs = {}
        frames = set()
        for k, row in enumerate(samples(q, rate)):
            for c in self.contacts(row):
                frames.add(k)
                name = "/".join(sorted(self.m.body(i).name for i in self.m.geom_bodyid[c.geom]))
                v = pairs.setdefault(name, {})
                v[k] = max(v.get(k, 0.0), -1000 * float(c.dist))
        return dict(
            frames=sum(k % rate == 0 for k in frames),
            interpolated=sum(k % rate != 0 for k in frames),
            pairs={k: dict(count=len(v), max_mm=max(v.values())) for k, v in pairs.items()},
        )

    def normal(self, c):
        j = np.empty((2, 3, self.m.nv))
        for a, b in zip(j, self.m.geom_bodyid[c.geom]):
            mj.mj_jac(self.m, self.d, a, None, c.pos, b)
        return c.frame[:3] @ (j[1] - j[0])

    def arm_ids(self, c):
        return {self.arm_bodies[b] for b in self.m.geom_bodyid[c.geom] if b in self.arm_bodies}

    def condition(self):
        # Softly constrain both ankle frames and torso attitude. Allow the pelvis
        # to rotate under the torso. The root trajectory stays fixed.
        H = np.eye(18)
        H[:3, :3] *= 2
        for i in (*self.feet, self.torso):
            J = np.empty((6, self.m.nv))
            mj.mj_jacBody(self.m, self.d, J[:3], J[3:], i)
            J = J[:, 3:21]
            J[:3] *= 200 if i != self.torso else 0
            J[3:] *= 22 if i != self.torso else 10
            H += J.T @ J
        return np.linalg.inv(H)

    def repair_lower(self, q):
        for _ in range(16):
            change = np.zeros((201, 18))
            for k, row in enumerate(samples(q)):
                hits = [c for c in self.contacts(row) if not self.arm_ids(c)]
                if not hits:
                    continue
                c = min(hits, key=lambda c: c.dist)
                g = self.normal(c)[3:21]
                step = self.condition() @ g
                step *= (-c.dist + 0.00045) / max(g @ step, 1e-10)
                step /= max(1.0, np.max(abs(step)) / 0.13)
                for i in {k // 2, (k + 1) // 2}:
                    if np.linalg.norm(step) > np.linalg.norm(change[i]):
                        change[i] = step
            if not change.any():
                return
            step = gaussian_filter1d(change, 2.0, axis=0, mode="nearest")
            for pose, delta in zip(q, step):
                if delta.any():
                    mj.mj_integratePos(self.m, pose, np.r_[np.zeros(3), delta, np.zeros(14)], 1.0)
            q[:, 7:] = np.clip(q[:, 7:], self.lo, self.hi)
        raise ValueError(self.audit(q))

    def repair(self, q):
        before = self.audit(q)
        if not before["pairs"]:
            return q, before
        out = q.copy()
        self.repair_lower(out)
        # Shoulder abduction separates crossed wrists. If abduction creates
        # additional contacts, revert it and project on the full arm Jacobian.
        bias = np.zeros((201, 2))
        for _ in range(7):
            inc = np.zeros_like(bias)
            for k, row in enumerate(samples(out)):
                for c in self.contacts(row):
                    for side in self.arm_ids(c):
                        for i in {k // 2, (k + 1) // 2}:
                            inc[i, side] = max(inc[i, side], np.clip(0.012 - 2 * c.dist, 0.012, 0.055))
            if not inc.any():
                return out, before
            bias = envelope(bias + inc)
            if bias.max() > 0.14:
                break
            out[:, self.arms] = q[:, self.arms] + bias * [1, -1]
            out[:, 7:] = np.clip(out[:, 7:], self.lo, self.hi)
        out[:, 22:] = q[:, 22:]
        return self.project_arms(out, 2), before

    def project_arms(self, out, rate):
        for _ in range(30):
            delta = np.zeros((201, 14))
            for k, row in enumerate(samples(out, rate)):
                for c in sorted(self.contacts(row), key=lambda c: c.dist):
                    assert self.arm_ids(c)
                    g = self.normal(c)[21:]
                    for i in {k // rate, (k + rate - 1) // rate}:
                        gap = max(0.0, 0.002 - c.dist - g @ delta[i])
                        delta[i] += g * gap / max(g @ g, 1.0e-7)
            if not delta.any():
                return out
            out[:, 22:] += gaussian_filter1d(np.clip(delta, -0.12, 0.12), 2.0, axis=0, mode="nearest")
            out[:, 7:] = np.clip(out[:, 7:], self.lo, self.hi)
        raise ValueError(self.audit(out, rate))
