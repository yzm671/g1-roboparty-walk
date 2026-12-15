"""Offline balance correction for the reference command only.

Keep endpoints, heading and ankle targets. Validate the full inverse dynamics
after leg IK; the linearized shift is just a proposal, not a feasibility proof.
"""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from evaluate import sha, read, write
from v8_audit import model, bank_data
from v10_sequence import data_path
from v13_balance import pressure


def project(point, centers):
    hull = ConvexHull(centers)
    if (hull.equations[:, :2] @ point + hull.equations[:, 2] <= 0).all():
        return point
    a = centers[hull.vertices]
    v = np.roll(a, -1, axis=0) - a
    t = np.clip(np.sum((point - a) * v, axis=1) / np.sum(v * v, axis=1), 0, 1)
    options = a + t[:, None] * v
    return options[np.linalg.norm(point - options, axis=1).argmin()]


def smooth_shift(proposal, height):
    # Linearized pressure shift from horizontal translation: dx - h/g * ddx.
    # Unit sample weights penalize new pressure errors outside single support.
    n = len(proposal)
    identity = np.eye(n)
    A = identity[1:-1] - np.diff(identity, n=2, axis=0) * (height / 9.81 / 0.02**2)
    result = np.zeros_like(proposal)
    free = slice(2, -2)
    design = np.vstack((A[:, free], 0.4 * identity[:, free]))
    target = np.vstack((proposal[1:-1], np.zeros_like(proposal)))
    result[free] = np.linalg.lstsq(design, target, rcond=None)[0]
    peak = np.linalg.norm(result, axis=1).max()
    return result * min(1.0, 0.04 / max(peak, 1e-9))


class Retarget:
    def __init__(self, m, data):
        self.m = m
        self.d = mj.MjData(m)
        bn = data["body_names"].tolist()
        self.pel = bn.index("pelvis")
        self.names = [m.joint(i).name for i in range(1, m.njnt)]
        self.q = np.empty((201, m.nq))
        q = self.q
        q[:, :3] = data["body_pos_w"][:, self.pel]
        q[:, 3:7] = data["body_quat_w"][:, self.pel][:, [3, 0, 1, 2]]
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1)[:, None]
        q[:, 7:] = data["joint_pos"][:, [data["joint_names"].tolist().index(n) for n in self.names]]
        links = [s + "_ankle_roll_link" for s in ("left", "right")]
        self.feet = [m.body(n).id for n in links]
        self.ids = np.array(
            [
                np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
                for bid in self.feet
            ]
        )
        assert self.ids.shape == (2, 4)
        self.legs = [
            j + 6
            for j, n in enumerate(self.names)
            if any(n.startswith(f"{s}_{p}_") for s in ("left", "right") for p in ("hip", "knee", "ankle"))
        ]
        assert len(self.legs) == 12
        self.speed = np.linalg.norm(data["body_lin_vel_w"][:, [bn.index(t) for t in links]], axis=2)
        self.jac = np.empty((2, 6, m.nv))
        self.lo = m.jnt_range[1:, 0]
        self.hi = m.jnt_range[1:, 1]

    def residual(self, q):
        m, d = self.m, self.d
        gaps = np.zeros((201, 3, 2))
        prev = np.empty(m.nv)
        nxt = np.empty(m.nv)
        selected = []
        for k in range(4, 197):
            side = int(self.speed[k].argmin())
            if self.speed[k, side] > 0.2 or self.speed[k, 1 - side] < 1.0:
                continue
            d.qpos[:] = q[k]
            for col, h in enumerate((2, 3, 4)):
                mj.mj_differentiatePos(m, prev, h * 0.02, q[k - h], q[k])
                mj.mj_differentiatePos(m, nxt, h * 0.02, q[k], q[k + h])
                d.qvel[:] = 0.5 * (prev + nxt)
                mj.mj_forward(m, d)
                d.qacc[:] = (nxt - prev) / (0.02 * h)
                _, c = pressure(m, d)
                if c is None:
                    break
                gaps[k, col] = project(c, d.geom_xpos[self.ids[side], :2]) - c
            else:
                selected.append(k)
        return gaps, selected

    def solve(self, delta):
        m, d = self.m, self.d
        q = self.q.copy()
        indices = [2, *self.legs]
        errors = []
        angles = []
        height_delta = []
        min_z = []
        collisions = []
        prior_contacts = []
        original_pairs = set()
        corrected_pairs = set()
        floor = m.geom("floor").id

        def self_contacts():
            return {
                tuple(sorted(m.body(m.geom_bodyid[g]).name for g in c.geom))
                for c in d.contact
                if floor not in c.geom
            }

        for k, offset in enumerate(delta):
            d.qpos[:] = self.q[k]
            mj.mj_fwdPosition(m, d)
            if contacts := self_contacts():
                prior_contacts.append(k)
                original_pairs.update(contacts)
            goals = d.xpos[self.feet].copy()
            original_z = d.geom_xpos[self.ids, 2] - m.geom_size[self.ids, 0]
            rotation = R.from_matrix(d.xmat[self.feet].reshape(-1, 3, 3))
            if np.linalg.norm(offset) == 0:
                if contacts:
                    collisions.append(k)
                    corrected_pairs.update(contacts)
                min_z.append(original_z.min())
                continue
            d.qpos[:2] += offset
            for step in range(36):
                mj.mj_fwdPosition(m, d)
                diff = goals - d.xpos[self.feet]
                dr = (rotation * R.from_matrix(d.xmat[self.feet].reshape(-1, 3, 3)).inv()).as_rotvec()
                if step == 35 or (np.max(abs(diff)) < 1.0e-6 and np.max(abs(dr)) < 1.0e-5):
                    break
                for j, bid in enumerate(self.feet):
                    mj.mj_jacBody(m, d, self.jac[j, :3], self.jac[j, 3:], bid)
                mat = self.jac.reshape(12, -1)[:, indices].copy()
                mat[[3, 4, 5, 9, 10, 11]] *= 0.2
                rhs = np.c_[diff, 0.2 * dr].ravel()
                mat[:, 0] *= 0.12
                update = mat.T @ np.linalg.solve(mat @ mat.T + np.eye(12) * 1.0e-6, rhs)
                update[0] *= 0.12
                d.qpos[2] += np.clip(update[0], -0.008, 0.008)
                d.qpos[np.array(self.legs) + 1] += np.clip(update[1:], -0.12, 0.12)
                d.qpos[7:] = np.clip(d.qpos[7:], self.lo, self.hi)
            # Joint limits can change sole roll. Remove any resulting
            # penetration by the minimum vertical translation of the pose.
            bottom = (d.geom_xpos[self.ids, 2] - m.geom_size[self.ids, 0]).min()
            if bottom < 0:
                d.qpos[2] -= bottom
                mj.mj_fwdPosition(m, d)
                diff = goals - d.xpos[self.feet]
            q[k] = d.qpos
            errors.append(np.linalg.norm(diff, axis=1).max())
            angles.append(np.linalg.norm(dr, axis=1).max())
            z = d.geom_xpos[self.ids, 2] - m.geom_size[self.ids, 0]
            height_delta.append(abs(z - original_z).max())
            min_z.append(z.min())
            if contacts := self_contacts():
                collisions.append(k)
                corrected_pairs.update(contacts)
        return q, dict(
            fk_mm=float(1000 * max(errors, default=0.0)),
            angle_deg=float(np.rad2deg(max(angles, default=0.0))),
            collisions=collisions,
            original_contacts=prior_contacts,
            original_pairs=sorted(original_pairs),
            corrected_pairs=sorted(corrected_pairs),
            sole_delta_mm=float(1000 * max(height_delta, default=0.0)),
            min_clearance_mm=float(1000 * min(min_z, default=0.0)),
        )

    def fit(self):
        old, ks = self.residual(self.q)
        assert ks
        proposal = np.zeros((201, 2))
        proposal[ks] = np.median(old[ks], axis=1)
        delta = smooth_shift(proposal, float(np.mean(self.q[:, 2])))
        q, check = self.solve(delta)
        new, after = self.residual(q)
        valid = sorted(set(ks) & set(after))

        def summarize(g):
            distance = np.linalg.norm(g[valid], axis=2) * 100
            return dict(
                outside=int((distance.min(1) > 2.0).sum()),
                median_cm=float(np.median(distance)),
                mean_cm=float(distance.mean()),
                max_cm=float(distance.max()),
            )

        assert np.array_equal(self.q[[0, 1, -2, -1]], q[[0, 1, -2, -1]])
        correction = q - self.q
        return correction, dict(
            **check,
            before=summarize(old),
            after=summarize(new),
            common=len(valid),
            removed=sorted(set(ks) - set(after)),
            shift_cm=float(100 * np.linalg.norm(correction[:, :3], axis=1).max()),
            joint_deg=float(np.rad2deg(abs(correction[:, 7:]).max())),
        )


def main(root, out, assets):
    manifest = read(root / "data/g1_multi_v2/manifest.json")
    assert sha(model(root)) == manifest["xml_sha256"]
    m = mj.MjModel.from_xml_path(str(model(root)))
    names, bank, _, table = bank_data(assets)
    scenes = {}
    from v9_support import schedule

    for i, *_ in table:
        x = {
            key: (v[i * 201 : (i + 1) * 201] if v.ndim and len(v) == 65 * 201 else v)
            for key, v in bank.items()
        }
        if any(e["behind"] for e in schedule(x)[1]):
            scenes[names[i]] = x
    path = data_path(root, "dev_00")
    assert sha(path) == next(r["ref_sha256"] for r in manifest["scenes"] if r["name"] == "dev_00")
    with np.load(path) as f:
        scenes["dev_00"] = dict(f)
    reports = {}
    for name, data in scenes.items():
        fit = Retarget(m, data)
        delta, report = fit.fit()
        print(name, report, flush=True)
        np.savez(out / (name + ".npz"), delta=delta, names=np.array(fit.names))
        reports[name] = dict(**report, sha256=sha(out / (name + ".npz")))
    write(out / "retarget.json", reports)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
