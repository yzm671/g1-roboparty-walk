"""Finite-difference reference inverse dynamics. This only tests a contact hypothesis."""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from evaluate import write, sha, read, INTERFACE
from v8_audit import model, bank_data
from v9_support import schedule
from v10_sequence import data_path


def polygon_gap(point, centers):
    hull = ConvexHull(centers)
    if (hull.equations[:, :2] @ point + hull.equations[:, 2] <= 1.0e-10).all():
        return 0.0
    a = centers[hull.vertices]
    v = np.roll(a, -1, axis=0) - a
    t = np.clip(np.sum((point - a) * v, axis=1) / np.sum(v * v, axis=1), 0, 1)
    return float(np.linalg.norm(point - a - t[:, None] * v, axis=1).min())


def pressure(m, d):
    tau = np.empty(m.nv)
    mj.mj_rne(m, d, 1, tau)
    F = tau[:3]
    M = d.xmat[1].reshape(3, 3) @ tau[3:6] + np.cross(d.qpos[:3], F)
    return F, np.array([-M[1], M[0]]) / F[2] if F[2] > 0.2 * m.body_mass.sum() * 9.81 else None


def balance(m, x):
    bn = x["body_names"].tolist()
    i = bn.index("pelvis")
    q = np.empty((201, m.nq))
    q[:, :3] = x["body_pos_w"][:, i]
    q[:, 3:7] = x["body_quat_w"][:, i][:, [3, 0, 1, 2]]
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1)[:, None]
    q[:, 7:] = x["joint_pos"][:, [x["joint_names"].tolist().index(m.joint(j).name) for j in range(1, 30)]]
    names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    feet = [m.body(t).id for t in names]
    ids = np.array(
        [np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)) for bid in feet]
    )
    speed = np.linalg.norm(x["body_lin_vel_w"][:, [bn.index(t) for t in names]], axis=2)
    d = mj.MjData(m)
    prev_velocity = np.empty(m.nv)
    r = np.empty(m.nv)
    rows = []
    for k in range(4, 197):
        d.qpos[:] = q[k]
        d.qvel[:] = 0.0
        mj.mj_forward(m, d)
        d.qacc[:] = 0.0
        force, static = pressure(m, d)
        assert np.max(abs(static - d.subtree_com[1, :2])) < 1.0e-7
        assert np.max(abs(d.xpos[feet] - x["body_pos_w"][k, [bn.index(t) for t in names]])) < 0.001
        pos = d.geom_xpos[ids, :2].copy()
        bottom = (d.geom_xpos[ids, 2] - m.geom_size[ids, 0]).min(1)
        s = int(np.argmin(speed[k]))
        gaps = []
        both = []
        for h in (2, 3, 4):
            mj.mj_differentiatePos(m, prev_velocity, h * 0.02, q[k - h], q[k])
            mj.mj_differentiatePos(m, r, h * 0.02, q[k], q[k + h])
            d.qvel[:] = (prev_velocity + r) / 2
            mj.mj_forward(m, d)
            d.qacc[:] = (r - prev_velocity) / (0.02 * h)
            force, c = pressure(m, d)
            gaps.append(None if c is None else polygon_gap(c, pos[s]) * 100)
            both.append(None if c is None else polygon_gap(c, pos.reshape(-1, 2)) * 100)
        rows.append(
            dict(
                k=k,
                stance=s,
                speed=speed[k].tolist(),
                bottom_mm=(bottom * 1000).tolist(),
                single=speed[k, s].item() <= 0.2 and speed[k, 1 - s].item() >= 1.0,
                single_gap_cm=gaps,
                dual_gap_cm=both,
            )
        )

    def summarize(group):
        viable = [a for a in group if a["single"] and None not in a["single_gap_cm"]]
        return dict(
            frames=len(viable),
            outside=sum(min(a["single_gap_cm"]) > 2 for a in viable),
            both_outside=sum(min(a["dual_gap_cm"]) > 2 for a in viable),
            max_cm=max((min(a["single_gap_cm"]) for a in viable), default=None),
        )

    return dict(
        summary=summarize(rows),
        windows=[
            dict(peak=e["k"], **summarize([r for r in rows if e["begin"] <= r["k"] < e["stop"]]))
            for e in schedule(x)[1]
            if e["behind"]
        ],
        rows=rows,
    )


def main(root, out, assets):
    it = read(INTERFACE)
    manifest = read(root / "data/g1_multi_v2/manifest.json")
    assert sha(model(root)) == manifest["xml_sha256"]
    m = mj.MjModel.from_xml_path(str(model(root)))
    samples = {}
    for name in ("original", "dev_00"):
        checksum = (
            it["motion_sha256"]
            if name == "original"
            else next(a["ref_sha256"] for a in manifest["scenes"] if a["name"] == name)
        )
        assert sha(data_path(root, name)) == checksum
        with np.load(data_path(root, name)) as f:
            samples[name] = dict(f)
    names, bank, _, table = bank_data(assets)
    for i, *_ in table:
        x = {
            key: (v[i * 201 : (i + 1) * 201] if v.ndim and len(v) == 65 * 201 else v)
            for key, v in bank.items()
        }
        if any(e["behind"] for e in schedule(x)[1]):
            samples[names[i]] = x
    results = {}
    for name, x in samples.items():
        result = balance(m, x)
        print(name, result["summary"], flush=True)
        results[name] = result
    write(out / "balance.json", results)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
