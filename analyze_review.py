"""Quantify failures and command coverage from frozen CPU traces. No model selection."""

import argparse
import hashlib
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation as R


def load(file):
    with np.load(file, allow_pickle=False) as z:
        return dict(z)


def source_stats(file, row):
    # LAFAN1: Y up, intrinsic ZYX. Forward kinematics only for the spine.
    text = file.read_bytes()
    assert hashlib.sha256(text).hexdigest() == row["sha256"]
    lines = text.decode().splitlines()
    channels = {}
    offset = {}
    count = 0
    name = None
    for n, line in enumerate(lines):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "MOTION":
            break
        if parts[0] in ("ROOT", "JOINT"):
            name = parts[1]
        elif parts[0] == "End":
            name = None
        elif name and parts[0] == "OFFSET":
            offset[name] = np.array(parts[1:], float)
        elif name and parts[0] == "CHANNELS":
            assert parts[-3:] == ["Zrotation", "Yrotation", "Xrotation"]
            count += int(parts[1])
            channels[name] = slice(count - 3, count)
    assert abs(float(lines[n + 2].split(":")[1]) * 30 - 1) < 1e-4
    k = n + 3 + row["start"]
    values = np.array([np.fromstring(line, dtype=float, sep=" ") for line in lines[k : k + 121]])
    assert values.shape == (121, count)
    rotation = R.from_euler("ZYX", values[:, channels["Hips"]], degrees=True)
    delta = np.zeros((121, 3))
    for link in ("Spine", "Spine1", "Spine2", "Neck"):
        delta += rotation.apply(offset[link])
        rotation = rotation * R.from_euler("ZYX", values[:, channels[link]], degrees=True)
    lean = np.rad2deg(np.arccos(np.clip(delta[:, 1] / np.linalg.norm(delta, axis=1), -1, 1)))
    return dict(hip_neck_deg=[float(f(lean)) for f in (np.min, np.median, np.max)], series=lean.tolist())


def command_stats(z):
    bn = z["body_names"].tolist()
    q = z["body_quat_w"][:, bn.index("torso_link")]
    tilt = np.rad2deg(np.arccos(np.clip(R.from_quat(q).as_matrix()[:, 2, 2], -1, 1)))
    p = z["body_pos_w"][:, bn.index("pelvis"), :2].astype(float)
    v = (p[10:] - p[:-10]) / 0.2
    dv = np.linalg.norm(v[20:] - v[:-20], axis=1)
    return dict(
        peak_tilt=float(tilt.max()),
        median_tilt=float(np.median(tilt)),
        min_tilt=float(tilt.min()),
        share_over_50=float((tilt > 50).mean()),
        peak_speed=float(np.linalg.norm(v, axis=1).max()),
        delta_v=float(dv.max()),
        delta_v_centers=[int(dv.argmax() + 5), int(dv.argmax() + 25)],
        delta_v_2nd_half=float(dv[95:].max()),
        directness=float(np.linalg.norm(p[-1] - p[0]) / np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
    )


def trace(a):
    n = len(a["idx"])
    r = R.from_euler("ZYX", a["ref_torso_rpy"][:, ::-1], degrees=True)
    tilt_ref = np.rad2deg(np.arccos(np.clip(r.as_matrix()[:, 2, 2], -1, 1)))
    j = a["jnames"].tolist().index("left_knee_joint")
    data = dict(
        xy=a["xy_cm"],
        dz=a["dz_cm"],
        tilt=a["tilt"],
        ref_tilt=tilt_ref[a["idx"]],
        left=a["forces"][:, 0],
        right=a["forces"][:, 1],
        knee=a["joint_delta"][:, j],
        heading=a["heading_error"],
        vx=a["qvel"][:, 0],
        vy=a["qvel"][:, 1],
        dx=100 * a["err_xy"][:, 0],
        dy=100 * a["err_xy"][:, 1],
        pos_x=100 * (a["qpos"][:, 0] - a["ref_xyz"][0, 0]),
        pos_y=100 * (a["qpos"][:, 1] - a["ref_xyz"][0, 1]),
        ref_x=100 * (a["ref_xyz"][a["idx"], 0] - a["ref_xyz"][0, 0]),
        ref_y=100 * (a["ref_xyz"][a["idx"], 1] - a["ref_xyz"][0, 1]),
    )
    assert all(len(x) == n for x in data.values())
    return {k: np.round(x, 4).tolist() for k, x in data.items()}


def main():
    p = argparse.ArgumentParser()
    for arg in ("bank", "lafan", "frames"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    manifest = json.loads((args.bank / "manifest.json").read_text())
    commands = {}
    raw = {}
    for row in manifest["scenes"]:
        name = row["name"]
        ref = args.bank / "refs" / (name + ".npz")
        assert hashlib.sha256(ref.read_bytes()).hexdigest() == row["ref_sha256"]
        commands[name] = dict(split=row["split"], **command_stats(load(ref)))
        if name in ("test_02", "holdout_01", "test_00", "dev_02"):
            raw[name] = source_stats(args.lafan / row["source"], row)
    curves = {}
    summary = json.loads((args.frames / "diagnostics.json").read_text())
    for name in ("original", "test_02", "holdout_01", "holdout_05", "dev_00"):
        curves[name] = {}
        for i in summary["policies"]:
            z = load(args.frames / f"{name}_{i}.npz")
            results = summary["policies"][i]["results"][name]
            assert len(z["idx"]) == results["steps"]
            curves[name][i] = trace(z)
    t = curves["test_02"]["1300"]
    assert len(t["xy"]) == 160 and t["dz"][-1] < -25 and min(t["dz"][:-1]) >= -25
    assert all(max(t["left"][j], t["right"][j]) < 20 for j in range(149, 154))
    data = dict(commands=commands, source=raw, curves=curves)
    (args.frames / "details.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    for n, q in raw.items():
        print(n, q["hip_neck_deg"], commands[n])


if __name__ == "__main__":
    main()
