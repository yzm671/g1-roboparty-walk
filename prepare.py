import json, importlib.util, hashlib, os
from pathlib import Path
import mujoco, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

out = Path(os.environ["MULTI_DATA"])
root = out.parents[1]
asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.urdf"
sp = mujoco.MjSpec.from_file(str(asset))
sp.compiler.fusestatic = False
sp.compiler.meshdir = "."
sp.body("pelvis").add_freejoint(name="floating_base")
m = sp.compile()
joints = [m.joint(int(i)).name for i in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)]
bodies = [m.body(i).name for i in range(1, m.nbody)]
spec = importlib.util.spec_from_file_location(
    "conv", root / "repo/robolab/scripts/tools/hhtools/convert_motion.py"
)
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
limits = m.jnt_range[[m.joint(n).id for n in joints]]
xml = mujoco.MjModel.from_xml_path(str(asset.with_suffix(".xml")))
feet = []
for side in ("left", "right"):
    link = side + "_ankle_roll_link"
    ids = np.flatnonzero((xml.geom_bodyid == xml.body(link).id) & (xml.geom_contype != 0))
    assert len(ids) == 4 and (xml.geom_type[ids] == mujoco.mjtGeom.mjGEOM_SPHERE).all()
    feet.append((bodies.index(link), xml.geom_pos[ids], xml.geom_size[ids, 0]))


def clearance(d):
    heights = []
    for i, pos, r in feet:
        rot = Rotation.from_quat(d["body_quat_w"][:, i]).as_matrix()
        heights.append(d["body_pos_w"][:, i, 2, None] + rot[:, 2, :] @ pos.T - r)
    return np.hstack(heights).min(1)


def stats(z):
    return dict(
        min_mm=float(z.min() * 1000),
        max_mm=float(z.max() * 1000),
        deep=int((z < -0.005).sum()),
        high=int((z > 0.010).sum()),
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(clips):
    # Derivatives have already been computed independently for each clip.
    fixed = ["fps", "quaternion_order", "joint_names", "body_names"]
    for c in clips:
        for k in fixed:
            np.testing.assert_array_equal(c[k], clips[0][k])
    return {k: v if k in fixed else np.concatenate([c[k] for c in clips]) for k, v in clips[0].items()}


plan = Path(__file__).with_name("scenes.json")
items = []
train = []
for name, src, first in json.loads(plan.read_text()):
    info = json.loads((out / "refs" / f"{name}.json").read_text())
    assert info["source"] == src + ".bvh" and info["start"] == first
    with np.load(out / "refs" / f"{name}_ik.npz") as raw:
        q = raw["qpos"].copy()
        names = raw["joint_names"].tolist()
    assert set(names) == set(joints) and len(joints) == 29
    q[:, 3:7] = q[:, [4, 5, 6, 3]]
    q = conv.resample_motion(np.arange(len(q)) / 30, q, 50.0)
    q[:, :2] -= q[0, :2].copy()
    raw = conv.convert_motion(m, joints, bodies, q, names, 50.0)
    z = clearance(raw)
    # 26 ms Gaussian smoothing, followed by a 0..4 mm support envelope.
    dz = 0.002 - gaussian_filter1d(z, sigma=1.3, mode="nearest")
    q[:, 2] += np.clip(dz, -z, 0.004 - z)
    d = conv.convert_motion(m, joints, bodies, q, names, 50.0)
    new_z = clearance(d)
    assert d["joint_pos"].shape == (201, 29)
    for k, v in d.items():
        if np.asarray(v).dtype.kind == "f":
            assert np.isfinite(v).all(), (name, k)
    np.testing.assert_allclose(np.linalg.norm(d["body_quat_w"], axis=2), 1, atol=1e-5)
    np.testing.assert_allclose(d["joint_pos"], raw["joint_pos"], atol=1e-6)
    err = np.maximum(0, np.maximum(limits[:, 0] - d["joint_pos"], d["joint_pos"] - limits[:, 1])).max()
    path = out / "refs" / f"{name}.npz"
    np.savez_compressed(path, **d)
    yaw = np.unwrap(Rotation.from_quat(d["body_quat_w"][:, 0]).as_euler("ZYX")[:, 0])
    speed = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).sum() / 4
    info.update(
        split=name.split("_")[0],
        ref_sha256=digest(path),
        before=stats(z),
        after=stats(new_z),
        speed_m_s=float(speed),
        yaw_range_deg=float(np.ptp(yaw) * 180 / np.pi),
        peak_joint_speed=float(np.abs(d["joint_vel"]).max()),
        limit_error_rad=float(err),
        peak_abs_root_vz=float(np.abs(d["body_lin_vel_w"][:, 0, 2]).max()),
    )
    print(
        name,
        round(speed, 2),
        round(info["yaw_range_deg"]),
        round(info["peak_joint_speed"], 1),
        round(info["peak_abs_root_vz"], 2),
        info["before"],
        info["after"],
        flush=True,
    )
    assert new_z.min() > -1.0e-5 and new_z.max() < 0.00401 and err < 1.0e-4
    items.append(info)
    if info["split"] == "train":
        train.append(d)
bank = out / "train.npz"
np.savez_compressed(bank, **export(train))
manifest = dict(
    fps=50,
    frames=201,
    train_count=len(train),
    scenes=items,
    train_sha256=digest(bank),
    urdf_sha256=digest(asset),
    xml_sha256=digest(asset.with_suffix(".xml")),
    plan_sha256=digest(plan),
)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
