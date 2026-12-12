import hashlib, json, os
from pathlib import Path
import numpy as np, mujoco
from general_motion_retargeting import GeneralMotionRetargeting
from general_motion_retargeting.utils.lafan1 import load_bvh_file

out = Path(os.environ["MULTI_DATA"])
source = Path(os.environ["LAFAN_DIR"])
scenes = json.loads(Path(__file__).with_name("scenes.json").read_text())
assert len({s[0] for s in scenes}) == len(scenes)
for i, (name, src, first) in enumerate(scenes):
    assert first >= 60
    for _, other, start in scenes[:i]:
        assert src != other or abs(first - start) >= 181, "Overlapping windows, including warm-up"
    if name.startswith(("test_", "holdout_")):
        assert src.split("_")[-1] not in {s.split("_")[-1] for n, s, _ in scenes if n.startswith("train_")}
for name, src, first in scenes:
    p = source / (src + ".bvh")
    lines = p.read_text().splitlines()
    n = next(i for i, s in enumerate(lines) if s.startswith("Frames:"))
    assert abs(float(lines[n + 1].split(":")[1]) * 30 - 1) < 1.0e-4
    begin = first - 60
    window = lines[n + 2 + begin : n + 2 + first + 121]
    assert len(window) == 181
    short = out / "refs" / f"{name}.bvh"
    short.write_text("\n".join(lines[:n] + ["Frames: 181", lines[n + 1]] + window) + "\n")
    try:
        clip, height = load_bvh_file(str(short), format="lafan1")
    finally:
        short.unlink()
    ik = GeneralMotionRetargeting("bvh_lafan1", "unitree_g1", actual_human_height=height, verbose=False)
    ids = np.flatnonzero(ik.model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    assert len(ids) == 29 and np.array_equal(ik.model.jnt_qposadr[ids], np.arange(7, 36))
    # Match the first world pose before beginning IK, including its heading.
    ik.update_targets(clip[0])
    root_p, root_q = ik.scaled_human_data["Hips"]
    initial = ik.configuration.data.qpos.copy()
    initial[:3], initial[3:7] = root_p, root_q
    ik.configuration.update(initial)
    # BVH proxy only. A rotating foot and a planted toe can have different speeds.
    xy = np.array(
        [[f[b][0][:2] for b in ("LeftFoot", "RightFoot", "LeftToe", "RightToe")] for f in clip[60:]]
    )
    source_v = np.linalg.norm(np.diff(xy, axis=0), axis=-1).min(axis=1) * 30
    q = np.stack([ik.retarget(frame).copy() for frame in clip])[60:]
    assert q.shape == (121, 36) and np.isfinite(q).all()
    names = [ik.model.joint(int(i)).name for i in ids]
    np.savez_compressed(out / "refs" / f"{name}_ik.npz", qpos=q, joint_names=names)
    meta = dict(
        name=name,
        source=src + ".bvh",
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        start=first,
        end=first + 120,
        ik_warmup_frames=60,
        source_slowest_point_median_m_s=float(np.median(source_v)),
        xy_m=float(np.linalg.norm(q[-1, :2] - q[0, :2])),
        length_m=float(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).sum()),
    )
    (out / "refs" / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, meta["xy_m"], meta["length_m"], flush=True)
