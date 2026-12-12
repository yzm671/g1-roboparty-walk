import numpy as np
from scipy.spatial.transform import Rotation as R


def metrics(f):
    with np.load(f) as d:
        p = d["body_pos_w"]
        q = d["body_quat_w"]
        names = d["body_names"].tolist()
        ix = [names.index(s + "_ankle_roll_link") for s in ("left", "right")]
        # Four sole contact points per ankle on the official XML.
        pts = np.array(
            [[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]]
        )
        xyz = p[:, ix, None, :] + np.einsum(
            "tfij,kj->tfki", R.from_quat(q[:, ix].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3), pts
        )
        z = xyz[..., 2] - 0.005
        speed = np.linalg.norm(np.diff(xyz[..., :2], axis=0), axis=-1) * 50
        contact = np.maximum(z[:-1], z[1:]) < 0.008
        v = np.min(np.where(contact, speed, 100), axis=(1, 2))
        v = v[v < 100]
        if len(v) < 100:
            raise ValueError("Insufficient support samples")
        yaw = np.unwrap(R.from_quat(q[:, 0]).as_euler("ZYX")[:, 0])
        dirs = R.from_euler("z", -yaw[:-1, None]).apply(np.diff(p[:, 0], axis=0) * 50)
        return {
            "yaw_span": round(float(np.degrees(np.ptp(yaw))), 1),
            "peak_turn": round(float(np.percentile(abs(np.diff(yaw) * 50), 95)), 2),
            "v_fwd": round(float(dirs[:, 0].mean()), 2),
            "v_side": round(float(abs(dirs[:, 1]).mean()), 2),
            "support_v50": round(float(np.median(v)), 3),
            "support_v90": round(float(np.percentile(v, 90)), 3),
            "high_slip_frac": round(float(np.mean(v > 0.4)), 3),
            "min_height": round(float(p[:, 0, 2].min()), 3),
            "peak_joint_v": round(float(abs(d["joint_vel"]).max()), 2),
        }
