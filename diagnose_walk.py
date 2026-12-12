"""Read-only analysis of frozen G1 checkpoints under the original CPU evaluation protocol."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from evaluate import INTERFACE, read, sha, simulate, write

ITERATIONS = (600, 700, 1300, 1600)


def reference(file):
    with np.load(file, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def yaw(q):
    return Rotation.from_quat(q).as_euler("ZYX", degrees=True)[..., 0]


class Record:
    def __init__(self, ref):
        self.ref = ref
        self.samples = []

    def __call__(self, m, d, floor, feet, forces, speeds):
        if not self.samples:
            self.torso = m.body("torso_link").id
            self.links = [m.body(i).name for i in range(1, m.nbody)]
            names = self.ref["joint_names"].tolist()
            self.jcols = [names.index(m.joint(i).name) for i in range(1, m.njnt)]
            self.jnames = [names[j] for j in self.jcols]
            self.body_ids = [self.ref["body_names"].tolist().index(n) for n in self.links]
        self.samples.append(
            dict(
                qpos=d.qpos.copy(),
                qvel=d.qvel.copy(),
                forces=forces,
                speeds=[-1.0 if v is None else v for v in speeds],
                feet=d.xpos[feet].copy(),
                torso=d.xpos[self.torso].copy(),
                tq=d.xquat[self.torso, [1, 2, 3, 0]].copy(),
                ctrl=d.ctrl.copy(),
                com=d.subtree_com[m.body("pelvis").id].copy(),
            )
        )

    def collect(self):
        ref = self.ref
        a = {key: np.asarray([s[key] for s in self.samples]) for key in self.samples[0]}
        n = len(self.samples)
        idx = np.minimum(np.arange(1, n + 1), 200)
        names = ref["body_names"].tolist()
        pel = names.index("pelvis")
        tor = names.index("torso_link")
        feet = [names.index(s + "_ankle_roll_link") for s in ("left", "right")]
        a["ref_xyz"] = ref["body_pos_w"][:, pel].astype(float)
        a["ref_feet"] = ref["body_pos_w"][:, feet].astype(float)
        a["ref_q"] = np.c_[
            a["ref_xyz"], ref["body_quat_w"][:, pel][:, [3, 0, 1, 2]], ref["joint_pos"][:, self.jcols]
        ]
        a["ref_torso"] = ref["body_pos_w"][:, tor].astype(float)
        a["ref_v"] = ref["body_lin_vel_w"][:, pel].astype(float)
        a["ref_yaw"] = yaw(ref["body_quat_w"][:, pel])
        a["yaw"] = yaw(a["qpos"][:, [4, 5, 6, 3]])
        a["heading_error"] = (a["yaw"] - a["ref_yaw"][idx] + 180) % 360 - 180
        a["err_xy"] = a["qpos"][:, :2] - a["ref_xyz"][idx, :2]
        a["xy_cm"] = np.linalg.norm(a["err_xy"], axis=1) * 100
        a["dz_cm"] = (a["torso"][:, 2] - a["ref_torso"][:n, 2]) * 100
        a["torso_rpy"] = Rotation.from_quat(a["tq"]).as_euler("ZYX", degrees=True)[:, ::-1]
        a["ref_torso_rpy"] = Rotation.from_quat(ref["body_quat_w"][:, tor]).as_euler("ZYX", degrees=True)[
            :, ::-1
        ]
        a["tilt"] = np.degrees(np.arccos(np.clip(Rotation.from_quat(a["tq"]).as_matrix()[:, 2, 2], -1, 1)))
        a["joint_delta"] = np.rad2deg(a["qpos"][:, 7:] - a["ref_q"][idx, 7:])
        a["jnames"] = np.asarray(self.jnames)
        a["foot_err"] = a["feet"] - a["ref_feet"][idx]
        a["idx"] = idx
        a["t_s"] = np.arange(1, n + 1) / 50
        return a


def first(condition):
    return int(np.argmax(condition) + 1) if condition.any() else None


def main():
    p = argparse.ArgumentParser()
    for arg in ("root", "original", "extension", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.root
    data = root / "data/g1_multi_v2"
    plan = read(data / "manifest.json")
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    it = read(INTERFACE)
    orig = root / "outputs/g1_walk_pilot/g1_walk_official_50hz.npz"
    assert sha(asset) == plan["xml_sha256"] and sha(orig) == it["motion_sha256"]
    assert sha(Path(__file__).with_name("scenes.json")) == plan["plan_sha256"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    refs = {"original": orig}
    for row in plan["scenes"]:
        if row["split"] in {"test", "holdout", "dev"}:
            file = data / "refs" / (row["name"] + ".npz")
            assert sha(file) == row["ref_sha256"]
            refs[row["name"]] = file
    assert len(refs) == 16
    distribution = [
        {
            k: e[k]
            for k in ("name", "split", "source", "start", "speed_m_s", "yaw_range_deg", "length_m", "xy_m")
        }
        for e in plan["scenes"]
    ]
    write(out / "motion_stats.json", distribution)
    records = {}
    for iteration in ITERATIONS:
        parent = args.original if iteration < 1100 else args.extension
        folder = parent / "formal/reviews" / str(iteration)
        policy = folder / "policy.pt"
        frozen = read(folder / "results.json")
        assert frozen["policy_sha256"] == sha(policy) and frozen["manifest_sha256"] == sha(
            data / "manifest.json"
        )
        actor = torch.jit.load(str(policy), map_location="cpu").eval()
        expected = dict(frozen["results"])
        if iteration in (600, 1300):
            for split in ("test", "holdout"):
                expected.update(read(parent / "final" / f"selected_{split}.json")["results"])
        records[iteration] = dict(sha256=sha(policy), results={})
        for scene, path in refs.items():
            record = Record(reference(path))
            result = simulate(actor, it, asset, path, extended="preview", seed=None, observer=record)
            if scene in expected:
                assert result == expected[scene], (iteration, scene, result, expected[scene])
            arr = record.collect()
            assert len(arr["t_s"]) == result["steps"]
            assert bool(np.any(abs(arr["dz_cm"]) > 25)) == ("anchor_pos" in result["termination"])
            if result["success"]:
                assert abs(result["endpoint_cm"] - arr["xy_cm"][-1]) < 1e-6
            np.savez_compressed(out / f"{scene}_{iteration}.npz", **arr)
            result.update(
                archive_match=True if scene in expected else None,
                first_xy_20=first(arr["xy_cm"] > 20),
                first_height_10=first(abs(arr["dz_cm"]) > 10),
                first_tilt_30=first(arr["tilt"] > 30),
                peak_tilt_deg=float(arr["tilt"].max()),
                peak_xy_cm=float(arr["xy_cm"].max()),
                end_dz_cm=float(arr["dz_cm"][-1]),
                peak_heading_deg=float(np.abs(arr["heading_error"]).max()),
                end_heading_deg=float(arr["heading_error"][-1]),
            )
            records[iteration]["results"][scene] = result
            print(iteration, scene, result["steps"], result["termination"], result["endpoint_cm"], flush=True)
        write(out / f"summary_{iteration}.json", records[iteration])
    write(
        out / "diagnostics.json",
        dict(manifest=sha(data / "manifest.json"), seed=None, hz=50, policies=records),
    )


if __name__ == "__main__":
    main()
