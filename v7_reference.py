"""Immutable legacy replays, versioned seeded IK reconstruction and stance timing audit."""

import argparse
from pathlib import Path
import importlib.util
import numpy as np
import mujoco
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from evaluate import INTERFACE, read, sha, simulate, write
from quality import metrics
from audit_contact_substeps import Substeps


def build(root, dest):
    out = root / "data/g1_multi_v2"
    plan = read(out / "manifest.json")
    assert sha(out / "manifest.json") == read(INTERFACE.with_name("v4.json"))["original_manifest_sha256"]
    checks = {x["name"]: x for x in read(out / "quality.json")}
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

    rows = {}
    for entry in plan["scenes"]:
        if entry["split"] not in ("test", "dev"):
            continue
        name = entry["name"]
        old = out / "refs" / (name + ".npz")
        assert sha(old) == entry["ref_sha256"]
        meta = read(out / "refs" / (name + ".json"))
        for key in ("name", "sha256", "start", "end", "source", "ik_warmup_frames"):
            assert meta[key] == entry[key]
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

        target = dest / (name + ".npz")
        np.savez_compressed(target, **d)
        a, b = metrics(old), metrics(target)
        assert a == checks[name]["prior"] and b == checks[name]["seeded"]
        assert new_z.min() > -1e-4 and new_z.max() < 0.0041 and err < 1e-4
        with np.load(old) as legacy:
            yaw0 = Rotation.from_quat(legacy["body_quat_w"][:, 0]).as_euler("ZYX")[:, 0]
            yaw1 = Rotation.from_quat(d["body_quat_w"][:, 0]).as_euler("ZYX")[:, 0]
            angle = np.degrees(abs(np.angle(np.exp(1j * (yaw0 - yaw1)))))
            delta = float(np.max(abs(legacy["joint_pos"] - d["joint_pos"])))
        rows[name] = dict(
            source=entry["source"],
            start=entry["start"],
            end=entry["end"],
            source_sha=entry["sha256"],
            ik_sha=sha(out / "refs" / (name + "_ik.npz")),
            old_sha=sha(old),
            seeded_sha=sha(target),
            legacy=a,
            seeded=b,
            joint_max_delta=delta,
            yaw_delta_deg=np.percentile(angle, [0, 50, 100]).tolist(),
        )
        print(
            name, a["support_v50"], b["support_v50"], round(delta, 4), rows[name]["yaw_delta_deg"], flush=True
        )
    write(dest / "reference.json", rows)
    return rows


def worst(f, v, stride=10, offset=9):
    loaded = f[offset::stride] >= 20
    stances = []
    for foot in [0, 1]:
        for a, b in np.flatnonzero(np.diff(np.r_[False, loaded[:, foot], False])).reshape(-1, 2):
            start, end = int(offset + a * stride), int(offset + (b - 1) * stride)
            if end - start < 40:
                continue

            def dist(x):
                return float(0.1 * (x[1:] + x[:-1]).sum())

            speed = v[start : end + 1, foot]
            stances.append(
                dict(
                    cm=dist(speed[::stride]) * stride,
                    foot=foot,
                    ms=[2 * (start + 1), 2 * (end + 1)],
                    high_cm=dist(speed),
                    first40=dist(speed[:21]),
                    min_load=float(f[start : end + 1, foot].min()),
                )
            )
    return max(stances, key=lambda x: x["cm"])


def diagnose(root, prior, dest):
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    ref = root / "data/g1_multi_v2/refs"
    xml = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(xml) == read(ref.parent / "manifest.json")["xml_sha256"]
    rows = build(root, dest)
    it = read(INTERFACE)
    teacher = root / "outputs/g1_v6_contact/start_A_1550/policy.pt"
    assert sha(teacher) == read(INTERFACE.with_name("v6b.json"))["teacher_sha256"]
    parent = Path((teacher.parent / "run_path").read_text().strip())
    records = {}
    for tag, path, test, dev in [
        ("A1550", teacher, parent / "final/V6A_A_1550_test.json", teacher.parent / "results.json")
    ] + [
        (
            x + "1600",
            prior / x / "ppo/exported/policy.pt",
            prior / ("final/V6B_" + x + "_1600_test.json"),
            prior / x / "reviews/1600/results.json",
        )
        for x in "AB"
    ]:
        print(tag, flush=True)
        assert sha(path) == read(test)["policy_sha256"] == read(dev)["policy_sha256"]
        actor = torch.jit.load(str(path), map_location="cpu").eval()
        for name in sorted(rows, reverse=True):
            if tag != "A1550" and name not in ("test_00", "test_01", "dev_00", "dev_02"):
                continue
            key = tag + "_" + name
            sample = Substeps() if name.startswith("dev_") else None
            orig = simulate(actor, it, xml, ref / (name + ".npz"), "v5", substep_observer=sample)
            assert orig == read(dev if sample else test)["results"][name]
            seeded = simulate(actor, it, xml, dest / (name + ".npz"), "v5")
            records[key] = dict(legacy=orig, seeded=seeded, policy_sha=sha(path))
            print(key, orig["steps"], seeded["steps"], orig["max_slip_cm"], seeded["max_slip_cm"], flush=True)
            if sample:
                f, v = np.array(sample.rows).transpose(1, 0, 2)
                np.savez_compressed(dest / (key + ".npz"), force=f, speed=v)
                peak = worst(f, v)
                assert abs(peak["cm"] - orig["max_slip_cm"]) < 1e-6
                records[key].update(
                    peak=peak,
                    physical=worst(f, v, 1, 0),
                    phases=[worst(f, v, 10, i)["cm"] for i in range(10)],
                )
                print(peak, flush=True)
            write(dest / "replay.json", records)
    print("DONE", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("root", "prior", "dest"):
        cli.add_argument(k, type=Path)
    diagnose(**vars(cli.parse_args()))
