"""CPU MuJoCo tests on the official G1, without residual action corrections."""

import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
import mujoco as mj
import torch
from scipy.spatial.transform import Rotation as R

LIMITS = dict(mean_cm=5.0, p95_cm=10.0, endpoint_cm=5.0, max_slip_cm=2.0)
INTERFACE = Path(__file__).with_name("interface.json")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, values):
    p.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def slippage(rows, side):
    speed = np.array(
        [row["foot_speed_m_s"][side] if row["foot_speed_m_s"][side] is not None else np.nan for row in rows]
    )
    valid = np.isfinite(speed)
    switches = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    paths = [
        float((speed[a : b - 1] + speed[a + 1 : b]).sum() * 0.01)
        for a, b in zip(switches[::2], switches[1::2])
        if b - a >= 5
    ]
    return dict(samples=int(valid.sum()), per_stance_m=paths, max_m=max(paths, default=None))


def contacts(m, d, floor, feet):
    others = set()
    forces = np.zeros(2)
    positions = np.zeros((2, 3))
    speeds = [None, None]
    for j, c in enumerate(d.contact):
        a, b = c.geom
        if floor not in (a, b):
            continue
        bid = m.geom_bodyid[b if a == floor else a]
        cf = np.zeros(6)
        mj.mj_contactForce(m, d, j, cf)
        f = abs(cf[0])
        if bid in feet:
            k = feet.index(bid)
            forces[k] += f
            positions[k] += f * c.pos
        elif f >= 20:
            others.add(m.body(bid).name)
    for k, bid in enumerate(feet):
        if forces[k] >= 20:
            # Evaluate rigid velocity at the pressure-weighted ground point.
            jac = np.empty((3, m.nv))
            mj.mj_jac(m, d, jac, None, positions[k] / forces[k], bid)
            speeds[k] = float(np.linalg.norm((jac @ d.qvel)[:2]))
    return forces.tolist(), speeds, sorted(others)


def simulate(actor, it, asset, ref_file, extended=True, seed=None, observer=None, substep_observer=None,
             planner=None):
    with np.load(ref_file, allow_pickle=False) as data:
        ref = {k: data[k] for k in data.files}
    bn = ref["body_names"].tolist()
    jn = ref["joint_names"].tolist()
    pel = bn.index("pelvis")
    assert ref["quaternion_order"].item() == "xyzw" and float(ref["fps"][0]) == 50
    rpos = ref["body_pos_w"][:, pel].astype(float)
    rquat = ref["body_quat_w"][:, pel].astype(float)
    N = len(rpos)
    assert N == 201

    nn = it["obs_joint_names"]
    an = it["act_joint_names"]
    tracked = it["track_names"]
    assert set(nn) == set(an) == set(jn) and len(nn) == len(an) == 29
    m = mj.MjModel.from_xml_path(str(asset))
    assert m.nq == 36 and m.nv == 35 and m.nu == 29
    aq = [m.joint(n).id for n in an]
    qids = m.jnt_qposadr[aq]
    vids = m.jnt_dofadr[aq]
    motors = [m.actuator(n).id for n in an]
    np.testing.assert_array_equal(m.actuator_trnid[motors, 0], aq)
    np.testing.assert_allclose(m.actuator_gear[motors, 0], 1)

    def params(k):
        return np.array([it["motors"][name][k] for name in an])

    kp, kd, max_tau = map(params, ("kp", "kd", "max_torque"))
    official = m.jnt_actfrcrange[aq, 1]
    tau_limit = np.minimum(official, max_tau)
    assert (tau_limit > 0).all()
    m.dof_armature[vids] = params("armature")
    mj.mj_setConst(m, mj.MjData(m))
    dec = round(it["dt"] / m.opt.timestep)
    assert dec == 10 and abs(dec * m.opt.timestep - 0.02) < 1e-8
    d = mj.MjData(m)
    floor = m.geom("floor").id
    feet = [m.body(k + "_ankle_roll_link").id for k in ("left", "right")]
    torso = m.body("torso_link").id
    acols = [jn.index(n) for n in an]
    ncols = [jn.index(n) for n in nn]
    obcols = [an.index(n) for n in nn]
    mids = [m.body(n).id for n in tracked]
    rids = [bn.index(n) for n in tracked]
    t = tracked.index("torso_link")
    all_bodies = [m.body(i).name for i in range(1, m.nbody)]
    cols = [bn.index(n) for n in all_bodies]

    def load_reference(k):
        d.qpos[:3] = rpos[k]
        d.qpos[3:7] = rquat[k, [3, 0, 1, 2]]
        d.qpos[qids] = ref["joint_pos"][k, acols]

    peak_fk = 0.0
    peak_rot = 0.0
    for k in range(N):
        load_reference(k)
        mj.mj_kinematics(m, d)
        peak_fk = max(peak_fk, float(np.linalg.norm(d.xpos[1:] - ref["body_pos_w"][k, cols], axis=1).max()))
        rel = R.from_quat(d.xquat[1:, [1, 2, 3, 0]]) * R.from_quat(ref["body_quat_w"][k, cols]).inv()
        peak_rot = max(peak_rot, float(rel.magnitude().max()))
    assert peak_fk < 0.001 and peak_rot < 0.002
    mj.mj_resetData(m, d)
    load_reference(0)
    d.qvel[:3] = ref["body_lin_vel_w"][0, pel]
    d.qvel[3:6] = R.from_quat(rquat[0]).inv().apply(ref["body_ang_vel_w"][0, pel])
    d.qvel[vids] = ref["joint_vel"][0, acols]
    mj.mj_forward(m, d)
    last = np.zeros(29, dtype=np.float32)
    refyaw = R.from_quat(rquat).as_euler("ZYX")[:, 0]

    jac_com = np.empty((3, m.nv))
    pelvis_id = m.body("pelvis").id

    def observe(k, d, last):
        mat = d.xmat[m.body("pelvis").id].reshape(3, 3)
        fields = [
            ref["joint_pos"][k, ncols],
            ref["joint_vel"][k, ncols],
            d.qvel[3:6],
            -mat[2, :],
            d.qpos[qids][obcols] - it["default_q"],
            d.qvel[vids][obcols] - it["default_dq"],
            last,
        ]
        if extended:
            yaw = np.arctan2(mat[1, 0], mat[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            dx, dy = rpos[k, :2] - d.qpos[:2]
            vx, vy = ref["body_lin_vel_w"][k, pel, :2]
            dyaw = refyaw[k] - yaw
            fields.append(
                np.clip(
                    [
                        (c * dx + s * dy) / 0.3,
                        (c * dy - s * dx) / 0.3,
                        np.sin(dyaw),
                        1 - np.cos(dyaw),
                        c * vx + s * vy,
                        c * vy - s * vx,
                    ],
                    -3,
                    3,
                )
            )
            if extended in ("preview", "v5"):
                mj.mj_jacBodyCom(m, d, jac_com, None, pelvis_id)
                dx, dy = ref["body_lin_vel_w"][k, pel, :2] - (jac_com @ d.qvel)[:2]
                future = [c * dx + s * dy, c * dy - s * dx]
                for horizon in (10, 20):
                    j = min(k + horizon, N - 1)
                    dx, dy = (rpos[j, :2] - rpos[k, :2]) / 0.4
                    delta = refyaw[j] - refyaw[k]
                    future.extend([c * dx + s * dy, c * dy - s * dx, np.sin(delta), 1 - np.cos(delta)])
                fields.append(np.clip(future, -3, 3))
                if extended == "v5":
                    from v5 import playback_preview

                    fields.append(playback_preview(ref["body_lin_vel_w"][:, pel, :2], k, yaw))
        return np.concatenate(fields).astype(np.float32)

    def advance(d, act, tap):
        target = it["action_offset"] + act * np.asarray(it["action_scale"])
        for sub in range(dec):
            tau = np.clip(kp * (target - d.qpos[qids]) - kd * d.qvel[vids], -tau_limit, tau_limit)
            d.ctrl[motors] = tau
            mj.mj_step(m, d)
            if tap is not None:
                tap(m, d, floor, feet)
        mj.mj_forward(m, d)

    def termination(d, k, other):
        why = []
        if abs(d.xpos[torso, 2] - ref["body_pos_w"][k, rids[t], 2]) > 0.25:
            why.append("anchor_pos")
        if abs(d.xmat[torso, 8] - R.from_quat(ref["body_quat_w"][k, rids[t]]).as_matrix()[2, 2]) > 0.8:
            why.append("anchor_ori")
        if other:
            why.append("nonfoot_floor_contact")
        return why

    rows = []
    reasons = []
    rng = np.random.default_rng(seed)
    pulse = {}
    if seed is not None:
        # Fixed small test disturbances shared by all policies; no new reference phases.
        d.qpos[qids] += rng.uniform(-0.025, 0.025, len(qids))
        d.qvel[:2] += rng.uniform(-0.06, 0.06, 2)
        phi = float(rng.uniform(-np.pi, np.pi))
        pulse[90] = 0.2 * np.array([np.cos(phi), np.sin(phi)])
        mj.mj_forward(m, d)
    with torch.inference_mode():
        for k in range(N):
            if k in pulse:
                d.qvel[:2] += pulse[k]
                mj.mj_forward(m, d)
            ob = observe(k, d, last)
            if seed is not None:
                ob[58:61] += rng.uniform(-0.1, 0.1, 3)
                ob[61:64] += rng.uniform(-0.02, 0.02, 3)
                ob[64:93] += rng.uniform(-0.005, 0.005, 29)
                ob[93:122] += rng.uniform(-0.25, 0.25, 29)
            act = actor(torch.from_numpy(ob[None]))[0].numpy().copy()
            if planner is not None:
                assert it["clip_actions"] is None
                act = planner(k, m, d, floor, feet, act, observe, advance, termination)
                assert act.shape == (29,) and act.dtype == np.float32
            assert np.isfinite(act).all()
            if it["clip_actions"] is not None:
                act = np.clip(act, -it["clip_actions"], it["clip_actions"])

            if not np.array_equal(ob[:58], np.r_[ref["joint_pos"][k, ncols], ref["joint_vel"][k, ncols]]):
                raise AssertionError("reference mismatch")

            last = act
            advance(d, act, substep_observer)
            # Position, orientation and foot contact data at the post-step instant.
            assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
            assert abs(d.time - (k + 1) * 0.02) < 1e-7 and not any(w.number for w in d.warning)
            p = min(k + 1, N - 1)
            actual = d.xpos[mids]
            expected = ref["body_pos_w"][p, rids].astype(float)
            root_error = float(np.linalg.norm(d.qpos[:2] - rpos[p, :2]))
            body_q = R.from_quat(d.xquat[torso, [1, 2, 3, 0]])
            ref_q = R.from_quat(ref["body_quat_w"][p, rids[t]])
            rel = body_q * ref_q.inv()
            yaw = rel.as_euler("ZYX")[0]
            anchor = actual[t].copy()
            anchor[2] = expected[t, 2]
            aligned = anchor + R.from_euler("z", yaw).apply(expected - expected[t])
            align_error = float(np.linalg.norm(actual - aligned, axis=1).mean())
            world_error = float(np.linalg.norm(actual - expected, axis=1).mean())
            angle = float(np.degrees(np.arccos(np.clip(d.xmat[torso, 8], -1, 1))))
            forces, speeds, other = contacts(m, d, floor, feet)
            if observer is not None:
                observer(m,d,floor,feet,forces,speeds)
            # IsaacLab termination is evaluated before the motion command is advanced.
            reasons.extend(termination(d, k, other))
            rows.append(
                dict(
                    t_s=float(d.time),
                    frame=k,
                    post_step_reference_frame=p,
                    root_xy_error_m=root_error,
                    aligned_link_mpjpe_m=align_error,
                    world_link_mpjpe_m=world_error,
                    pelvis_height_m=float(d.qpos[2]),
                    torso_tilt_deg=angle,
                    joint_mae_deg=float(np.degrees(np.abs(d.qpos[qids] - ref["joint_pos"][p, acols])).mean()),
                    foot_ground_normal_force_n=forces,
                    foot_speed_m_s=speeds,
                    other_floor_contacts=other,
                )
            )
            if reasons:
                break

    def series(key):
        return np.array([v[key] for v in rows])

    slips = [slippage(rows, j) for j in (0, 1)]
    valid_stances = [v["max_m"] for v in slips if v["max_m"] is not None]

    report = dict(
        steps=len(rows),
        success=len(rows) == N and not reasons,
        termination=reasons,
        seed=seed,
        fk_peak_m=peak_fk,
        mean_cm=100 * float(series("aligned_link_mpjpe_m").mean()),
        p95_cm=100 * float(np.percentile(series("aligned_link_mpjpe_m"), 95)),
        root_mean_cm=100 * float(series("root_xy_error_m").mean()),
        endpoint_cm=100 * root_error if len(rows) == N else None,
        max_slip_cm=100 * max(valid_stances) if len(valid_stances) == 2 else None,
    )
    report["pass"] = report["success"] and all(
        report[k] is not None and report[k] <= v for k, v in LIMITS.items()
    )
    return report


def evaluate(root, policy, split="dev", extended="preview", seed=None):
    assert split in ("train", "dev", "test", "holdout")
    it = read(INTERFACE)
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    original = root / "outputs/g1_walk_pilot/g1_walk_official_50hz.npz"
    data = root / "data/g1_multi_v2"
    plan = read(data / "manifest.json")
    assert sha(asset) == plan["xml_sha256"] and sha(original) == it["motion_sha256"]
    assert sha(Path(__file__).with_name("scenes.json")) == plan["plan_sha256"]
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    results = {"original": simulate(actor, it, asset, original, extended, seed)}
    for entry in plan["scenes"]:
        if entry["split"] != split:
            continue
        ref = data / "refs" / (entry["name"] + ".npz")
        assert sha(ref) == entry["ref_sha256"]
        results[entry["name"]] = simulate(actor, it, asset, ref, extended, seed)
    return dict(
        split=split,
        policy_sha256=sha(policy),
        manifest_sha256=sha(data / "manifest.json"),
        extended=extended,
        limits=LIMITS,
        results=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("policy", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--split", choices=["train", "dev", "test", "holdout"], default="dev")
    version = cli.add_mutually_exclusive_group()
    version.add_argument("--v1", action="store_true")
    version.add_argument("--v5", action="store_true")
    cli.add_argument("--seed", type=int)
    opt = cli.parse_args()
    result = evaluate(opt.root, opt.policy, opt.split, True if opt.v1 else ("v5" if opt.v5 else "preview"), opt.seed)
    write(opt.output, result)
    for name, row in result["results"].items():
        print(name, row["steps"], row["endpoint_cm"], row["pass"])
