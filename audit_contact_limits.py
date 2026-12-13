"""Fixed-state joint-limit sensitivity, using scratch MuJoCo models only."""

from pathlib import Path
import argparse
import hashlib
import json

import mujoco as mj
import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def loads(m, d, floor, feet):
    force = np.zeros(6)
    out = np.zeros(2)
    for j, c in enumerate(d.contact):
        a, b = c.geom
        if floor in (a, b):
            bid = int(m.geom_bodyid[b if a == floor else a])
            if bid in feet:
                mj.mj_contactForce(m, d, j, force)
                out[feet.index(bid)] += abs(force[0])
    return out


def reconstruct(m, names, states):
    d = mj.MjData(m)
    js = [m.joint(k).id for k in names]
    ids = m.jnt_qposadr[js]
    dofs = m.jnt_dofadr[js]
    motors = [m.actuator(k).id for k in names]
    floor = m.geom("floor").id
    feet = [m.body(k + "_ankle_roll_link").id for k in ("left", "right")]
    R = np.empty(9)
    trace = []
    for i, root in enumerate(states["root"]):
        mj.mj_resetData(m, d)
        d.qpos[:3] = root[:3]
        d.qpos[3:7] = root[[6, 3, 4, 5]]
        d.qpos[ids] = states["q"][i]
        mj.mju_quat2Mat(R, d.qpos[3:7])
        d.qvel[:3] = states["root_link_velocity"][i]
        d.qvel[3:6] = R.reshape(3, 3).T @ root[10:13]
        d.qvel[dofs] = states["dq"][i]
        d.ctrl[motors] = states["tau"][i]
        mj.mj_forward(m, d)
        trace.append(loads(m, d, floor, feet))
    return np.array(trace)


def summary(x, target, outside):
    err = abs(x - target)
    return dict(
        mean_N=float(err.mean()),
        max_N=float(err.max()),
        ankle_outside_mae_N=float(err[outside].mean()) if outside.any() else None,
        ankle_inside_mae_N=float(err[~outside].mean()),
        above20=int((err > 20).sum()),
        above100=int((err > 100).sum()),
        outside_above100=int(((err > 100) & outside).sum()),
        threshold_disagreements=int(((x >= 20) != (target >= 20)).sum()),
    )


def main():
    cli = argparse.ArgumentParser()
    for name in ("root", "mj_capture", "newton_capture", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--builder-defaults", action="store_true", help="Use a nominal conversion, not a runtime dump"
    )
    a = cli.parse_args()
    verified = read(a.mj_capture / "verified.json")
    cfg = None if a.builder_defaults else read(a.newton_capture / "constraint_settings.json")
    report = read(a.newton_capture / "report.json")
    assert report["passed"] and max(report["max_state_error"]) < 1e-4
    it = read(Path(__file__).with_name("interface.json"))
    names = it["act_joint_names"]
    asset = a.root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == verified["model"]
    m = mj.MjModel.from_xml_path(str(asset))
    ids = np.array([m.joint(n).id for n in names])
    m.dof_armature[m.jnt_dofadr[ids]] = [it["motors"][n]["armature"] for n in names]
    mj.mj_setConst(m, mj.MjData(m))
    low, high = m.jnt_range[ids].T
    joints = [s + "_ankle_" + r + "_joint" for s in ("left", "right") for r in ("pitch", "roll")]
    ankles = [names.index(n) for n in joints]
    before = m.jnt_solref.copy()
    after = before.copy()
    params = {}
    for n in joints:
        j = m.joint(n).id
        if a.builder_defaults:
            # Newton 1.6.1 ModelBuilder.JointDofConfig defaults and
            # update_jnt_solref_from_invweight0_kernel using the XML inertia.
            invw = m.dof_invweight0[m.jnt_dofadr[j]]
            scale = invw * (1.0 - m.jnt_solimp[j, 1])
            assert scale > 0
            ke, kd = 1e4 * scale, 1e1 * scale
            after[j] = (2.0 / kd, 0.5 * kd / np.sqrt(ke))
            params[n] = dict(mj=before[j].tolist(), estimated=after[j].tolist(), scale=float(scale))
            continue
        hits = [
            i
            for i, (label, name) in enumerate(zip(cfg["labels"], cfg["names"], strict=True))
            if label.endswith(n) or name.endswith(n)
        ]
        assert len(hits) == 1, (n, cfg["labels"])
        h = hits[0]
        np.testing.assert_allclose(cfg["jnt_range"][h], m.jnt_range[j], atol=1e-5, rtol=0)
        after[j] = cfg["jnt_solref"][h]
        params[n] = dict(
            mj=before[j].tolist(),
            newton=after[j].tolist(),
            mj_imp=m.jnt_solimp[j].tolist(),
            newton_imp=cfg["jnt_solimp"][h],
        )
    print("Ankle constraint parameters", params, flush=True)
    results = dict(
        physical_dt=float(m.opt.timestep),
        joint_settings=params,
        rows={},
        parameter_source="builder_defaults_xml_inertia" if a.builder_defaults else "runtime",
    )
    rows = []
    with np.load(a.newton_capture / "matched.npz", allow_pickle=False) as x:
        cases = x["keys"].tolist()
        target = x["force"].copy()
    assert set(cases) == set(verified["rows"])
    for index, key in enumerate(cases):
        with np.load(a.mj_capture / (key + ".npz"), allow_pickle=False) as z:
            states = {k: z[k] for k in ("root", "root_link_velocity", "q", "dq", "tau", "force")}
        orig = states["force"]
        q = states["q"]
        gap = np.minimum(q - low, high - q)[:, ankles].reshape(-1, 2, 2).min(2)
        outside = gap < 0
        ref = target[:, index]
        m.jnt_solref[:] = before
        control = reconstruct(m, names, states)
        m.jnt_solref[:] = after
        changed = reconstruct(m, names, states)
        data = dict(original=orig, baseline=control, ankle_only=changed, newton=ref, margin_rad=gap)
        assert all(np.isfinite(v).all() for v in data.values())
        rows.append(data)
        results["rows"][key] = dict(
            ankle_outside=int(outside.sum()),
            reset_error=summary(control, orig, outside),
            **{k: summary(data[k], ref, outside) for k in ("original", "baseline", "ankle_only")},
        )
        print(key, results["rows"][key], flush=True)
    table = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    outside = table["margin_rad"] < 0
    results["all"] = dict(
        ankle_outside=int(outside.sum()),
        reset_error=summary(table["baseline"], table["original"], outside),
        **{k: summary(table[k], table["newton"], outside) for k in ("original", "baseline", "ankle_only")},
    )
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(a.out / "limits.npz", keys=cases, **table)
    (a.out / "limits.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Fixed-state comparison complete", flush=True)


if __name__ == "__main__":
    main()
