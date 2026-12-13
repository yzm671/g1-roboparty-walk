"""Reproduce the frozen paired reviews, record normal load and force-weighted slip.

Use one actor at a time. No training, randomization, rendering or automatic reset.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import mujoco as mj
from evaluate import INTERFACE, read, sha, simulate, write
from stance import StanceDistance, loaded_velocity

SCENES = ("dev_00", "dev_02", "holdout_02")
POLICIES = {
    "A": "bea02ac5df04c732ed402b4f4b98831030157a62f016a3fb727aab064959d5af",
    "B": "b26c0a0d8f57fcf33c42615c9201b4ea7f7ed366fd4f55d28d655139b1d02bd4",
}
SOURCE = "4bfda91525ca291620a036473bd901e820ab082e422d6e240832188706d990e5"
CENTERS = np.array([[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]])


class Tap:
    def __init__(self, actor):
        self.actor = actor
        self.inputs, self.actions = [], []

    def __call__(self, x):
        y = self.actor(x)
        self.inputs.append(x[0].numpy().copy())
        self.actions.append(y[0].numpy().copy())
        return y


class ContactTrace:
    def __init__(self, names):
        self.rows = []
        self.names = names

    def __call__(self, m, d, floor, feet, forces, speeds):
        if not self.rows:
            self.gids = []
            for bid in feet:
                ids = np.flatnonzero((m.geom_bodyid == bid) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
                assert len(ids) == 4
                order = np.linalg.norm(m.geom_pos[ids][None, :, :] - CENTERS[:, None, :], axis=2).argmin(1)
                ids = ids[order]
                np.testing.assert_allclose(m.geom_pos[ids], CENTERS, atol=1e-7)
                np.testing.assert_allclose(m.geom_size[ids, 0], 0.005, atol=1e-7)
                self.gids.append(ids)
            self.gids = np.array(self.gids)
            self.lookup = {int(gid): divmod(i, 4) for i, gid in enumerate(self.gids.ravel())}
            jids = [m.joint(n).id for n in self.names]
            self.q, self.v = m.jnt_qposadr[jids], m.jnt_dofadr[jids]
            self.a = [m.actuator(n).id for n in self.names]
        loads = np.zeros((2, 4))
        jac = np.empty((3, m.nv))
        force = np.empty(6)
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if floor in (a, b):
                gid = int(b if a == floor else a)
                if gid in self.lookup:
                    mj.mj_contactForce(m, d, j, force)
                    loads[self.lookup[gid]] += abs(force[0])
        np.testing.assert_allclose(loads.sum(1), forces, atol=1e-6)
        p = d.geom_xpos[self.gids].copy()
        p[..., 2] -= 0.005
        vel = np.empty((2, 4, 2))
        for i, bid in enumerate(feet):
            for k, x in enumerate(p[i]):
                mj.mj_jac(m, d, jac, None, x, bid)
                vel[i, k] = (jac @ d.qvel)[:2]
        pelvis = m.body("pelvis").id
        omega = d.xmat[pelvis].reshape(3, 3) @ d.qvel[3:6]
        mj.mj_jacBodyCom(m, d, jac, None, pelvis)
        comvel = jac @ d.qvel
        self.rows.append(
            dict(
                q=d.qpos[self.q].copy(),
                dq=d.qvel[self.v].copy(),
                tau=d.ctrl[self.a].copy(),
                root=np.r_[d.qpos[:3], d.qpos[[4, 5, 6, 3]], comvel, omega],
                root_link_velocity=d.qvel[:3].copy(),
                loads=loads,
                points=p,
                velocity=vel,
                speed=np.array([0 if value is None else value for value in speeds]),
                valid=np.array([value is not None for value in speeds]),
            )
        )

    def collect(self):
        r = {k: np.stack([x[k] for x in self.rows]) for k in self.rows[0]}
        f, v = loaded_velocity(torch.from_numpy(r["loads"]).float(), torch.from_numpy(r["velocity"]).float())
        r["proxy"] = v.numpy()
        r["force"] = r["loads"].sum(-1)
        assert np.array_equal((f >= 20).numpy(), r["valid"])
        history = StanceDistance(1, "cpu")
        ds = []
        for force, speed in zip(f, v, strict=True):
            ds.append(history.step(force[None], speed[None])[0].numpy().copy())
        r["ds"] = np.stack(ds)
        return r


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "run", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    root, run, out = a.root, a.run, a.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    assert read(run / "final_status") == read(run / "exit_code") == 0
    assert sha(run / "A/ppo/model_1550.pt") == SOURCE
    it = read(INTERFACE)
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    bank = root / "data/g1_multi_v2"
    manifest = read(bank / "manifest.json")
    assert (
        sha(asset) == manifest["xml_sha256"]
        and sha(Path(__file__).with_name("scenes.json")) == manifest["plan_sha256"]
    )
    rows = {}
    for arm, expected in POLICIES.items():
        policy = run / arm / "reviews/1550/policy.pt"
        assert sha(policy) == expected
        actor = torch.jit.load(str(policy), map_location="cpu").eval()
        for name in SCENES:
            key = arm + "_" + name
            source = (
                run / arm / "reviews/1550/results.json"
                if name.startswith("dev")
                else run / "final" / f"V6A_{arm}_1550_holdout.json"
            )
            archive = read(source)
            assert archive["policy_sha256"] == expected and archive["manifest_sha256"] == sha(
                bank / "manifest.json"
            )
            path = bank / "refs" / (name + ".npz")
            entry = next(r for r in manifest["scenes"] if r["name"] == name)
            assert sha(path) == entry["ref_sha256"]
            tap = Tap(actor)
            record = ContactTrace(it["act_joint_names"])
            result = simulate(tap, it, asset, path, extended="v5", observer=record)
            assert result == archive["results"][name] and result["success"] and result["steps"] == 201
            t = record.collect()
            t.update(actions=np.stack(tap.actions), obs=np.stack(tap.inputs))
            assert t["obs"].shape == (201, 171)
            np.savez_compressed(out / (key + ".npz"), **t)
            rows[key] = dict(
                result=result,
                ref_sha=sha(path),
                policy_sha=expected,
                matched=True,
                peak_n=float(t["force"].max()),
                loaded_count=int(t["valid"].sum()),
            )
            print(key, rows[key]["peak_n"], result["max_slip_cm"], flush=True)
    write(out / "verified.json", dict(rows=rows, mj=mj.__version__, model=sha(asset), source=SOURCE))
    print("All archived episodes reproduced", flush=True)


if __name__ == "__main__":
    main()
