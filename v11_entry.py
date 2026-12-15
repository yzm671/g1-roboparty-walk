"""Identify which entry errors prevent a second crossing in a continuous run.

Only the counterfactual branches splice states. The live V10 replay remains
untouched. Compare all 64 subsets for two fixed actions, retaining interactions.
"""

from pathlib import Path
import sys
import itertools
import numpy as np
import torch
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from evaluate import read, write, sha, contacts, simulate
from v7_event import actual_spacing
from v8_audit import model
from v9_eval import Trace
from v9_support import schedule, basis
from v10_eval import inputs
from v10_plan import OPTIONS
from v10_sequence import Sequence, data_path

FACTORS = ("xy", "heading", "shape", "velocity", "rates", "history")


def design():
    return [s for n in range(7) for s in itertools.combinations(FACTORS, n)]


def reference(m, data, k):
    d = mj.MjData(m)
    i = data["body_names"].tolist().index("pelvis")
    q = data["body_quat_w"][k, i].astype(float)
    d.qpos[:3] = data["body_pos_w"][k, i]
    d.qpos[3:7] = q[[3, 0, 1, 2]]
    d.qvel[:3] = data["body_lin_vel_w"][k, i]
    d.qvel[3:6] = R.from_quat(q).inv().apply(data["body_ang_vel_w"][k, i])
    ids = [m.joint(n).id for n in data["joint_names"].tolist()]
    d.qpos[m.jnt_qposadr[ids]] = data["joint_pos"][k]
    d.qvel[m.jnt_dofadr[ids]] = data["joint_vel"][k]
    mj.mj_forward(m, d)
    return d


def heading(d):
    return R.from_quat(d.qpos[[4, 5, 6, 3]]).as_euler("ZYX")[0]


def mix(live, clean, change):
    # Joint pose, height and inclination form one contact-consistent block.
    # Transport horizontal linear velocity in the body heading frame.
    posture = clean if "shape" in change else live
    orient = clean if "heading" in change else live
    motion = clean if "velocity" in change else live
    q = posture.qpos.copy()
    if "xy" in change:
        q[:2] = clean.qpos[:2]
    else:
        q[:2] = live.qpos[:2]
    if orient is not posture:
        rot = R.from_euler("z", heading(orient) - heading(posture))
        q[3:7] = (rot * R.from_quat(q[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
    v = (clean if "rates" in change else live).qvel.copy()
    v[:2] = (basis(heading(orient) - heading(motion)) @ motion.qvel[:3])[:2]
    return q, v


def snapshot(m, d, feet, floor):
    rot = basis(heading(d))
    mj.mj_subtreeVel(m, d)
    pel = m.body("pelvis").id
    return dict(
        xy_cm=(100 * d.qpos[:2]).tolist(),
        heading_deg=float(np.rad2deg(heading(d))),
        loads_N=list(map(float, contacts(m, d, floor, feet)[0])),
        spacing_cm=(100 * np.asarray(actual_spacing(m, d, feet))).tolist(),
        com_left_cm=(100 * (d.subtree_com[pel] - d.xpos[feet[0]]) @ rot).tolist(),
        com_m_s=(d.subtree_linvel[pel] @ rot).tolist(),
        root_m_s=(d.qvel[:3] @ rot).tolist(),
        joints=d.qpos[7:].tolist(),
        rates=d.qvel[6:].tolist(),
        min_dist_mm=min((float(c.dist * 1000) for c in d.contact), default=None),
    )


class Probe(Sequence):
    def inspect(self, k, m, d, floor, feet, act, observe, advance, terminate):
        e, end = list(self.windows.values())[1]
        target = reference(m, self.data, k)
        self.sim = mj.MjData(m)
        cases = []
        expected = np.r_[d.qpos, d.qvel]
        for factors in design():
            alt = mj.MjData(m)
            if not factors or factors == ("history",):
                mj.mj_copyData(alt, m, d)
            else:
                alt.qpos[:], alt.qvel[:] = mix(d, target, factors)
                mj.mj_forward(m, alt)
            history = np.zeros_like(self.last) if "history" in factors else self.last
            raw = self.actor(torch.from_numpy(observe(k, alt, history)[None]))[0].numpy()
            if not factors:
                np.testing.assert_array_equal(raw, act)
            row = dict(change=factors, state=snapshot(m, alt, feet, floor), modes={})
            # Include a cold solver-only control to separate contact warm-start.
            for i in [self.path[1], 6]:
                result, states = self.branch(
                    m, alt, floor, feet, raw, observe, advance, terminate, k, e, end, OPTIONS[i]
                )
                if result["complete"]:
                    result.pop("arrivals")
                if not factors and i == self.path[1]:
                    self.intact = states
                row["modes"][str(i)] = result
            cases.append(row)
            if len(cases) % 8 == 0 or len(cases) <= 7:
                print(len(cases), factors, [r.get("consecutive") for r in row["modes"].values()], flush=True)
        np.testing.assert_array_equal(expected, np.r_[d.qpos, d.qvel])
        cold = mj.MjData(m)
        cold.qpos[:], cold.qvel[:] = mix(d, target, ())
        mj.mj_forward(m, cold)
        raw = self.actor(torch.from_numpy(observe(k, cold, self.last)[None]))[0].numpy()
        self.cold = self.branch(
            m, cold, floor, feet, raw, observe, advance, terminate, k, e, end, OPTIONS[6]
        )[0]
        self.cases = cases

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        if 30 <= k <= 116:
            self.timeline[k] = dict(
                live=snapshot(m, d, feet, floor), clean=snapshot(m, reference(m, self.data, k), feet, floor)
            )
        if k == self.start:
            self.inspect(k, m, d, floor, feet, act, observe, advance, terminate)
        elif self.start < k <= self.start + len(self.intact):
            np.testing.assert_allclose(
                np.r_[d.qpos, d.qvel], self.intact[k - self.start - 1], atol=1e-9, rtol=0
            )
        self.last = super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)
        return self.last


def setup(root, out, stage):
    actor, it = inputs(root, out, stage)
    path = data_path(root, "dev_00")
    assert sha(path) == next(
        r["ref_sha256"]
        for r in read(root / "data/g1_multi_v2/manifest.json")["scenes"]
        if r["name"] == "dev_00"
    )
    with np.load(path) as f:
        data = dict(f)
    tasks = [e for e in schedule(data)[1] if e["behind"]]
    seq = Path((root / "outputs/g1_v10/latest_sequence").read_text().strip())
    assert (seq / "exit").read_text().strip() == "0"
    fixed = read(seq / "sequence.json")["dev_00"]["nominal"]["path"]
    assert len(tasks) == len(fixed) == 3 and fixed[1] != 6
    write(
        out / "input.json", dict(ref=sha(path), baseline=sha(seq / "sequence.json"), events=tasks, path=fixed)
    )
    return actor, it, data, tasks, seq, fixed


def main(root, out):
    actor, it, data, tasks, seq, fixed = setup(root, out, "entry")
    p = Probe(actor, it, data, tasks, Trace(), fixed)
    p.data, p.start, p.timeline, p.intact = data, tasks[1]["start"] - 20, {}, []
    assert p.start >= list(p.windows.values())[0][1]
    r = simulate(
        actor,
        it,
        model(root),
        data_path(root, "dev_00"),
        "v5",
        planner=p,
        observer=p.observe,
        substep_observer=p.tap,
    )
    assert r["success"] and len(p.intact) == list(p.windows.values())[1][1] - p.start
    write(out / "entry.json", dict(frame=p.start, cases=p.cases, cold=p.cold, verified_steps=len(p.intact)))
    write(out / "timeline.json", p.timeline)
    clean = next(x for x in read(seq / "restart.json") if x["peak"] == tasks[1]["k"] and x["lead"] == 20)
    for i, x in p.cases[-1]["modes"].items():
        control = clean["alternatives"][int(i)]
        assert x["consecutive"] == control["consecutive"]
        np.testing.assert_allclose(x["rms_cm"], control["rms_cm"], atol=1e-5, rtol=0)
    assert (
        p.cases[0]["modes"][str(fixed[1])]["consecutive"]
        == read(seq / "sequence.json")["dev_00"]["nominal"]["events"][1]["consecutive"]
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
