"""Validate paired phase, balanced command and measured COM feedback under perturbations."""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from evaluate import read, write, sha, contacts
from v8_audit import model
from v9_support import clip_norm
from v11_transfer import support
from v13_audit import load
from v13_control import Controlled
from v13_command import correction, trial
from v13_retarget import Retarget


def com_path(m, q):
    d = mj.MjData(m)
    points = []
    for row in q:
        d.qpos[:] = row
        mj.mj_fwdPosition(m, d)
        points.append(d.subtree_com[1].copy())
    return np.array(points)


def demand(mass, target, current, desired_v, actual_v):
    t = float(np.sqrt(max(0.3, target[2]) / 9.81))
    acceleration = (target[:2] - current[:2]) / t**2 + 2 * (desired_v[:2] - actual_v[:2]) / t
    return clip_norm(mass * acceleration, 0.16 * 9.81 * mass)


class Track(Controlled):
    def __init__(self, *args, path):
        super().__init__(*args)
        self.com = path
        self.velocity = np.gradient(path, 0.02, axis=0)
        self.requests = []

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        raw = super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)
        mj.mj_subtreeVel(m, d)
        force = demand(
            m.body_mass.sum(), self.com[k], d.subtree_com[1], self.velocity[k], d.subtree_linvel[1]
        )
        loads = contacts(m, d, floor, feet)[0]
        correction = support(m, d, feet, self.it, loads, force)
        self.requests.append(float(np.linalg.norm(correction)))
        if not np.any(correction):
            return raw
        w = self.windows[0]
        cap = w.limits / w.scales
        return act + np.clip(raw - act + correction, -cap, cap).astype(np.float32)


def main(root, out, review, src, factor, audit):
    assert all((p / "exit").read_text().strip() == "0" for p in (src, factor, audit))
    components, old = load(root, out, review, "phase-check")
    reference = read(audit / "audit.json")
    assert reference["source"] == sha(review / "review.json")
    corr = correction(src, components[1])
    m = mj.MjModel.from_xml_path(str(model(root)))
    q = Retarget(m, components[2]).q
    path = com_path(m, q + corr[0])
    rows = []
    for before, r in zip(reference["rows"], old, strict=True):
        seed = before["seed"]
        assert seed == r["seed"]
        item = dict(seed=seed, previous=before["fixed"])
        for name in ("phase", "balanced", "feedback"):

            def make(*args):
                return Track(*args, path=path) if name == "feedback" else Controlled(*args)

            result, ctrl = trial(
                root, components, None if name == "phase" else corr, (True, True, True), seed, make
            )
            if seed is None and name != "feedback":
                prior = (
                    read(factor / "factor.json")[-1] if name == "phase" else read(src / "command.json")[-1]
                )
                assert all(result[key] == prior[key] for key in result)
            if name == "feedback":
                assert max(ctrl.requests) > 0
            item[name] = result
            if seed in (None, 48):
                write(out / f"{name}_{seed}.json", ctrl.records)
        rows.append(item)
        write(out / "check.json", rows)
    write(
        out / "sources.json",
        dict(
            correction=sha(src / "retarget.json"),
            audit=sha(audit / "audit.json"),
            factor=sha(factor / "factor.json"),
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
