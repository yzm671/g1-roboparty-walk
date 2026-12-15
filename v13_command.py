"""Use adjusted reference features, never change the initial or scoring states."""

from pathlib import Path
import sys
import torch
import numpy as np
from evaluate import simulate, read, write, sha
from v8_audit import model
from v10_sequence import data_path
from v13_control import Controlled
from v13_audit import load, rotate


def features(delta, velocity, columns, k, yaw):
    # Match the V5 reference fields in evaluate.observe. Heading and actual
    # sensor fields (including injected perturbations) remain untouched.
    obs = np.zeros(171, dtype=np.float32)
    obs[:29] = delta[k, columns]
    obs[29:58] = velocity[k, columns]
    obs[151:153] = rotate(delta[k, :2], yaw) / 0.3
    obs[155:157] = obs[157:159] = rotate(velocity[k, :2], yaw)
    for j, h in enumerate((10, 20)):
        obs[159 + j * 4 : 161 + j * 4] = rotate(delta[min(k + h, 200), :2] - delta[k, :2], yaw) / 0.4
    for j, h in enumerate((10, 30)):
        obs[167 + j * 2 : 169 + j * 2] = rotate(velocity[min(k + h, 200), :2] - velocity[k, :2], yaw)
    return obs


class Command:
    def __init__(self, actor, ctrl, correction):
        self.actor = actor
        self.ctrl = ctrl
        self.delta, self.cols = correction
        self.v = np.gradient(self.delta, 0.02, axis=0)
        self.stats = []

    def __call__(self, x):
        k = len(self.ctrl.records)
        assert k == len(self.stats) and tuple(x.shape) == (1, 171)
        y = (
            self.ctrl.ref_yaw[0]
            if k == 0
            else self.ctrl.ref_yaw[k] + np.deg2rad(self.ctrl.records[-1]["yaw_deg"])
        )
        addition = features(self.delta, self.v, self.cols, k, y)
        new = x + torch.from_numpy(addition[None])
        new[:, 151:] = new[:, 151:].clamp(-3, 3)
        assert torch.equal(new[:, 58:151], x[:, 58:151])
        u = self.actor(new)
        self.stats.append(float(torch.linalg.vector_norm(u - self.actor(x))))
        return u


def correction(src, it):
    report = read(src / "retarget.json")["dev_00"]
    path = src / "dev_00.npz"
    assert sha(path) == report["sha256"]
    assert not report["collisions"] and report["min_clearance_mm"] >= -0.001 and report["fk_mm"] < 1
    with np.load(path) as f:
        cols = [7 + f["names"].tolist().index(n) for n in it["obs_joint_names"]]
        return f["delta"], cols


def trial(root, components, correction_data, mask, seed=None, cls=Controlled):
    actor, it = components[:2]
    ctrl = cls(components, *mask)
    if correction_data is not None:
        actor = Command(actor, ctrl, correction_data)
    result = simulate(
        actor,
        it,
        model(root),
        data_path(root, "dev_00"),
        "v5",
        seed=seed,
        planner=ctrl,
        observer=ctrl.observe,
        substep_observer=ctrl.tap,
    )
    row = ctrl.report(result)
    if correction_data is not None:
        assert max(actor.stats) > 0 and len(actor.stats) == result["steps"]
        row["action_change"] = float(np.mean(actor.stats))
    print(
        seed,
        mask,
        result["steps"],
        row["local"],
        row["projected"],
        result["max_slip_cm"],
        result["endpoint_cm"],
        flush=True,
    )
    return row, ctrl


def main(root, out, review, src, factor):
    assert (factor / "exit").read_text().strip() == "0"
    if src != out:
        assert (src / "exit").read_text().strip() == "0"
    components, old = load(root, out, review, "retarget-replay")
    corr = correction(src, components[1])
    rows = []
    for control in read(factor / "factor.json"):
        row, ctrl = trial(root, components, corr, control["mask"])
        rows.append(dict(mask=control["mask"], **row))
        write(out / "command.json", rows)
    write(out / "sources.json", dict(factor=sha(factor / "factor.json"), fit=sha(src / "retarget.json")))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
