"""World-space replay and contact localization for the matched phase tests."""

from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from evaluate import read, write, sha
from v8_audit import bank_data, model
from v9_support import schedule
from v12_review import Recorder
from v13_audit import load
from v13_retarget import Retarget
from v13_control import Controlled
from v13_command import trial, correction


class Capture(Controlled):
    def __init__(self, *args):
        super().__init__(*args)
        self.frames = []

    def observe(self, m, d, floor, feet, forces, speed):
        super().observe(m, d, floor, feet, forces, speed)
        if not self.frames:
            self.names = [m.body(i).name for i in range(1, m.nbody)]
            self.ids = np.array(
                [
                    np.flatnonzero((m.geom_bodyid == j) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
                    for j in feet
                ]
            )
            self.offsets = m.geom_pos[self.ids]
        self.frames.append(
            dict(
                p=d.xpos[1:].round(5).tolist(),
                feet=d.geom_xpos[self.ids].round(5).tolist(),
                load=np.round(forces, 2).tolist(),
                tilt=round(
                    float(np.rad2deg(np.arccos(np.clip(d.xmat[m.body("torso_link").id, 8], -1, 1)))), 2
                ),
                yaw=round(self.records[-1]["yaw_deg"], 2),
                local=round(100 * self.records[-1]["local"][1], 2),
                projected=round(100 * self.records[-1]["projected"][1], 2),
                target=round(100 * self.records[-1]["target"][1], 2),
            )
        )


def contact_pairs(m, q):
    d = mj.MjData(m)
    floor = m.geom("floor").id
    samples = {}
    for k, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            if floor in c.geom:
                continue
            pair = " / ".join(sorted(m.body(m.geom_bodyid[g]).name for g in c.geom))
            v = samples.setdefault(pair, {})
            v[k] = max(v.get(k, 0.0), -1000 * float(c.dist))
    return {
        pair: dict(
            frames=len(v),
            first=min(v),
            last=max(v),
            over_1mm=sum(x > 1 for x in v.values()),
            max_mm=max(v.values()),
            median_mm=float(np.median(list(v.values()))),
        )
        for pair, v in samples.items()
    }


def diagnose(root, assets, src):
    m = mj.MjModel.from_xml_path(str(model(root)))
    names, data, _, table = bank_data(assets)
    reports = {}
    for i, _, _, k, _ in table:
        scene = {
            key: (v[i * 201 : (i + 1) * 201] if v.ndim and len(v) == 65 * 201 else v)
            for key, v in data.items()
        }
        e = next(t for t in schedule(scene)[1] if t["k"] == k)
        if not e["behind"]:
            continue
        rt = Retarget(m, scene)
        path = src / (names[i] + ".npz")
        assert sha(path) == read(src / "retarget.json")[names[i]]["sha256"]
        with np.load(path) as f:
            new = rt.q + f["delta"]
        reports[names[i]] = dict(
            swing=e["swing"], original=contact_pairs(m, rt.q), corrected=contact_pairs(m, new)
        )
    return reports


def main(root, out, review, src, checks, assets):
    assert all((p / "exit").read_text().strip() == "0" for p in (src, checks))
    components, _ = load(root, out, review, "export")
    corr = correction(src, components[1])
    write(out / "pairs.json", diagnose(root, assets, src))
    old = read(checks / "check.json")
    for seed in (None, 43, 48):
        control = next(x for x in old if x["seed"] == seed)
        record = {}
        for tag in ("previous", "phase", "balanced"):
            mask = (tag != "previous",) * 3
            row, ctrl = trial(root, components, corr if tag == "balanced" else None, mask, seed, Capture)
            assert row == control[tag]
            record[tag] = ctrl.frames
        ref = Recorder.reference(ctrl, ctrl.data)
        for frame, data in zip(ref, ctrl.frames):
            frame["target"] = data["target"]
        record["reference"] = ref
        record["names"] = ctrl.names
        write(out / f"replay_{seed}.json", record)
    write(out / "sources.json", dict(review=sha(review / "review.json"), check=sha(checks / "check.json")))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
