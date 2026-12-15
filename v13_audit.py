"""Replay V12 choices once, measure identical physical steps in two heading frames."""

from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from evaluate import read, write, sha, simulate
from v7_event import actual_spacing
from v8_audit import model
from v9_eval import contact_stats
from v10_sequence import data_path
from v11_entry import setup, heading
from v11_transfer import Transfer, schedule_entry
from v11_phase import SoleTrace
from v12_timing import Window, Profile, GUIDE, ANKLE, transfer_stats
from v12_alignment import alignment, support_by_interval
from dataclasses import replace

FIXED = (GUIDE, replace(ANKLE, transfer=True))


def rotate(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.moveaxis(np.asarray(xy), -1, 0)
    return np.stack((c * u + s * v, c * v - s * u), axis=-1)


def angle(x):
    return np.arctan2(np.sin(x), np.cos(x))


def event_metrics(e, xy, target, tap):
    result = alignment(xy, e)
    if result is None or len(xy) < e["end"]:
        return dict(complete=False, count=0)
    a, b = e["start"], e["end"]
    diff = xy[a - 1 : b] - target[a : b + 1]
    k = result["peak"]
    result.update(
        complete=True,
        count=max((j - i + 1 for i, j in result["intervals"]), default=0),
        rms_cm=float(100 * np.sqrt((diff**2).sum(1).mean())),
        depth_cm=float(-100 * xy[k - 1, 1]) if k else 0.0,
        at_target_cm=(100 * xy[e["k"] - 1]).tolist(),
        min_y_cm=float(100 * xy[a - 6 : min(200, b + 5), 1].min()),
        support=support_by_interval(tap.rows, result["intervals"]),
    )
    return result


class Replay:
    def __init__(self, components, profiles=FIXED):
        actor, it, data, self.tasks, _, fixed = components
        self.it, self.data, self.profiles = it, data, profiles
        self.parent = Transfer(actor, it, data, self.tasks, fixed, dict(mode=6, swing="base", axes="lateral"))
        _, e, g = self.tasks
        self.windows = [Window(data, it, e), Window(data, it, g, schedule_entry(data, self.tasks, 2))]
        self.tap = SoleTrace(1)
        names = data["body_names"].tolist()
        pelvis = names.index("pelvis")
        self.ref_yaw = R.from_quat(data["body_quat_w"][:, pelvis]).as_euler("ZYX")[:, 0]
        self.root = data["body_pos_w"][:, pelvis].astype(float)
        self.ref_feet = data["body_pos_w"][
            :, [names.index(side + "_ankle_roll_link") for side in ("left", "right")]
        ].astype(float)
        self.ref_diff = self.ref_feet[:, 0] - self.ref_feet[:, 1]
        self.target = rotate(self.ref_diff[:, :2], self.ref_yaw)
        np.testing.assert_allclose(self.target, self.parent.ref[:, :2], atol=1.0e-6)
        self.records = []

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        if k < self.tasks[1]["start"] - 20:
            return self.parent(k, m, d, floor, feet, act, observe, advance, terminate)
        if k < self.tasks[1]["end"] + 5:
            return self.windows[0].action(self.profiles[0], m, d, floor, feet, k, act)
        return self.windows[1].action(
            self.profiles[1], m, d, floor, feet, k, act, (self.windows[0], self.profiles[0])
        )

    def observe(self, m, d, floor, feet, forces, speed):
        k = min(200, len(self.records) + 1)
        xy = d.xpos[feet, :2].copy()
        vector = xy[0] - xy[1]
        yaw = heading(d)
        local = actual_spacing(m, d, feet)
        projected = rotate(vector, self.ref_yaw[k])
        np.testing.assert_allclose(rotate(vector, yaw), local, atol=1.0e-10)
        self.records.append(
            dict(
                k=k,
                local=local.tolist(),
                projected=projected.tolist(),
                target=self.target[k].tolist(),
                yaw_deg=float(np.rad2deg(angle(yaw - self.ref_yaw[k]))),
                feet=xy.tolist(),
                delta_cm=(100 * (d.qpos[:2] - self.root[k, :2])).tolist(),
                force=forces,
            )
        )

    def report(self, result):
        per = []
        for e in self.tasks:
            m = {
                name: event_metrics(e, np.array([r[name] for r in self.records]), self.target, self.tap)
                for name in ("local", "projected")
            }
            if m["local"]["complete"]:
                k = m["local"]["peak"]
                if k:
                    point = self.records[k - 1]
                    m["at_local_peak"] = dict(
                        k=k,
                        yaw_deg=point["yaw_deg"],
                        local_cm=100 * point["local"][1],
                        projected_cm=100 * point["projected"][1],
                    )
                m["transfer"] = transfer_stats(self.tap, 0, e)
            per.append(m)
        f, v = np.asarray(self.tap.rows).transpose(1, 0, 2)
        return dict(
            result=result,
            contacts=contact_stats(f, v, self.tap.touch, 0),
            events=per,
            yaw_rms_deg=float(np.sqrt(np.mean([r["yaw_deg"] ** 2 for r in self.records]))),
            local=[r["local"]["count"] for r in per],
            projected=[r["projected"]["count"] for r in per],
        )


def run(root, components, controller, seed=None):
    actor, it = components[:2]
    res = simulate(
        actor,
        it,
        model(root),
        data_path(root, "dev_00"),
        "v5",
        seed=seed,
        planner=controller,
        observer=controller.observe,
        substep_observer=controller.tap,
    )
    return controller.report(res)


def load(root, out, review, stage):
    assert (review / "exit").read_text().strip() == "0"
    components = setup(root, out, stage)
    assert read(out / "input.json") == read(review / "input.json")
    assert read(out / "source.json")["teacher"] == read(review / "source.json")["teacher"]
    return components, read(review / "review.json")["runs"]


def main(root, out, review):
    components, old = load(root, out, review, "v13-audit")
    rows = []
    for record in old:
        seed = record["seed"]
        item = dict(seed=seed)
        for tag in ("fixed", "adaptive"):
            prior = record[tag]
            profiles = [Profile(**p["rows"][p["selected"]]["profile"]) for p in prior["plans"]]
            if tag == "fixed":
                assert tuple(profiles) == FIXED
            ctrl = Replay(components, profiles)
            r = run(root, components, ctrl, seed)
            assert prior["result"] == r["result"] and prior["contacts"] == r["contacts"]
            assert prior["counts"] == r["local"]
            item[tag] = r
            if seed in (None, 47, 48):
                write(out / f"{tag}_{seed}.json", ctrl.records)
        print(seed, item["adaptive"]["local"], item["adaptive"]["projected"], flush=True)
        rows.append(item)
        write(out / "audit.json", dict(source=sha(review / "review.json"), rows=rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
