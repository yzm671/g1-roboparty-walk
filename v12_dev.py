"""Uninterrupted V11 vs V12 replays on the previously diagnosed development clip."""

from pathlib import Path
import sys
import numpy as np
from evaluate import sha, read, write, simulate
from v8_audit import model
from v9_eval import describe, contact_stats
from v10_sequence import data_path
from v11_entry import setup
from v11_transfer import Transfer
from v11_phase import SoleTrace, stats
from v12_plan import Planner
from v12_timing import transfer_stats

SEEDS = (None, 43, 44, 45, 46, 47)


def run_one(root, components, seed, static=False, cls=Planner):
    actor, it, data, tasks, seq, fixed = components
    assert fixed == [11, 4, 9]
    parent = Transfer(actor, it, data, tasks, fixed, dict(mode=6, axes="lateral", swing="base"))
    ctrl = cls(actor, it, data, tasks, 0, parent, seed is None, static)
    ctrl.tap = SoleTrace(1)
    res = simulate(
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
    events = [describe(e, ctrl, ctrl.tap, 0, res["termination"]) for e in tasks]
    f, v = np.asarray(ctrl.tap.rows).transpose(1, 0, 2)
    measured = contact_stats(f, v, ctrl.tap.touch, 0)
    counts = [x.get("consecutive", 0) for x in events]
    if res["success"]:
        assert res["steps"] == 201 and len(ctrl.plans) == 2
        if seed is None:
            assert not ctrl.expected and ctrl.checked == 201 - min(ctrl.windows)
        for j, plan in enumerate(ctrl.plans, 1):
            w = ctrl.windows[plan["begin"]][1]
            e = w.e
            actual = transfer_stats(ctrl.tap, 0, e)
            events[j]["transfer"] = actual
            bounds = [e["start"] - 20, e["begin"], w.peak, w.slow, e["stop"], e["k"] + 5]
            assert all(x < y for x, y in zip(bounds, bounds[1:]))
            events[j]["phases"] = stats(ctrl.tap, bounds, data)
            if seed is None:
                forecast = plan["rows"][plan["selected"]]
                assert actual == forecast["transfer"] and counts[j] == forecast["consecutive"]
                assert abs(forecast["rms_cm"] - events[j]["rms_cm"]) < 1e-9
    print("execution", seed, static, res["steps"], counts, res["max_slip_cm"], measured["all_cm"], flush=True)
    return dict(
        seed=seed,
        static=static,
        result=res,
        contacts=measured,
        events=events,
        counts=counts,
        plans=ctrl.plans,
        checked=ctrl.checked,
        max_error=ctrl.maxerr,
    )


def dev(root, out, train, prior):
    assert (train / "exit").read_text().strip() == "0" and (prior / "exit").read_text().strip() == "0"
    reports = read(train / "train.json")
    assert len(reports) == 5 and all(x["checked"] and x["max_error"] < 1e-8 for x in reports)
    components = setup(root, out, "timing")
    assert read(train / "source.json")["teacher"] == read(out / "source.json")["teacher"]
    old = read(prior / "forefoot.json")["rows"]
    write(out / "sources.json", dict(train=sha(train / "train.json"), v11=sha(prior / "forefoot.json")))
    rows = []
    for seed in SEEDS:
        baseline = run_one(root, components, seed, True)
        previous = next(r for r in old if r["seed"] == seed and r["config"]["gate"] == "open")
        for key in ("result", "contacts", "counts"):
            assert baseline[key] == previous[key], (seed, key, baseline[key], previous[key])
        assert baseline["events"][1]["phases"] == previous["phases"]
        planned = run_one(root, components, seed)
        assert baseline["counts"][0] == planned["counts"][0]
        rows.append(dict(seed=seed, baseline=baseline, planned=planned))
        write(out / "dev.json", rows)


if __name__ == "__main__":
    dev(*map(Path, sys.argv[1:]))
