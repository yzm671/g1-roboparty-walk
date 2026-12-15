"""Plan the whole reference before applying the selected controller sequence.

Run the nominal simulator once to plan. Freeze the sequence across all perturbed
executions. No observed development score or perturbation enters the search.
"""

import sys
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
from evaluate import simulate, read, write, sha, contacts
from v8_audit import model
from v9_eval import Trace, describe, contact_stats
from v9_support import schedule
from v10_plan import LandingPlan, landing, OPTIONS, residual
from v10_eval import inputs

WIDTH = 6


def keep_prefix(rows, width=WIDTH):
    # Keep an untouched path as a feasible fallback, plus distinct crossover
    # and low-slip hypotheses. Do not discard all long-term options at entry.
    keep = [0]
    order = sorted(range(len(rows)), key=lambda j: (-rows[j]["successes"], rows[j]["merit"]))
    for j in order[: width // 2] + sorted(range(len(rows)), key=lambda j: rows[j]["merit"]):
        if j not in keep:
            keep.append(j)
        if len(keep) >= width:
            break
    return keep


def violations(x, base):
    bad = []
    for k in ("all_cm", "short_cm", "self_samples", "end_cm", "root_cm", "rms_cm"):
        if x[k] > base[k] + 1.0e-8:
            bad.append(k)
    for k in ("peak_cm", "peak50_cm", "entry_cm"):
        if (x[k] or 0) > max(2.0, base[k] or 0) + 1.0e-8:
            bad.append(k)
    if x["successes"] < base["successes"]:
        bad.append("crossings")
    return bad


def choose(rows):
    assert not any(rows[0]["path"])
    feasible = [i for i, r in enumerate(rows) if not violations(r, rows[0])]
    return min(feasible, key=lambda j: (-rows[j]["successes"], rows[j]["merit"])), feasible


def grade(rows, touches, errors, events, path):
    f, v = np.asarray(rows).transpose(1, 0, 2)
    # Include stances crossing the search boundaries and both feet's arrivals.
    c = landing(f, v, touches, 0, 0)
    c["entry_cm"] = max(c["entry_cm"], landing(f, v, touches, 1, 0)["entry_cm"])
    c.pop("arrivals")
    c["path"] = path
    c["consecutive"] = [e["consecutive"] for e in events]
    c["successes"] = sum(k >= 5 for k in c["consecutive"])
    c["rms_cm"] = float(np.mean([e["rms_cm"] for e in events]))
    c["end_cm"] = errors[-1]
    c["root_cm"] = float(np.mean(errors))
    c["merit"] = sum(e["cost"] for e in events) + c["self_samples"] / 20 + c["end_cm"] / 5
    return c


class Sequence(LandingPlan):
    def __init__(self, actor, it, data, events, tap, fixed):
        super().__init__(actor, it, data, events, 0, 201)
        self.tap = tap
        self.fixed = fixed
        self.path = fixed
        self.levels = []
        self.worst = 0.0
        self.checked = 0
        self.prefix_errors = []

    def search(self, m, d, floor, feet, act, observe, advance, terminate):
        self.sim = mj.MjData(m)
        begins = list(self.windows)
        beam = [
            dict(
                state=d,
                act=act,
                events=[],
                path=[],
                trace=self.tap.rows.copy(),
                touch=self.tap.touch.copy(),
                errors=self.prefix_errors.copy(),
                q=[],
            )
        ]
        for begin, stop in zip(begins, begins[1:] + [201]):
            task = self.windows[begin][0]
            branches = []
            grades = []
            failed = []
            for parent in beam:
                for i, option in enumerate(OPTIONS):
                    result, q = self.branch(
                        m,
                        parent["state"],
                        floor,
                        feet,
                        parent["act"],
                        observe,
                        advance,
                        terminate,
                        begin,
                        task,
                        stop,
                        option,
                    )
                    path = parent["path"] + [i]
                    if not result["complete"]:
                        failed.append(dict(path=path, reason=result))
                        continue
                    last, tap, err = self.segment
                    trace = parent["trace"] + tap.rows
                    touch = parent["touch"] + tap.touch
                    errors = parent["errors"] + err
                    assert len(trace) == 10 * stop and len(errors) == stop
                    events = parent["events"] + [result]
                    grade_row = grade(trace, touch, errors, events, path)
                    state = None
                    raw = None
                    if stop < 201:
                        state = mj.MjData(m)
                        mj.mj_copyData(state, m, self.sim)
                        ob = observe(stop, state, last)
                        raw = self.actor(torch.from_numpy(ob[None]))[0].numpy()
                    grades.append(grade_row)
                    branches.append(
                        dict(
                            path=path,
                            state=state,
                            act=raw,
                            events=events,
                            trace=trace,
                            touch=touch,
                            errors=errors,
                            q=parent["q"] + q,
                        )
                    )
            assert grades and not any(grades[0]["path"]), "native continuation terminated"
            if stop < 201:
                selected = keep_prefix(grades)
            else:
                best, feasible = choose(grades)
                selected = [best]
                self.feasible = feasible
                self.chosen = grades[best]
                self.path = branches[best]["path"]
                self.expected = {begins[0] + j + 1: state for j, state in enumerate(branches[best]["q"])}
            self.levels.append(dict(begin=begin, end=stop, branches=grades, failed=failed, selected=selected))
            beam = [branches[j] for j in selected]
            print("Planned", begin, stop, len(grades), "retained", [b["path"] for b in beam], flush=True)

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        if k in self.windows:
            if self.path is None:
                self.search(m, d, floor, feet, act, observe, advance, terminate)
            event, end = self.windows[k]
            self.active = (event, end, OPTIONS[self.path[list(self.windows).index(k)]])
        if self.active is None or k >= self.active[1]:
            self.changes.append(0.0)
            return act
        event, end, option = self.active
        extra = residual(option, m, d, feet, contacts(m, d, floor, feet)[0], self.it, self.ref, event, k)
        self.changes.append(float(np.linalg.norm(extra)))
        return act + extra.astype(np.float32)

    def observe(self, m, d, floor, feet, forces, speed):
        from v7_event import actual_spacing

        self.actual.append(actual_spacing(m, d, feet))
        t = len(self.actual)
        if self.active is None:
            self.prefix_errors.append(100 * float(np.linalg.norm(d.qpos[:2] - self.root[min(t, 200), :2])))
        if t in self.expected:
            self.checked += 1
            self.worst = max(self.worst, float(abs(self.expected.pop(t) - np.r_[d.qpos, d.qvel]).max()))
            assert self.worst < 1.0e-8


def execute(root, actor, it, data, tasks, fixed, seed, out, name):
    tap = Trace()
    ctrl = Sequence(actor, it, data, tasks, tap, fixed)
    res = simulate(
        actor,
        it,
        model(root),
        data_path(root, name),
        "v5",
        seed=seed,
        observer=ctrl.observe,
        substep_observer=tap,
        planner=ctrl,
    )
    events = [describe(e, ctrl, tap, 0, res["termination"]) for e in tasks]
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    metrics = contact_stats(f, v, tap.touch, 0)
    if fixed is None and tasks:
        assert not ctrl.expected and res["success"]
        assert all(ctrl.chosen[k] == metrics[k] for k in ("all_cm", "short_cm", "self_samples", "peak_cm"))
        assert abs(ctrl.chosen["peak50_cm"] - res["max_slip_cm"]) < 1.0e-6
        assert ctrl.chosen["consecutive"] == [r["consecutive"] for r in events]
        write(
            out / (name + "_tree.json"),
            dict(options=OPTIONS, levels=ctrl.levels, feasible=ctrl.feasible, chosen=ctrl.chosen),
        )
    return dict(
        result=res,
        contacts=metrics,
        events=events,
        path=ctrl.path or [],
        changes=int(np.count_nonzero(ctrl.changes)),
        state_checks=ctrl.checked,
        max_error=ctrl.worst,
    )


def data_path(root, name):
    if name == "original":
        return root / "outputs/g1_walk_pilot/g1_walk_official_50hz.npz"
    return root / "data/g1_multi_v2/refs" / (name + ".npz")


def run(root, out):
    actor, it = inputs(root, out, "sequence")
    manifest = read(root / "data/g1_multi_v2/manifest.json")
    refs = [(r["name"], r["ref_sha256"]) for r in manifest["scenes"] if r["split"] == "dev"]
    reports = {}
    for name, checksum in [("original", it["motion_sha256"]), *refs]:
        assert sha(data_path(root, name)) == checksum
        with np.load(data_path(root, name)) as f:
            data = dict(f)
        tasks = [e for e in schedule(data)[1] if e["behind"]]
        first = execute(root, actor, it, data, tasks, None, None, out, name)
        reports[name] = dict(nominal=first)
        print(name, "fixed policy", first["path"], first["contacts"], flush=True)
        write(out / "sequence.json", reports)
        for seed in range(43, 48) if tasks else [43]:
            r = execute(root, actor, it, data, tasks, first["path"], seed, out, name)
            reports[name][str(seed)] = r
            print(name, seed, r["result"]["steps"], r["contacts"]["peak_cm"], flush=True)
        write(out / "sequence.json", reports)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
