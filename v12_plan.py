"""Predict coupled transfer through the recovery, then replay without resetting."""

import sys
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch
import mujoco as mj
from evaluate import contacts, simulate, write
from v7_crossing import pack
from v7_event import actual_spacing
from v8_audit import bank_data, model
from v9_support import schedule
from v9_eval import Trace, describe
from v10_eval import inputs
from v11_transfer import schedule_entry
from v12_timing import Window, NATIVE, ARMS, PRIOR, ANKLE, choose, score


def predict(
    actor,
    m,
    d,
    floor,
    feet,
    act,
    observe,
    advance,
    terminate,
    first,
    begin,
    end,
    w,
    profile,
    previous,
    capture=None,
):
    sim = mj.MjData(m)
    mj.mj_copyData(sim, m, d)
    tap = Trace()
    xy, errors, states = [], [], []
    last = None
    for k in range(begin, end):
        if k == begin:
            raw = act
        else:
            obs = observe(k - first, sim, last)
            raw = actor(torch.from_numpy(obs[None]))[0].numpy()
        last = w.action(profile, m, sim, floor, feet, k, raw, previous)
        assert last.dtype == np.float32 and np.isfinite(last).all()
        advance(sim, last, tap)
        assert (
            np.isfinite(sim.qpos).all()
            and np.isfinite(sim.qvel).all()
            and not any(v.number for v in sim.warning)
        )
        fail = terminate(sim, k - first, contacts(m, sim, floor, feet)[2])
        if fail:
            return dict(profile=asdict(profile), complete=False, step=k + 1, reason=fail), []
        states.append(np.r_[sim.qpos, sim.qvel])
        xy.append(actual_spacing(m, sim, feet))
        errors.append(float(100 * np.linalg.norm(sim.qpos[:2] - w.root[min(200, k + 1), :2])))
    if capture is not None:
        capture.update(state=sim, last=last, tap=tap)
    return score(tap, begin, w, xy, errors, profile), states


class Planner:
    select = staticmethod(choose)

    def __init__(self, actor, it, data, tasks, first, parent=None, verify=True, static=False):
        self.actor, self.it, self.first, self.parent, self.verify = actor, it, first, parent, verify
        self.tap = Trace()
        self.ref = schedule(data)[0]
        self.actual = []
        self.plans = []
        self.expected = {}
        self.checked = 0
        self.maxerr = 0.0
        self.active = None
        self.previous = None
        if parent is None:
            (e,) = tasks
            self.windows = {e["begin"]: (200, Window(data, it, e), (NATIVE, *ARMS))}
        else:
            _, e, g = tasks
            pre = schedule_entry(data, tasks, 2)
            boundary = e["end"] + 5
            assert pre["begin"] == boundary and boundary < g["begin"]
            opts = (PRIOR, *ARMS)
            self.windows = {
                e["start"] - 20: (
                    boundary,
                    Window(data, it, e),
                    (ANKLE,) if static else (ANKLE, NATIVE, PRIOR, *(p for p in ARMS if p != ANKLE)),
                ),
                boundary: (
                    201,
                    Window(data, it, g, pre),
                    (PRIOR,) if static else (*opts, *(replace(p, transfer=True) for p in opts)),
                ),
            }

    def __call__(self, i, m, d, floor, feet, act, observe, advance, terminate):
        k = self.first + i
        if k in self.windows:
            end, w, profiles = self.windows[k]
            self.previous = self.active
            candidates = [
                predict(
                    self.actor,
                    m,
                    d,
                    floor,
                    feet,
                    act,
                    observe,
                    advance,
                    terminate,
                    self.first,
                    k,
                    end,
                    w,
                    p,
                    self.previous,
                )
                for p in profiles
            ]
            rows = [x[0] for x in candidates]
            index = self.select(rows)
            self.active = (w, profiles[index])
            self.plans.append(dict(begin=k, end=end, peak=w.e["k"], selected=index, rows=rows))
            if self.verify:
                self.expected.update({k + j + 1: x for j, x in enumerate(candidates[index][1])})
            best = rows[index]
            print(
                "preview",
                k,
                end,
                profiles[index].name,
                profiles[index].transfer,
                best.get("consecutive"),
                round(best.get("all_cm", 0), 2),
                flush=True,
            )
        if self.active is None:
            if self.parent is None:
                return act
            return self.parent(i, m, d, floor, feet, act, observe, advance, terminate)
        w, p = self.active
        return w.action(p, m, d, floor, feet, k, act, self.previous)

    def observe(self, m, d, floor, feet, forces, speed):
        self.actual.append(actual_spacing(m, d, feet))
        k = self.first + len(self.actual)
        if k in self.expected:
            self.maxerr = max(
                self.maxerr, float(np.max(np.abs(np.r_[d.qpos, d.qvel] - self.expected.pop(k))))
            )
            assert self.maxerr < 1e-8
            self.checked += 1


def train(root, assets, out):
    actor, it = inputs(root, out, "train")
    names, bank, _, table = bank_data(assets)
    rows = []

    class End(Exception):
        pass

    for i, a, b, k, _ in table:
        data = {
            key: (v[i * 201 : (i + 1) * 201] if v.ndim and len(v) == 65 * 201 else v)
            for key, v in bank.items()
        }
        e = next(t for t in schedule(data)[1] if t["k"] == k)
        if not e["behind"]:
            continue
        first = a - 20
        ctrl = Planner(actor, it, data, [e], first)

        def step(obs):
            if first + len(ctrl.actual) >= 200:
                raise End
            return actor(obs)

        try:
            result = simulate(
                step,
                it,
                model(root),
                pack(data, first),
                "v5",
                planner=ctrl,
                observer=ctrl.observe,
                substep_observer=ctrl.tap,
            )
            ended = result["termination"]
        except End:
            ended = []
        event = describe(e, ctrl, ctrl.tap, first, ended)
        if not ended:
            assert len(ctrl.plans) == 1 and not ctrl.expected and ctrl.checked == 200 - e["begin"]
            plan = ctrl.plans[0]
            assert plan["rows"][plan["selected"]]["consecutive"] == event["consecutive"]
        rows.append(
            dict(
                clip=names[i],
                first=first,
                plans=ctrl.plans,
                event=event,
                checked=ctrl.checked,
                max_error=ctrl.maxerr,
            )
        )
        write(out / "train.json", rows)
    assert len(rows) == 5


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))
