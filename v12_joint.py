"""Joint feasibility check. Freeze a nominal plan before disturbance tests."""

from pathlib import Path
import sys
import numpy as np
import torch
from evaluate import read, write, sha
from v10_plan import landing
from v11_entry import setup
from v12_plan import Planner, predict
from v12_dev import SEEDS, run_one

METRICS = ("peak50_cm", "peak_cm", "all_cm", "end_cm")


def choose_full(rows):
    assert rows[0]["path"] == [0, 0]
    base = rows[0]

    def key(row):
        ratios = [row[k] / max(base[k], 1e-6) for k in METRICS]
        return (-sum(n >= 5 for n in row["counts"]), max(1.0, max(ratios)), row["cost"])

    return min(range(len(rows)), key=lambda i: key(rows[i]))


class Joint(Planner):
    def lock(self, path):
        for k, i in zip(list(self.windows), path, strict=True):
            end, w, opts = self.windows[k]
            self.windows[k] = (end, w, (opts[i],))
        self.path = path

    def search(self, m, d, floor, feet, act, observe, advance, terminate):
        a, b = self.windows
        _, w1, arms1 = self.windows[a]
        end, w2, arms2 = self.windows[b]
        rows, failed, starts = [], [], []
        for i, p in enumerate(arms1):
            mid = {}
            left, _ = predict(
                self.actor, m, d, floor, feet, act, observe, advance, terminate, 0, a, b, w1, p, None, mid
            )
            starts.append(left)
            # The V11 anchor already passes crossing two. With non-overlapping
            # evaluation windows a later intervention cannot repair this prefix.
            if not left["complete"] or (i and left["consecutive"] < 5):
                continue
            obs = observe(b, mid["state"], mid["last"])
            raw = self.actor(torch.from_numpy(obs[None]))[0].numpy()
            for j, q in enumerate(arms2):
                tail = {}
                right, _ = predict(
                    self.actor,
                    m,
                    mid["state"],
                    floor,
                    feet,
                    raw,
                    observe,
                    advance,
                    terminate,
                    0,
                    b,
                    end,
                    w2,
                    q,
                    (w1, p),
                    tail,
                )
                if not right["complete"]:
                    failed.append(dict(path=[i, j], reason=right))
                    continue
                taps = [self.tap, mid["tap"], tail["tap"]]
                trace = [r for t in taps for r in t.rows]
                assert len(trace) == 10 * end
                f, v = np.asarray(trace).transpose(1, 0, 2)
                total = landing(f, v, [r for t in taps for r in t.touch], 1, 0)
                total.pop("arrivals")
                total.update(
                    path=[i, j],
                    counts=[left["consecutive"], right["consecutive"]],
                    end_cm=right["end_cm"],
                    cost=left["cost"] + right["cost"],
                    tail=right,
                )
                rows.append(total)
            print("prefix", i, p.name, "complete paths", len(rows), flush=True)
        index = choose_full(rows)
        self.tree = dict(starts=starts, paths=rows, failed=failed, selected=index)
        self.lock(rows[index]["path"])

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        if k == min(self.windows) and not hasattr(self, "path"):
            self.search(m, d, floor, feet, act, observe, advance, terminate)
        return super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)


def main(root, out, paired):
    assert (paired / "exit").read_text().strip() == "0"
    base = read(paired / "dev.json")
    assert [r["seed"] for r in base] == list(SEEDS)
    comp = setup(root, out, "joint")
    assert read(out / "input.json") == read(paired / "input.json")
    runs = []
    frozen = None
    for seed in SEEDS:
        planners = []

        def make(*args):
            p = Joint(*args)
            if frozen is not None:
                p.lock(frozen)
            planners.append(p)
            return p

        row = run_one(root, comp, seed, cls=make)
        ctrl = planners[0]
        if seed is None:
            tree = ctrl.tree
            best = tree["paths"][tree["selected"]]
            frozen = best["path"]
            for x, y in [(tree["paths"][0], base[0]["baseline"]), (best, row)]:
                assert x["counts"] == y["counts"][1:]
                assert x["end_cm"] == y["result"]["endpoint_cm"]
                assert abs(x["peak50_cm"] - y["result"]["max_slip_cm"]) < 1e-6
                assert all(x[k] == y["contacts"][k] for k in ("peak_cm", "all_cm", "self_samples"))
            write(out / "tree.json", tree)
        assert ctrl.path == frozen
        runs.append(row)
        write(out / "joint.json", dict(paired=sha(paired / "dev.json"), path=frozen, runs=runs))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
