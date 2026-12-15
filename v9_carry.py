"""Fixed-start event ablation to separate delayed effects from the last intervention.

The eight masks are diagnostic only. Never pick a checkpoint or a deployment
schedule on development scenes.
"""

from collections import Counter
from itertools import product
from pathlib import Path
import sys
import numpy as np
import torch

from contact_metrics import high_resolution
from evaluate import read, sha, write, INTERFACE, simulate
from v8_audit import model, PROFILE
from v9_eval import Trace, contact_stats, describe
from v9_support import schedule
from v9_predict import Predict


class BodyPairs(Trace):
    def __init__(self):
        super().__init__()
        self.pairs = Counter()
        self.penetrating = 0
        self.foot_load = 0
        self.q = []

    def __call__(self, m, d, floor, feet):
        super().__call__(m, d, floor, feet)
        self.q.append(d.qpos.copy())
        state = self.copy
        if not self.touch[-1]:
            return
        pairs = set()
        for c in state.contact:
            if floor in c.geom:
                continue
            a, b = sorted(m.body(m.geom_bodyid[g]).name for g in c.geom)
            pairs.add(a + " / " + b)
        self.pairs.update(pairs)
        self.penetrating += int(any(floor not in c.geom and c.dist < 0 for c in state.contact))
        self.foot_load += int(any(x >= 20 for x in self.rows[-1][0]))


def paired_ranges(rows):
    pairs = []
    for i in sorted(rows):
        if i[2] != "0":
            continue
        x, y = rows[i], rows[i[:2] + "1"]
        if not (x["result"]["success"] and y["result"]["success"]):
            continue

        def metrics(r):
            e = r["events"][2]
            return dict(
                last_window_cm=e["contact"]["all_cm"],
                last_window_peak=e["contact"]["peak_cm"],
                last_window_self=e["contact"]["self_samples"],
                endpoint_cm=r["result"]["endpoint_cm"],
                total_cm=r["contacts"]["all_cm"],
                peak_cm=r["contacts"]["peak_cm"],
            )

        pairs.append(dict(prefix=i[:2], off=metrics(x), on=metrics(y)))
    return pairs


def run(root, out, check):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available() and read(check / "exit") == 0
    it = read(INTERFACE)
    src = root / "outputs/g1_v6_contact/start_A_1550/policy.pt"
    assert sha(src) == PROFILE["teacher_sha256"] == read(check / "source.json")["teacher"]
    actor = torch.jit.load(str(src), map_location="cpu").eval()
    path = root / "data/g1_multi_v2/refs/dev_00.npz"
    manifest = read(root / "data/g1_multi_v2/manifest.json")
    assert sha(path) == next(
        r["ref_sha256"] for r in manifest["scenes"] if r["name"] == "dev_00" and r["split"] == "dev"
    )
    assert sha(model(root)) == manifest["xml_sha256"]
    with np.load(path) as f:
        data = dict(f)
    tasks = [x for x in schedule(data)[1] if x["behind"]]
    assert len(tasks) == 3 and all(e["swing"] == 1 for e in tasks)
    for seed, key in ((None, "dev"), (PROFILE["seed"], "perturbed")):
        known = read(check / (key + ".json"))["dev_00"]
        rows = {}
        before = None
        for mask in product("01", repeat=3):
            code = "".join(mask)
            active = [e for e, bit in zip(tasks, mask) if bit == "1"]
            ctrl = Predict(actor, data, 0, active, it)
            trace = BodyPairs()
            result = simulate(
                ctrl, it, model(root), path, "v5", seed=seed, observer=ctrl.observe, substep_observer=trace
            )
            ctrl.report(trace, 0)
            if code in ("000", "111"):
                assert result == known["base" if code == "000" else "predict"]["result"]
            prefix = np.asarray(trace.q[: 10 * tasks[2]["begin"]])
            if code.endswith("0"):
                before = prefix
            else:
                np.testing.assert_array_equal(prefix, before)
            events = [describe(e, ctrl, trace, 0, result["termination"]) for e in tasks]
            f, v = np.asarray(trace.rows).transpose(1, 0, 2)
            c = contact_stats(f, v, trace.touch, 0)
            peak = None
            if result["success"]:
                high = high_resolution(dict(force=f, speed=v))
                if high["rows"]:
                    peak = high["rows"][0]
                    assert peak["cm"] == c["peak_cm"]
            rows[code] = dict(
                result=result,
                contacts=c,
                peak=peak,
                events=events,
                pairs=trace.pairs,
                penetrating=trace.penetrating,
                loaded_self=trace.foot_load,
                change_count=int(np.count_nonzero(ctrl.changes)),
            )
            print(key, code, result["steps"], c["peak_cm"], c["all_cm"], trace.pairs, flush=True)
            write(out / (key + "_masks.json"), rows)
        write(out / (key + "_pairs.json"), paired_ranges(rows))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
