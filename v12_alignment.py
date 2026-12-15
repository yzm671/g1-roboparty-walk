"""Exact reproduction of saved controller choices; quantify phase error separately."""

from pathlib import Path
import sys
import numpy as np
from contact_metrics import segments
from evaluate import write, read, sha
from v11_entry import setup
from v12_timing import Profile
from v12_review import Recorder
from v12_dev import run_one


def alignment(xy, e):
    # xy[0] is the first post-step sample.
    first = max(1, e["start"] - 5)
    end = min(200, e["end"] + 5, len(xy))
    if first > end:
        return None
    x = np.asarray(xy[first - 1 : end])
    valid = (x[:, 1] < 0) & (x[:, 0] * e["x"] > 0)
    intervals = [[int(a + first), int(b + first - 1)] for a, b in segments(valid)]
    peak = first + int(np.argmin(np.where(valid, x[:, 1], np.inf))) if intervals else None
    return dict(
        target=e["k"], intervals=intervals, peak=peak, offset_ms=(peak - e["k"]) * 20 if peak else None
    )


def support_by_interval(rows, intervals):
    force = np.array([v[0] for v in rows])
    result = []
    # Integrate between first and last valid 50 Hz sample, excluding entry motion.
    for a, b in intervals:
        f = force[10 * a : 10 * b]
        assert len(f) == (b - a) * 10
        left, right = (f >= 20).T
        result.append(
            dict(
                start=a,
                end=b,
                left_ms=int(2 * (left & ~right).sum()),
                right_ms=int(2 * (right & ~left).sum()),
                double_ms=int(2 * (left & right).sum()),
                neither_ms=int(2 * (~left & ~right).sum()),
                zero_force_ms=int(2 * (f.sum(1) == 0).sum()),
            )
        )
    return result


def main(root, out, review):
    assert (review / "exit").read_text().strip() == "0"
    comp = setup(root, out, "alignment")
    assert read(out / "input.json") == read(review / "input.json")
    rows = read(review / "review.json")["runs"]
    info = {}
    for seed, name in [(None, "nominal"), (47, "pulse"), (48, "drift")]:
        prior = next(r for r in rows if r["seed"] == seed)
        output = {}
        info[name] = {}
        for key in ("baseline", "fixed", "adaptive"):
            if seed is None and key == "adaptive":
                assert prior[key]["events"] == prior["fixed"]["events"]
                info[name][key] = info[name]["fixed"]
                continue
            old = prior[key]
            record = []

            def make(*args):
                ctrl = Recorder(*args)
                for p in old["plans"]:
                    k = p["begin"]
                    selected = Profile(**p["rows"][p["selected"]]["profile"])
                    end, w, _ = ctrl.windows[k]
                    ctrl.windows[k] = (end, w, (selected,))
                record.append(ctrl)
                return ctrl

            row = run_one(root, comp, seed, cls=make)
            assert all(row[x] == old[x] for x in ("result", "events", "contacts", "counts"))
            ctrl = record[0]
            events = [alignment(ctrl.actual, e) for e in comp[3]]
            for n, e in zip(row["counts"], events):
                if e:
                    assert max((b - a + 1 for a, b in e["intervals"]), default=0) == n
                    e["support"] = support_by_interval(ctrl.tap.rows, e["intervals"])
            info[name][key] = dict(events=events, spacing=np.round(ctrl.actual, 6).tolist())
            output[key] = ctrl.frames
            print(name, key, events[-1], flush=True)
        if name == "drift":
            output.update(reference=ctrl.reference(comp[2]), parents=ctrl.parents, names=ctrl.names)
            write(out / "drift.json", output)
    write(out / "alignment.json", dict(source=sha(review / "review.json"), clips=info))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
