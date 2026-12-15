"""CPU-only fixed-start regression. Keep every loaded sample, including short contacts."""

import numpy as np
from audit_contact_substeps import Substeps
from contact_metrics import high_resolution, segments
from evaluate import INTERFACE, read, sha, simulate
from v7_event import actual_spacing, reference_spacing, crossings
from v7_crossing import measure, foot_budget
from v8_audit import model, summary


class Trace(Substeps):
    def __init__(self):
        super().__init__()
        self.self_contact = []
        self.spacing = []

    def __call__(self, m, d, floor, feet):
        super().__call__(m, d, floor, feet)
        self.self_contact.append(any(floor not in c.geom for c in self.copy.contact))
        if len(self.rows) % 10 == 0:
            self.spacing.append(actual_spacing(m, self.copy, feet))


def inspect_clip(root, actor, name):
    source = root / "data/g1_multi_v2/refs" / (name + ".npz")
    tap = Trace()
    metrics = simulate(actor, read(INTERFACE), model(root), source, "v5", substep_observer=tap)
    out = dict(metrics=metrics, reference_sha=sha(source), self_contact_samples=sum(tap.self_contact))
    if not metrics["success"]:
        return out
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    high = high_resolution(dict(force=f, speed=v))
    short = np.zeros_like(f, dtype=bool)
    for side in range(2):
        for start, end in segments(f[:, side] >= 20):
            if end - start < 41:
                short[start:end, side] = True
    with np.load(source) as data:
        ref = reference_spacing(data)
    actual = np.array(tap.spacing)[:200]
    assert actual.shape == ref[1:].shape
    rows = []
    for event in crossings(ref):
        if event["start"] == 0 or event["y"] > -0.1:
            continue
        a, b = event["start"], event["end"]
        error = actual[a - 1 : b] - ref[a : b + 1]
        rows.append(
            dict(
                reference=event,
                ended_by=[],
                xy_rms_cm=float(100 * np.sqrt((error**2).sum(1).mean())),
                **measure(event, actual, 0),
            )
        )
    out.update(
        crossings=rows,
        summary=summary(rows),
        peak_cm=high["peak_cm"],
        all_cm=float(0.2 * v.sum()),
        short_cm=float(0.2 * v[short].sum()),
        ankle_rms_cm=float(100 * np.sqrt(((actual - ref[1:]) ** 2).sum(1).mean())),
    )
    if name == "dev_00":
        assert len(rows) == 3
        budget = foot_budget(f, v)
        out["landing"] = dict(
            both_cm=sum(r["all_cm"] for r in budget.values()),
            feet=budget,
            self_contact_samples=sum(tap.self_contact[1750:1950]),
        )
    return out


def compare_crossing(old, new):
    a, b = old["restart"], new["restart"]
    checks = dict(
        sustained_400=b["400"]["sustained"] > a["400"]["sustained"],
        short_lead_preserved=all(b[k]["sustained"] >= a[k]["sustained"] for k in ("100", "200")),
        restart_complete=all(r["complete"] == 13 and r["terminated"] == 0 for r in b.values()),
    )
    for name in ("dev_00", "dev_02"):
        x, y = old[name], new[name]
        assert x["reference_sha"] == y["reference_sha"]
        checks[name + "_complete"] = y["metrics"]["success"]
        if not checks[name + "_complete"]:
            continue
        for k in ("all_cm", "short_cm", "self_contact_samples", "peak_cm"):
            checks[name + "_" + k] = y[k] is not None and x[k] is not None and y[k] <= x[k]
        for k in ("root_mean_cm", "endpoint_cm"):
            checks[name + "_" + k] = y["metrics"][k] <= x["metrics"][k]
        if name == "dev_00":
            checks["sustained_dev"] = y["summary"]["sustained"] > x["summary"]["sustained"]
            checks["ankle_tracking"] = y["ankle_rms_cm"] < x["ankle_rms_cm"]
            checks["landing_distance"] = y["landing"]["both_cm"] <= x["landing"]["both_cm"]
            checks["landing_self_contact"] = (
                y["landing"]["self_contact_samples"] <= x["landing"]["self_contact_samples"]
            )
    return checks
