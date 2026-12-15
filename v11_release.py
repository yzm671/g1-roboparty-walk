"""Check if correcting a still-loaded swing leg causes the crossing slip.

Use feedback from the last available 50 Hz state. Measure the next 10 physical
samples separately; never infer unloading from a planned swing interval.
"""

from pathlib import Path
import sys
import numpy as np
from evaluate import read, write, contacts
from v9_support import assistance
from v11_entry import setup
from v11_transfer import Transfer, trial


def split_slip(force, speed, masks, s):
    assert len(force) == len(speed) == 10 * len(masks)
    loaded = force[:, s] >= 20
    double = loaded & (force[:, 1 - s] >= 20)
    start = np.repeat(masks, 10)
    cm = speed[:, s] * 0.2

    def amount(mask):
        return float(cm[mask].sum())

    return dict(
        swing_cm=amount(loaded),
        double_cm=amount(double),
        already_loaded_cm=amount(start & loaded),
        after_touch_cm=amount((~start) & loaded),
        ms_under_load=int(2 * loaded.sum()),
    )


class Release(Transfer):
    def __init__(self, actor, it, data, tasks, fixed, config):
        super().__init__(actor, it, data, tasks, fixed, config)
        self.e = tasks[1]
        self.mask = []

    def __call__(self, k, m, d, floor, feet, act, observe, advance, terminate):
        base = super().__call__(k, m, d, floor, feet, act, observe, advance, terminate)
        e = self.e
        if not e["begin"] <= k < e["stop"]:
            return base
        loads = contacts(m, d, floor, feet)[0]
        loaded = loads[e["swing"]] >= 20
        self.mask.append(bool(loaded))
        if not loaded or self.config["gate"] == "open":
            return base
        if self.config["gate"] == "wait":
            return act
        assert self.config["gate"] == "lift"
        extra = assistance(m, d, feet, self.ref, k, e, "lift", self.it, loads)
        return act + extra.astype(np.float32)


def measured(root, components, config, seed):
    instances = []

    def make(*args):
        instances.append(Release(*args))
        return instances[0]

    row = trial(root, components, config, seed, cls=make)
    ctrl = instances[0]
    i = 10 * ctrl.e["begin"]
    j = 10 * ctrl.e["stop"]
    if ctrl.mask:
        f, v = np.asarray(ctrl.tap.rows[i:j]).transpose(1, 0, 2)
        slip = split_slip(f, v, ctrl.mask, ctrl.e["swing"])
        if row["events"][1]["valid"]:
            assert abs(slip["swing_cm"] - row["events"][1]["early_swing_slip_cm"]) < 1.0e-8
        row["slip"] = slip
    return row


def main(root, out):
    components = setup(root, out, "release")
    *_, seq, fixed = components
    old = read(seq / "sequence.json")["dev_00"]
    rows = []
    arms = [
        (fixed[1], "off", "open"),
        (6, "off", "open"),
        (fixed[1], "lateral", "open"),
        (6, "lateral", "open"),
        (6, "lateral", "wait"),
        (6, "lateral", "lift"),
    ]
    for seed in (None, 43, 44, 45, 46, 47):
        for mode, axes, gate in arms:
            cfg = dict(mode=mode, axes=axes, gate=gate, swing="base")
            row = measured(root, components, cfg, seed)
            if mode == fixed[1] and axes == "off":
                ref = old["nominal" if seed is None else str(seed)]
                for key in ("result", "contacts", "events"):
                    assert row[key] == ref[key]
            rows.append(row)
            write(out / "release.json", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
