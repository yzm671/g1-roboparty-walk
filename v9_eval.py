"""Compare support timing and foot placement with identical A1550 starts on CPU."""

import sys
from pathlib import Path
import numpy as np
import torch

from audit_contact_substeps import Substeps
from contact_metrics import segments, integral_cm
from evaluate import INTERFACE, read, sha, simulate, write
from v6b_run import PROFILE
from v7_crossing import measure, pack
from v8_audit import bank_data, model
from v9_support import ARMS, Assist, schedule


class Trace(Substeps):
    def __init__(self):
        super().__init__()
        self.touch = []

    def __call__(self, m, d, floor, feet):
        super().__call__(m, d, floor, feet)
        self.touch.append(any(floor not in c.geom for c in self.copy.contact))


def contact_stats(force, speed, touch, s):
    assert force.shape == speed.shape and len(touch) == len(speed)
    assert np.all(speed[force < 20] == 0)
    short = 0.0
    peaks = []
    for side in range(2):
        for a, b in segments(force[:, side] >= 20):
            if b - a < 41:
                short += float(0.2 * speed[a:b, side].sum())
            else:
                peaks.append(integral_cm(speed[a:b, side], 500))
    return dict(
        all_cm=float(0.2 * speed.sum()),
        short_cm=short,
        stance_side_cm=float(0.2 * speed[:, 1 - s].sum()),
        swing_side_cm=float(0.2 * speed[:, s].sum()),
        self_samples=sum(touch),
        peak_cm=max(peaks, default=None),
    )


def describe(task, ctrl, tap, first, ended):
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    a, b = task["start"], task["end"]
    s = task["swing"]
    actual = np.asarray(ctrl.actual)
    assert len(f) == 10 * len(actual)
    m = measure(task, actual, first)
    # The fixed interval is (a - 200ms, b + 100ms] in original time.
    end = min(200, b + 5)
    valid = first + len(actual) >= end and not ended
    row = dict(task=task, lead=a - first, ended=ended, valid=valid, **m)
    if not valid:
        return row
    left = max(0, a - 10 - first) * 10
    right = (end - first) * 10
    contact = contact_stats(f[left:right], v[left:right], tap.touch[left:right], s)
    p = max(0, task["begin"] - first) * 10
    q = (task["stop"] - first) * 10
    force = f[p:q]
    # Joint assignment is fixed by reference speed, irrespective of policy force.
    pre = f[max(0, a - 8 - first) * 10 : (a - first) * 10]
    xy = actual[a - first - 1 : b - first]
    err = xy - ctrl.ref[a : b + 1, :2]
    loaded = force[:, s] >= 20
    support = force[:, 1 - s] >= 20
    motion = v[p:q]
    row["during_cm"] = float(0.2 * motion.sum())
    row["double_slip_cm"] = float(0.2 * motion[loaded & support].sum())
    row["early_swing_slip_cm"] = float(0.2 * motion[:, s].sum())
    row["support_slip_cm"] = float(0.2 * motion[:, 1 - s].sum())
    row.update(
        contact=contact,
        swing_ms=len(force) * 2,
        loaded_ms=int(loaded.sum()) * 2,
        double_ms=int((loaded & support).sum()) * 2,
        pre_loaded_ms=int((pre[:, s] >= 20).sum()) * 2,
        impulse_Ns=float(force[:, s].sum() / 500),
        rms_cm=float(100 * np.sqrt((err**2).sum(1).mean())),
        support_ms=int(support.sum()) * 2,
    )
    return row


def replay(actor, it, xml, data, first, tasks, mode, full=False, seed=None):
    if mode == "predict":
        from v9_predict import Predict

        ctrl = Predict(actor, data, first, tasks, it)
    else:
        ctrl = Assist(actor, data, first, tasks, it, mode)
    tap = Trace()

    class End(Exception):
        pass

    def act(x):
        if not full and ctrl.t >= 200:
            raise End
        return ctrl(x)

    try:
        result = simulate(
            act, it, xml, pack(data, first), "v5", seed=seed, observer=ctrl.observe, substep_observer=tap
        )
        ended = result["termination"]
    except End:
        assert ctrl.t == 200
        result = None
        ended = []
    rows = [describe(t, ctrl, tap, first, ended) for t in tasks]
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    all_contacts = contact_stats(f, v, tap.touch, 0)
    return dict(
        mode=mode,
        prediction=ctrl.report(tap, first) if mode == "predict" else None,
        first=first,
        steps=len(ctrl.actual),
        changes=int(np.count_nonzero(ctrl.changes)),
        max_change=max(ctrl.changes),
        events=rows,
        result=result,
        contacts=all_contacts,
    )


def summarize(rows):
    good = [r for r in rows if r["valid"]]
    out = dict(
        n=len(rows),
        valid=len(good),
        sustained=sum(r["consecutive"] >= 5 for r in good),
        deep=sum(r["deep"] for r in good),
        ordered=sum(r["order"] for r in good),
    )
    if good:
        for name in ("loaded_ms", "pre_loaded_ms", "double_ms", "support_ms", "rms_cm", "impulse_Ns"):
            out[name] = round(float(np.mean([r[name] for r in good])), 4)
        for name in ("all_cm", "stance_side_cm", "swing_side_cm", "short_cm", "self_samples"):
            out[name] = round(float(np.mean([r["contact"][name] for r in good])), 4)
    return out


def training(root, assets, actor, out, it, arms=ARMS):
    names, data, ref, table = bank_data(assets)
    runs = []
    for i, a, b, k, sign in table:
        sample = {
            key: (x[i * 201 : (i + 1) * 201] if x.ndim and len(x) == 65 * 201 else x)
            for key, x in data.items()
        }
        _, tasks = schedule(sample)
        matching = [t for t in tasks if t["k"] == k]
        assert len(matching) == 1, ("ambiguous reference support", names[i], k)
        e = matching[0]
        assert e["start"] == a and e["end"] == b
        print("Training event", names[i], a, e["swing"], e["behind"], flush=True)
        for arm in arms:
            trial = replay(actor, it, model(root), sample, a - 20, [e], arm)
            trial["clip"] = names[i]
            runs.append(trial)
        write(out / "train.json", runs)
    summary = {}
    for behind in (True, False):
        summary["behind" if behind else "front"] = {
            arm: summarize(
                [
                    p["events"][0]
                    for p in runs
                    if p["mode"] == arm and p["events"][0]["task"]["behind"] == behind
                ]
            )
            for arm in arms
        }
    write(out / "scores.json", summary)
    print(summary, flush=True)


def development(root, actor, out, it, predict=False, seed=None):
    bank = root / "data/g1_multi_v2"
    refs = [r for r in read(bank / "manifest.json")["scenes"] if r["split"] == "dev"]
    original = root / "outputs/g1_walk_pilot/g1_walk_official_50hz.npz"
    all_runs = {}
    frozen = read(root / "outputs/g1_v6_contact/start_A_1550/results.json")
    for item in [dict(name="original", ref_sha256=it["motion_sha256"]), *refs]:
        name = item["name"]
        path = original if name == "original" else bank / "refs" / (name + ".npz")
        assert sha(path) == item["ref_sha256"]
        with np.load(path) as f:
            data = dict(f)
        tasks = [e for e in schedule(data)[1] if e["behind"]]
        print("Fixed start", name, len(tasks), flush=True)
        trials = {}
        choices = ("base", "predict") if predict else ARMS if tasks else ("base", "both", "free")
        for arm in choices:
            rec = replay(actor, it, model(root), data, 0, tasks, arm, True, seed)
            if seed is None and (not tasks or arm == "base"):
                assert not rec["changes"] and rec["result"] == frozen["results"][name]
            if not tasks and arm != "base":
                assert not rec["changes"] and rec["result"] == trials["base"]["result"]
            trials[arm] = rec
        all_runs[name] = trials
        write(out / ("dev.json" if seed is None else "perturbed.json"), all_runs)


def main(root, assets, out, split):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    teacher = root / "outputs/g1_v6_contact/start_A_1550/policy.pt"
    it = read(INTERFACE)
    assert sha(teacher) == PROFILE["teacher_sha256"]
    assert sha(model(root)) == read(root / "data/g1_multi_v2/manifest.json")["xml_sha256"]
    actor = torch.jit.load(str(teacher), map_location="cpu").eval()
    assert split in ("train", "dev", "forecast", "check")
    write(
        out / "source.json",
        dict(split=split, teacher=sha(teacher), xml=sha(model(root)), interface=sha(INTERFACE)),
    )
    if split == "forecast":
        training(root, assets, actor, out, it, ("base", "predict"))
    elif split == "check":
        development(root, actor, out, it, True)
        development(root, actor, out, it, True, PROFILE["seed"])
    elif split == "train":
        training(root, assets, actor, out, it)
    else:
        development(root, actor, out, it)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
