"""Diagnostic replay from an earlier reference pose, isolated from ranking and PPO."""

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from contact_metrics import segments
from evaluate import INTERFACE, read, sha, simulate, write
from v7_event import actual_spacing, reference_spacing, crossings, run_trial


def foot_budget(f, v):
    # Fixed right-endpoint integration over (3500,3900] ms on the original clock.
    assert f.shape == v.shape == (2010, 2) and np.all(v[f < 20] == 0)
    rows = {}
    for side, j in enumerate("LR"):
        long = np.zeros(len(v), dtype=bool)
        for a, b in segments(f[:, side] >= 20):
            if b - a >= 41:
                long[a:b] = True
        mask = long[1750:1950]
        s = 0.2 * v[1750:1950, side]
        rows[j] = dict(all_cm=float(s.sum()), long_cm=float(s[mask].sum()), short_cm=float(s[~mask].sum()))
    return rows


def pack(data, start):
    # Reuse the original, finite preview. Never evaluate a padded step.
    idx = np.minimum(np.arange(201) + start, 200)
    buffer = BytesIO()
    np.savez(buffer, **{k: (x[idx] if x.ndim and len(x) == 201 else x) for k, x in data.items()})
    buffer.seek(0)
    return buffer


def measure(event, actual, first):
    a, b = event["start"], event["end"]
    assert first < a
    # actual[i] is the post-step state at reference frame first+i+1.
    lo = max(first + 1, a - 5)
    hi = min(b + 5, 200)
    window = actual[lo - first - 1 : hi - first]
    seen = first + len(actual)
    if seen < b:
        return dict(complete=False, last=seen)
    size = window[:, 1]
    aligned = window[:, 0] * event["x"] > 0
    return dict(
        complete=True,
        last=seen,
        min_y=float(size.min()),
        order=bool(((size < 0) & aligned).any()),
        deep=bool(((size <= -0.10) & aligned).any()),
        consecutive=max([int(b - a) for a, b in segments((size < 0) & aligned)] or [0]),
        xy_at_peak=actual[event["k"] - first - 1].tolist(),
    )


def rollout(data, actor, it, xml, start):
    actual = []

    def observe(m, d, floor, feet, force, speed):
        actual.append(actual_spacing(m, d, feet))

    class End(Exception):
        pass

    def step(x):
        if len(actual) >= 200 - start:
            raise End
        return actor(x)

    try:
        result = simulate(step, it, xml, pack(data, start), "v5", observer=observe)
    except End:
        assert len(actual) == 200 - start
        return np.asarray(actual), []
    return np.asarray(actual), result["termination"]


def compare_clips(root, assets, nets, it, xml, out, previous):
    bank = assets / "B_bank"
    assert sha(bank / "train.npz") == read(INTERFACE.with_name("v6b.json"))["train_sha256"]
    names = [r["name"] for r in read(bank / "manifest.json")["scenes"] if r["split"] == "train"]
    with np.load(bank / "train.npz") as f:
        merged = dict(f)
    selected = read(previous / "coverage.json")["selected"]
    with np.load(root / "data/g1_multi_v2/refs/dev_00.npz") as f:
        dev = dict(f)
    clips = {"dev_00": dev}
    for name in selected:
        i = names.index(name)
        clips[name] = {
            k: (x[i * 201 : (i + 1) * 201] if x.ndim and len(x) == 201 * 65 else x) for k, x in merged.items()
        }
    report = []
    for name, data in clips.items():
        ref = reference_spacing(data)
        # Exclude initialized crossovers and require a non-crossed start.
        events = [e for e in crossings(ref) if e["start"] > 0 and e["y"] <= -0.10]
        if not events:
            continue
        print("Crossover", name, flush=True)
        for label in ("V7_1575", "A1550"):
            samples = {}
            for e in events:
                row = dict(clip=name, policy=label, reference=e, starts={})
                for tag, lead in (("full", None), ("minus400", 20), ("minus100", 5)):
                    start = 0 if lead is None else max(0, e["start"] - lead)
                    if ref[start, 1] < 0:
                        continue
                    if start not in samples:
                        samples[start] = rollout(data, nets[label], it, xml, start)
                    actual, termination = samples[start]
                    result = measure(e, actual, start)
                    row["starts"][tag] = dict(
                        frame=start, initial_y=float(ref[start, 1]), ended_by=termination, **result
                    )
                    if start == 0:
                        if name == "dev_00":
                            orig = read(previous / "events.json")[label]
                        else:
                            orig = selected[name]["trials"][label]
                        prev = next(x for x in orig["tracking"]["episodes"] if x["k"] == e["k"])
                        if result["complete"]:
                            np.testing.assert_allclose(
                                result["xy_at_peak"], prev["xy_at_peak"], atol=1e-7, rtol=0
                            )
                report.append(row)
    write(out / "restart.json", report)


def main(root, assets, previous, out):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available() and read(previous / "exit") == 0
    run = Path((root / "outputs/g1_v7/latest_run").read_text().strip())
    src = read(previous / "sources.json")
    assert sha(run / "final/summary.json") == src["summary"]
    it = read(INTERFACE)
    ref = root / "data/g1_multi_v2/refs/dev_00.npz"
    xml = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(ref) == src["ref"] and sha(xml) == src["xml"]
    nets = {}
    for label, row in read(run / "final/summary.json")["rows"].items():
        w = Path(row["policy"])
        assert sha(w) == src["policies"][label]
        nets[label] = torch.jit.load(str(w), map_location="cpu").eval()
    budgets = {}
    events = read(previous / "events.json")
    for name in (
        "V7_1575",
        "A1550",
        "control1575",
        "A1550_176_180",
        "A1550_165_201",
        "hold_triple",
        "hold_right_triple",
        "perturbed",
        "perturbed_hold",
    ):
        r = events[name]
        row, z = run_trial(
            nets,
            it,
            xml,
            ref,
            r["policy"],
            r["donor"],
            r["first"],
            r["exclusive_end"],
            r["columns"],
            r["result"]["seed"],
        )
        assert row == r
        budgets[name] = foot_budget(z["force"], z["speed"])
        assert abs(sum(x["all_cm"] for x in budgets[name].values()) - row["both_feet_3500_3900_cm"]) < 1e-6
        np.savez_compressed(out / (name + ".npz"), force=z["force"], speed=z["speed"])
    write(out / "budget.json", budgets)
    compare_clips(root, assets, nets, it, xml, out, previous)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
