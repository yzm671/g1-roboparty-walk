"""Paired development comparisons and a fixed 1550 CPU regression after GPU release."""

import argparse
import os
from pathlib import Path

from monitor import summarize
from v4_bank import read, write
from v6a_run import PROFILE, frozen, verified, verify_pair_reports


def metrics(walk, turns):
    general = summarize(walk["results"])
    original = walk["results"]["original"]
    turn = turns["summary"]
    return dict(
        original_pass=original["pass"],
        original_slip_cm=original["max_slip_cm"],
        original_endpoint_cm=original["endpoint_cm"],
        completed_dev=general["completed_dev"],
        passed_dev=general["pass_dev"],
        dev_slip_cm=general["dev_slip_cm"],
        dev_endpoint_cm=general["dev_endpoint_cm"],
        completed_turns=turn["complete"],
        passed_turns=turn["passed"],
        turn_slip_cm=turn["slip_cm"],
        turn_endpoint_cm=turn["endpoint_cm"],
        turn_abs_lag_s=turn["mean_abs_lag_s"],
    )


def compare(a, b):
    """Positive deltas indicate larger errors in B. Do not average over failed clips."""
    keys = ("dev_slip_cm", "turn_slip_cm", "dev_endpoint_cm", "turn_endpoint_cm", "turn_abs_lag_s")
    delta = {k: None if a[k] is None or b[k] is None else b[k] - a[k] for k in keys}
    complete = all(r["completed_dev"] == 4 and r["completed_turns"] == 3 for r in (a, b))
    checks = dict(
        original_pass=b["original_pass"],
        complete=complete,
        strict_count_preserved=b["passed_dev"] >= a["passed_dev"] and b["passed_turns"] >= a["passed_turns"],
        lower_slip_both_groups=all(delta[k] is not None and delta[k] < 0 for k in keys[:2]),
        tracking_preserved=all(delta[k] is not None and delta[k] <= 0 for k in keys[2:]),
    )
    return dict(B_minus_A=delta, checks=checks, improved=all(checks.values()))


def main():
    parser = argparse.ArgumentParser()
    for k in ("root", "base", "parent", "assets", "dest"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from paired_final import read_milestone
    from v5_final import regression

    torch.set_num_threads(1)
    dest = args.dest
    assert read(dest / "exit_code") == 0 and not torch.cuda.is_available()
    gate = read(dest / "preflight.json")
    assert gate["profile"] == PROFILE
    files = frozen(args.root, args.base, args.parent, args.assets)
    reports = {s[0]: verified(dest, args.assets, files, "cuda:0", s) for s in PROFILE["gpu"]}
    assert reports == read(dest / "paired_summary.json")
    verify_pair_reports(reports["A"], reports["B"])
    out = dest / "final"
    out.mkdir(exist_ok=True)
    start = metrics(gate["baseline"], gate["baseline_turns"])
    rows = {}
    endpoints = {}
    for i in (1525, 1550):
        arms = {}
        for arm in ("A", "B"):
            folder = dest / arm / "reviews" / str(i)
            item = read_milestone(folder)
            walk = read(folder / "results.json")
            turns = read(folder / "turns.json")
            assert walk["limits"] == gate["baseline"]["limits"]
            assert turns["manifest_sha256"] == gate["turn_dev"]
            arms[arm] = metrics(walk, turns)
            if i == 1550:
                endpoints[arm] = item
        rows[str(i)] = dict(**arms, **compare(arms["A"], arms["B"]))
    write(
        out / "comparison.json",
        dict(start_1500=start, milestones=rows, improved_twice=all(v["improved"] for v in rows.values())),
    )
    print("Paired measures", rows, flush=True)
    # Regression is descriptive only. Do not choose a different checkpoint from it.
    regression_counts = {"V5_1500": read(args.parent / "final/regression.json")["V5_1500"]}
    for arm, item in endpoints.items():
        label = f"V6A_{arm}_1550"
        counts = regression(args.root, args.assets, out, label, item)
        regression_counts[label] = counts
        print(label, counts, flush=True)
    write(out / "regression.json", regression_counts)


if __name__ == "__main__":
    main()
