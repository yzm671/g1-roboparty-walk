"""CPU-only post-release paired review with nominal, high-rate and perturbed measurements."""

import argparse
import os
from pathlib import Path

from v4_bank import read, write
from v6a_run import verify_pair_reports
from v6a_final import metrics, compare
from v6b_run import PROFILE, frozen, verified


def main():
    cli = argparse.ArgumentParser()
    for k in ("root", "base", "parent", "assets", "dest"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from paired_final import read_milestone
    from v5_final import regression
    from touchdown_review import replay
    from evaluate import evaluate

    torch.set_num_threads(1)
    dest = a.dest
    assert read(dest / "exit_code") == 0 and not torch.cuda.is_available()
    gate = read(dest / "preflight.json")
    assert gate["profile"] == PROFILE and gate["direct"]["passed"]
    files = frozen(a.root, a.base, a.parent, a.assets)
    reports = {s[0]: verified(dest, a.assets, files, "cuda:0", s) for s in PROFILE["gpu"]}
    assert reports == read(dest / "paired_summary.json")
    verify_pair_reports(reports["A"], reports["B"], "v6b_arm")
    out = dest / "final"
    out.mkdir(exist_ok=True)

    def extra(label, policy, walk):
        r = replay(a.root, policy, "dev", walk)
        write(out / (label + "_high.json"), r)
        noisy = evaluate(a.root, policy, split="dev", extended="v5", seed=PROFILE["seed"])
        write(out / (label + "_perturbed.json"), noisy)
        return r

    baseline = metrics(gate["baseline"], gate["baseline_turns"])
    extra("V6A_A_1550", files[1], gate["baseline"])
    rows = {}
    endpoints = {}
    for it in (1575, 1600):
        arms = {}
        high = {}
        for arm in ("A", "B"):
            folder = dest / arm / "reviews" / str(it)
            item = read_milestone(folder)
            walk = read(folder / "results.json")
            turns = read(folder / "turns.json")
            assert (
                walk["limits"] == gate["baseline"]["limits"] and turns["manifest_sha256"] == gate["turn_dev"]
            )
            arms[arm] = metrics(walk, turns)
            high[arm] = extra(f"V6B_{arm}_{it}", folder / "policy.pt", walk)
            if it == 1600:
                endpoints[arm] = item
        check = compare(arms["A"], arms["B"])
        named = ["dev_00", "dev_02"]
        gains = {}
        for metric in ("total_cm", "high_total_cm", "entry40_cm", "high_peak_cm"):
            gains[metric] = all(
                metric in high["B"][k]
                and metric in high["A"][k]
                and high["B"][k][metric] < high["A"][k][metric]
                for k in named
            )
        rows[str(it)] = dict(**arms, **check, paired_reductions_both_clips=gains)
        write(
            out / "comparison.json",
            dict(
                start_1550=baseline,
                milestones=rows,
                improved_twice=len(rows) == 2
                and all(
                    x["improved"] and all(x["paired_reductions_both_clips"].values()) for x in rows.values()
                ),
            ),
        )
        print("Paired measures", it, rows[str(it)], flush=True)
    # These are historical regressions. They are never inputs to selection.
    counts = {"V6A_A_1550": read(a.parent / "final/regression.json")["V6A_A_1550"]}
    for arm, item in endpoints.items():
        label = f"V6B_{arm}_1600"
        counts[label] = regression(a.root, a.assets, out, label, item)
        print(label, counts[label], flush=True)
    write(out / "regression.json", counts)


if __name__ == "__main__":
    main()
