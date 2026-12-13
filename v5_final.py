"""CPU reviews after V5 training. Historical V4 blind examples are now regression data."""

import argparse
import os
from pathlib import Path

from paired_walk import HERE, START, check_stage, check_v5_assets, inputs
from v4_bank import digest, read, write


def control_run(dest):
    control = read(dest / "control.json")
    prior = Path(control["folder"]) / "final"
    assert control["commit"] == read(HERE / "v5.json")["control_commit"]
    for name in ("paired", "regression"):
        assert digest(prior / f"{name}.json") == control[name + "_sha256"]
    return read(prior / "paired.json"), read(prior / "regression.json")


def compare_dev(base, control, candidate):
    from paired_final import compare

    checks = compare(base, candidate, base)["checks"]
    matched = compare(control, candidate, base)["checks"] if control else None
    for k in ("dev_endpoint_cm", "dev_slip_cm"):
        x, y = base["general"][k], candidate["general"][k]
        checks[k] = None if x is None or y is None else y <= x
    passed = all(x is True for x in checks.values())
    if matched:
        passed &= all(x is True for x in matched.values())
    return dict(vs_1300=checks, vs_v4_b=matched, improved_on_dev=passed)


def regression(root, assets, out, label, item):
    from evaluate import evaluate
    from turn_review import review_turns

    policy = Path(item["policy"])
    assert digest(policy) == item["sha256"]
    turns = review_turns(root, policy, assets / "blind.json", split="blind", extended="v5")
    write(out / f"{label}_turn_regression.json", turns)
    counts = dict(blind=turns["summary"])
    for split in ("test", "holdout"):
        result = evaluate(root, policy, split=split, extended="v5")
        assert result["results"]["original"] == item["original"]
        write(out / f"{label}_{split}.json", result)
        rows = [r for n, r in result["results"].items() if n != "original"]
        counts[split] = dict(
            complete=sum(r["success"] for r in rows), passed=sum(r["pass"] for r in rows), total=len(rows)
        )
    return counts


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "parent", "assets", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root, parent, assets, dest = args.root, args.parent, args.assets, args.dest
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from paired_final import read_milestone

    torch.set_num_threads(1)
    assert read(dest / "exit_code") == 0
    files = inputs(root, parent, assets)
    check_v5_assets(assets)
    gate = read(dest / "preflight.json")
    assert gate["profile"] == read(HERE / "v5.json")
    for stage in gate["profile"]["gpu"]:
        check_stage(dest, assets, files, "cuda:0", stage, v5=True)
    historical, old_counts = control_run(dest)
    base = historical["baseline"]
    assert base["sha256"] == digest(files[1]) and base["turns"] == gate["baseline_turns"]["summary"]
    state = read(dest / "formal/reviews/state.json")
    chosen = state["best"]["iteration"]
    last = state["history"][-1]["iteration"]
    out = dest / "final"
    out.mkdir(exist_ok=True)
    records = {}
    for row in state["history"]:
        i = row["iteration"]
        item = read_milestone(dest / "formal/reviews" / str(i))
        control = historical["paired"].get(str(i), {}).get("B")
        records[i] = dict(V5=item, V4_B=control, **compare_dev(base, control, item))
    target = START + 200
    plan = dict(
        baseline=base,
        milestones=records,
        primary_iteration=target,
        reached_primary=last == target,
        stop=state["stop"],
        selected=chosen,
        primary_improved=records[target]["improved_on_dev"] if last == target else None,
    )
    write(out / "comparison.json", plan)
    print(
        "Last milestone", last, "selected", chosen, "primary improved", plan["primary_improved"], flush=True
    )
    counts = dict(baseline=old_counts["baseline"], V4_B_1500=old_counts["B"])
    for i in sorted({chosen, last}):
        key = f"V5_{i}"
        counts[key] = regression(root, assets, out, key, records[i]["V5"])
        print(key, counts[key], flush=True)
    write(out / "regression.json", counts)


if __name__ == "__main__":
    main()
