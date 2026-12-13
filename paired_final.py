"""Compare matched V4 milestones first, then evaluate the predeclared endpoints on blind turns."""

import argparse
import json
import os
from pathlib import Path

import torch
from evaluate import evaluate, read, write, sha
from monitor import summarize
from paired_walk import PLAN, START, check_stage, inputs
from turn_review import review_turns


def read_milestone(folder):
    dev = read(folder / "results.json")
    turns = read(folder / "turns.json")
    assert dev["policy_sha256"] == turns["policy_sha256"] == sha(folder / "policy.pt")
    return dict(
        policy=str(folder / "policy.pt"),
        sha256=dev["policy_sha256"],
        general=summarize(dev["results"]),
        original=dev["results"]["original"],
        turns=turns["summary"],
    )


def compare(a, b, base):
    general = b["general"]
    x, y = a["turns"], b["turns"]
    assert x["total"] == y["total"] == base["turns"]["total"] == 3
    checks = dict(
        original_pass=general["original_pass"],
        preserved_completion=general["completed_dev"] == 4,
        preserved_strict_count=general["pass_dev"]
        >= max(a["general"]["pass_dev"], base["general"]["pass_dev"]),
        all_turns_complete=y["complete"] == x["complete"] == x["total"],
    )
    for key in ("endpoint_cm", "mean_abs_lag_s", "slip_cm"):
        if x[key] is None or y[key] is None:
            checks[key] = None
        elif key == "slip_cm":
            checks[key] = y[key] <= x[key]
        else:
            checks[key] = y[key] < x[key]
    return dict(checks=checks, improved_on_dev=all(v is True for v in checks.values()))


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "parent", "assets", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    root, parent, assets, dest = args.root, args.parent, args.assets, args.dest
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    assert read(dest / "exit_code") == 0
    files = inputs(root, parent, assets)
    gate = read(dest / "preflight.json")
    assert sha(assets / "blind.json") == gate["blind"]
    reports = {s[0]: check_stage(dest, assets, files, "cuda:0", s) for s in PLAN["gpu"]}
    for key in (
        "source_sha256",
        "optimizer_steps_before",
        "resume_learning_rate",
        "optimizer_steps_after",
        "events",
        "iterations_requested",
    ):
        assert reports["A"][key] == reports["B"][key]
    out = dest / "final"
    out.mkdir(exist_ok=True)
    base = dict(
        policy=str(files[1]),
        sha256=sha(files[1]),
        general=summarize(gate["baseline"]["results"]),
        original=gate["baseline"]["results"]["original"],
        turns=gate["baseline_turns"]["summary"],
    )
    results = {}
    for iteration in (START + 100, START + 200):
        a, b = [read_milestone(dest / arm / "reviews" / str(iteration)) for arm in ("A", "B")]
        results[str(iteration)] = dict(A=a, B=b, **compare(a, b, base))
    final = results[str(START + 200)]
    plan = dict(
        baseline=base,
        paired=results,
        primary_iteration=START + 200,
        improved_on_dev=final["improved_on_dev"],
        samples_added_B=reports["B"]["samples_per_clip"][-5:],
    )
    write(out / "paired.json", plan)
    print("Primary comparison", json.dumps(final["checks"]), flush=True)
    summaries = {}
    for tag, record in [("baseline", base), ("A", final["A"]), ("B", final["B"])]:
        policy = Path(record["policy"])
        assert sha(policy) == record["sha256"]
        blind = review_turns(root, policy, assets / "blind.json", split="blind")
        write(out / f"{tag}_blind.json", blind)
        counts = dict(blind=blind["summary"])
        for split in ("test", "holdout"):
            review = evaluate(root, policy, split=split)
            if tag == "baseline":
                assert review["results"] == read(parent / "final" / f"selected_{split}.json")["results"]
            write(out / f"{tag}_{split}.json", review)
            rows = [r for name, r in review["results"].items() if name != "original"]
            counts[split] = dict(
                complete=sum(r["success"] for r in rows), passed=sum(r["pass"] for r in rows), total=len(rows)
            )
        summaries[tag] = counts
        print(tag, counts, flush=True)
    write(out / "regression.json", summaries)


if __name__ == "__main__":
    main()
