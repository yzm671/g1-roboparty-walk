"""CPU check and sequential GPU stages. Launch only inside the allotted device scope."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def run(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True)


def read(file):
    return json.loads(file.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cpu", "gpu", "final"])
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    dest = args.destination.resolve()
    root = args.root.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    plan = read(here / "profile.json")
    if args.mode == "final":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        selected = dest / "formal/ppo/exported/policy.pt"
        state = read(dest / "formal/reviews/state.json")
        report = read(dest / "formal/report.json")
        assert report["passed"] and state["stop"] and report["checkpoint"] == state["best"]["checkpoint"]
        out = dest / "final"
        out.mkdir(exist_ok=True)
        for split in ("dev", "test", "holdout"):
            for tag, policy, flags in [("base", args.teacher, []), ("selected", selected, [])]:
                run(here / "evaluate.py", root, policy, out / f"{tag}_{split}.json", "--split", split, *flags)
        original = read(out / "base_dev.json")["results"]
        candidate = read(out / "selected_dev.json")["results"]
        from monitor import summarize

        v2, v3 = summarize(original), summarize(candidate)
        improved = (
            v3["original_pass"]
            and v3["completed_dev"] == 4
            and v3["pass_dev"] >= v2["pass_dev"]
            and v3["dev_slip_cm"] is not None
            and v3["dev_slip_cm"] <= 0.9 * v2["dev_slip_cm"]
            and v3["dev_endpoint_cm"] <= v2["dev_endpoint_cm"]
            and v3["score"] >= v2["score"]
        )
        (out / "selection.json").write_text(
            json.dumps(dict(v2=v2, v3=v3, improved_on_dev=improved), indent=2) + "\n"
        )
        return
    if args.mode == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for split in ("dev",):
            run(
                here / "evaluate.py",
                root,
                args.teacher,
                dest / f"teacher_{split}.json",
                "--split",
                split,
            )
    else:
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
            raise RuntimeError("Exactly one allocated GPU is required")
    for stage, envs, updates, interval, slip in plan[args.mode]:
        device = "cpu" if args.mode == "cpu" else "cuda:0"
        review = ["--review", "--interval", interval] if interval else []
        print(f"Starting {stage}, {envs} envs, {updates} PPO updates", flush=True)
        run(
            here / "train.py",
            root,
            dest / stage,
            "--source",
            args.source,
            "--teacher",
            args.teacher,
            "--num-envs",
            envs,
            "--iterations",
            updates,
            "--device",
            device,
            "--slip",
            slip,
            "--seed",
            plan["seed"],
            *review,
        )
        report = read(dest / stage / "report.json")
        assert report["passed"] and report["reload_and_step"] and report["jit_checked"]
        assert report["observations"] == 167 and report["actions"] == 29 and report["device"] == device
        assert report["warm_start_max_action_error"] < 0.002 and report["updated_track_weight_norm"] > 0
        assert report["slip_mode"] == slip and report["qualified_stances"] > 0
        if args.mode == "cpu":
            assert (
                report["no_preview_leak"]
                and report["clip_terminal_checked"]
                and report["max_abs_onnx"] < 0.0001
            )
            assert min(report["samples_per_clip"]) > 0 and report["clip_end_count"] > 1
        if not interval:
            assert report["last_checkpoint"] == f"model_{updates - 1}.pt"
        if stage == "control":
            assert report["last_checkpoint"] == "model_100.pt"
        if stage == "formal":
            from monitor import summarize

            comparison = {}
            for tag in ("control", "formal"):
                review = read(dest / tag / "reviews/100/results.json")
                comparison[tag] = summarize(review["results"])
            (dest / "paired_100.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print("Passed", stage, flush=True)


if __name__ == "__main__":
    main()
