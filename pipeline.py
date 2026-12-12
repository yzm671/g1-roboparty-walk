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
        for split in ("dev", "test"):
            for tag, policy, flags in [("base", args.teacher, ["--legacy"]), ("selected", selected, [])]:
                run(here / "evaluate.py", root, policy, out / f"{tag}_{split}.json", "--split", split, *flags)
        return
    if args.mode == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for split in ("dev", "train"):
            run(
                here / "evaluate.py",
                root,
                args.teacher,
                dest / f"teacher_{split}.json",
                "--legacy",
                "--split",
                split,
            )
    else:
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
            raise RuntimeError("Exactly one allocated GPU is required")
    for stage, envs, updates, interval in plan[args.mode]:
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
            "--seed",
            plan["seed"],
            *review,
        )
        report = read(dest / stage / "report.json")
        assert report["passed"] and report["reload_and_step"] and report["jit_checked"]
        assert report["observations"] == 157 and report["actions"] == 29 and report["device"] == device
        assert report["warm_start_max_action_error"] < 0.002 and report["updated_track_weight_norm"] > 0
        if args.mode == "cpu":
            assert report["clip_terminal_checked"] and report["max_abs_onnx"] < 0.0001
            assert min(report["samples_per_clip"]) > 0 and report["clip_end_count"] > 1
        if not interval:
            assert report["last_checkpoint"] == f"model_{updates - 1}.pt"
        print("Passed", stage, flush=True)


if __name__ == "__main__":
    main()
