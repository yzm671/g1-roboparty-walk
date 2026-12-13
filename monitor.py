"""Checkpoint selection: development data only, no test access during PPO."""

from pathlib import Path
import json
import statistics


def score(row):
    # Partial credit for survival, then tracking quality and strict acceptance.
    # No credit for a missing endpoint or an unmeasurable stance.
    if not row["success"]:
        return 0.4 * row["steps"] / 201
    endpoint = row["endpoint_cm"]
    slip = row["max_slip_cm"]
    return (
        0.45
        + 0.20 / (1 + endpoint / 10)
        + 0.1 / (1 + row["mean_cm"] / 5)
        + (0.10 / (1 + slip / 2) if slip is not None else 0.0)
        + 0.15 * row["pass"]
    )


def summarize(rows):
    dev = [r for k, r in rows.items() if k.startswith("dev_")]
    assert len(dev) == 4 and len(rows) == 5

    def complete_mean(key):
        if any(not r["success"] or r[key] is None for r in dev):
            return None
        return statistics.fmean(r[key] for r in dev)

    return dict(
        score=0.8 * statistics.fmean(map(score, dev)) + 0.2 * score(rows["original"]),
        completed_dev=sum(r["success"] for r in dev),
        pass_dev=sum(r["pass"] for r in dev),
        original_pass=rows["original"]["pass"],
        all_pass=all(r["pass"] for r in rows.values()),
        dev_slip_cm=complete_mean("max_slip_cm"),
        dev_endpoint_cm=complete_mean("endpoint_cm"),
    )


def include_turns(entry, turns):
    summary = turns["summary"]
    assert summary["total"] == 3 == len(turns["results"])
    entry["walk_score"] = entry["score"]
    entry["all_pass"] = entry["all_pass"] and summary["passed"] == summary["measured"] == 3
    lag = summary["mean_abs_lag_s"]
    timing = 0.0 if lag is None else 1 / (1 + lag / 0.12)
    entry["score"] = (
        0.50 * entry["walk_score"]
        + 0.40 * statistics.fmean(map(score, turns["results"].values()))
        + 0.10 * timing
    )


def decision(history):
    assert history
    # Plateau and regression are distinct from successful completion.
    if len(history) >= 2 and all(r["all_pass"] for r in history[-2:]):
        return "accepted_dev_twice"
    if (
        len(history) >= 3
        and history[-1]["iteration"] >= 400
        and all(x.get("completed_dev", 1) == 0 and not x.get("original_pass") for x in history[-3:])
    ):
        return "dev_collapse"
    if history[-1]["iteration"] >= 800 and len(history) >= 5:
        older = max(r["score"] for r in history[:-4])
        recent = max(r["score"] for r in history[-4:])
        if recent <= older + 0.01:
            return "dev_plateau"
    return None


class StopTraining(Exception):
    pass


def train_with_reviews(runner, root, out, iterations, *, turn_dev=None, v5=False, entry_stats=None, guard_arm=None):
    from evaluate import evaluate, write

    version = "v5" if v5 else "preview"
    start = runner.current_learning_iteration
    save = runner.save
    reviews = out / "reviews"
    reviews.mkdir()
    history = []
    seen = set()

    def save_and_review(path, infos=None):
        it = runner.current_learning_iteration
        if it in seen:
            return
        save(path, infos)
        seen.add(it)
        if it == 0 and iterations > 1:
            return
        directory = reviews / str(it)
        directory.mkdir()
        runner.export_policy_to_jit(path=str(directory), filename="policy.pt")
        results = evaluate(root, directory / "policy.pt", split="dev", extended=version)
        write(directory / "results.json", results)
        rows = results["results"]
        dev = [row for name, row in rows.items() if name.startswith("dev_")]
        assert len(dev) == 4 and len(rows) == 5
        reward = list(runner.logger.rewbuffer)
        entry = dict(
            iteration=it,
            updates=it + 1,
            run_updates=it + 1 - start,
            checkpoint=Path(path).name,
            mean_reward_100=statistics.fmean(reward) if reward else None,
            **summarize(rows),
        )
        if turn_dev is not None:
            from turn_review import review_turns

            turn = review_turns(root, directory / "policy.pt", turn_dev, extended=version)
            write(directory / "turns.json", turn)
            entry["turns"] = turn["summary"]
            if v5:
                include_turns(entry, turn)
        pause = None
        if entry_stats is not None:
            entry["entry"] = entry_stats.summary()
        if guard_arm:
            from v6b_guard import reason as check_entry

            pause = check_entry(entry, rows, guard_arm, out)
        history.append(entry)
        reason = pause or decision(history)
        best = max(
            history,
            key=lambda record: (
                record["all_pass"],
                record["original_pass"],
                record["completed_dev"] + record["turns"]["complete"] if v5 else 0,
                record["pass_dev"] + (record["turns"]["passed"] if v5 else 0),
                record["score"],
            ),
        )
        state = dict(
            best=best, history=history, stop=reason or ("budget" if it + 1 == start + iterations else None)
        )
        write(reviews / "state.tmp", state)
        (reviews / "state.tmp").replace(reviews / "state.json")
        if pause:
            write(out.parent / "paused.json", dict(stage=out.name,iteration=it,reason=pause))
        print("Development review", json.dumps(entry), "stop", state["stop"], flush=True)
        if reason:
            raise StopTraining(reason)

    runner.save = save_and_review
    try:
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    except StopTraining as stop:
        runner.logger.stop_logging_writer()
        print("Clean stop after checkpoint", str(stop), flush=True)
    finally:
        runner.save = save
    assert history, "No checkpoint reviews"
    return json.loads((reviews / "state.json").read_text())
