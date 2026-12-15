"""CPU replays for full landing predictions. Keep training and development separate."""

import sys
from pathlib import Path
import numpy as np
import torch
from evaluate import read, write, sha, simulate, INTERFACE
from v7_crossing import pack
from v8_audit import bank_data, model, PROFILE
from v9_eval import Trace, contact_stats, describe, replay, summarize
from v9_support import schedule
from v10_plan import LandingPlan, OPTIONS, landing


def planned(actor, it, xml, data, first, events, full=False, seed=None):
    ctrl = LandingPlan(actor, it, data, events, first, 201 if full else 200)
    tap = Trace()

    class End(Exception):
        pass

    def act(x):
        if not full and len(ctrl.actual) >= 200 - first:
            raise End
        return actor(x)

    try:
        result = simulate(
            act,
            it,
            xml,
            pack(data, first),
            "v5",
            seed=seed,
            observer=ctrl.observe,
            substep_observer=tap,
            planner=ctrl,
        )
        ended = result["termination"]
    except End:
        assert len(ctrl.actual) == 200 - first
        result = None
        ended = []
    f, v = np.asarray(tap.rows).transpose(1, 0, 2)
    rows = [describe(e, ctrl, tap, first, ended) for e in events]
    for plan in ctrl.plans:
        a = (plan["begin"] - first) * 10
        b = (plan["end"] - first) * 10
        if b > len(f):
            assert ended
            continue
        event = next(e for e in events if e["start"] == plan["start"])
        measured = landing(f[a:b], v[a:b], tap.touch[a:b], 1 - event["swing"], plan["begin"])
        plan["measured"] = measured
        if seed is None:
            chosen = plan["rows"][plan["selected"]]
            assert chosen["complete"] and plan["max_error"] < 1.0e-8
            assert measured == {k: chosen[k] for k in measured}
    if not ended:
        assert len(ctrl.plans) == len(events) and not ctrl.expected
    return dict(
        mode="long",
        first=first,
        steps=len(ctrl.actual),
        changes=int(np.count_nonzero(ctrl.changes)),
        plans=ctrl.plans,
        events=rows,
        result=result,
        contacts=contact_stats(f, v, tap.touch, 0),
    )


def inputs(root, out, split):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    teacher = root / "outputs/g1_v6_contact/start_A_1550/policy.pt"
    it = read(INTERFACE)
    assert (
        sha(teacher) == PROFILE["teacher_sha256"]
        and sha(model(root)) == read(root / "data/g1_multi_v2/manifest.json")["xml_sha256"]
    )
    actor = torch.jit.load(str(teacher), map_location="cpu").eval()
    write(
        out / "source.json",
        dict(
            split=split, teacher=sha(teacher), xml=sha(model(root)), interface=sha(INTERFACE), options=OPTIONS
        ),
    )
    return actor, it


def train(root, assets, out, actor, it, legacy):
    old = Path((legacy / "latest_forecast").read_text().strip())
    assert read(old / "exit") == 0
    frozen = read(old / "train.json")
    names, data, ref, table = bank_data(assets)
    runs = []
    for i, a, b, k, sign in table:
        sample = {
            key: (x[i * 201 : (i + 1) * 201] if x.ndim and len(x) == 65 * 201 else x)
            for key, x in data.items()
        }
        e = next(x for x in schedule(sample)[1] if x["k"] == k)
        prior = [r for r in frozen if r["clip"] == names[i] and r["first"] == a - 20]
        assert [p["mode"] for p in prior] == ["base", "predict"]
        base = replay(actor, it, model(root), sample, a - 20, [e], "base")
        for key in ("events", "contacts", "steps"):
            assert base[key] == prior[0][key], (names[i], key)
        trial = planned(actor, it, model(root), sample, a - 20, [e])
        trial["clip"] = names[i]
        runs.extend([*prior, trial])
        write(out / "train.json", runs)
        p = trial["plans"][0]
        r = trial["events"][0]
        print(names[i], a, OPTIONS[p["selected"]], p["tail_ms"], r.get("consecutive"), r["valid"], flush=True)
    groups = {}
    for role in ("front", "behind"):
        groups[role] = {
            mode: summarize(
                [
                    x["events"][0]
                    for x in runs
                    if x["mode"] == mode and x["events"][0]["task"]["behind"] == (role == "behind")
                ]
            )
            for mode in ("base", "predict", "long")
        }
    write(out / "scores.json", groups)


def dev(root, out, actor, it, legacy, extra):
    prior = Path((legacy / "latest_check").read_text().strip())
    assert read(prior / "exit") == 0
    bank = root / "data/g1_multi_v2"
    refs = [r for r in read(bank / "manifest.json")["scenes"] if r["split"] == "dev"]
    original = root / "outputs/g1_walk_pilot/g1_walk_official_50hz.npz"
    for seed in range(44, 48) if extra else (None, 43):
        past = None
        if not extra:
            past = read(prior / ("dev.json" if seed is None else "perturbed.json"))
        rows = {}
        for item in [dict(name="original", ref_sha256=it["motion_sha256"]), *refs]:
            name = item["name"]
            if extra and name != "dev_00":
                continue
            path = original if name == "original" else bank / "refs" / (name + ".npz")
            assert sha(path) == item["ref_sha256"]
            with np.load(path) as f:
                data = dict(f)
            events = [x for x in schedule(data)[1] if x["behind"]]
            record = {}
            for mode in ("base", "predict"):
                trial = replay(actor, it, model(root), data, 0, events, mode, True, seed)
                if past:
                    for key in ("result", "contacts", "events"):
                        assert trial[key] == past[name][mode][key], (name, key, mode)
                record[mode] = trial
            record["long"] = planned(actor, it, model(root), data, 0, events, True, seed)
            if not events:
                assert not record["long"]["changes"]
                for key in ("result", "contacts"):
                    assert record["long"][key] == record["base"][key]
            rows[name] = record
            r = record["long"]
            print(
                seed,
                name,
                r["steps"],
                [p["selected"] for p in r["plans"]],
                [x.get("consecutive") for x in r["events"]],
                r["contacts"]["peak_cm"],
                flush=True,
            )
            write(out / ("dev.json" if seed is None else f"seed_{seed}.json"), rows)


def main(root, assets, out, split):
    actor, it = inputs(root, out, split)
    legacy = root / "outputs/g1_v9"
    if split == "train":
        train(root, assets, out, actor, it, legacy)
    else:
        assert split in ("dev", "extra")
        dev(root, out, actor, it, legacy, split == "extra")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
