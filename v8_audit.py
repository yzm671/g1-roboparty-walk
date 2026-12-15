"""Independent CPU replay of exact reference starts and fixed-start motion."""

import numpy as np
import torch
from evaluate import INTERFACE, read, sha
from v7_event import reference_spacing, crossings
from v7_crossing import measure, rollout
from v8 import LEADS, events
from v6b_run import PROFILE


def model(root):
    return root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"


def bank_data(assets):
    bank = assets / "B_bank"
    assert sha(bank / "train.npz") == PROFILE["train_sha256"]
    names = [s["name"] for s in read(bank / "manifest.json")["scenes"] if s["split"] == "train"]
    assert len(names) == 65
    with np.load(bank / "train.npz") as f:
        data = dict(f)
    ref = reference_spacing(data).reshape(65, 201, 2)
    table = events(ref)
    assert len(table) == 13
    return names, data, ref, table


def summary(rows):
    def count(k):
        return sum(int(r.get(k, False)) for r in rows)

    return dict(
        total=len(rows),
        complete=count("complete"),
        order=count("order"),
        sustained=sum(r.get("consecutive", 0) >= 5 for r in rows),
        deep=count("deep"),
        terminated=sum(bool(r["ended_by"]) for r in rows),
    )


def restart(root, assets, actor):
    it = read(INTERFACE)
    names, data, ref, table = bank_data(assets)
    results = {str(n * 20): [] for n in LEADS}
    for i, a, b, k, sign in table:
        e = next(r for r in crossings(ref[i]) if r["k"] == k)
        assert (a, b, sign) == (e["start"], e["end"], np.sign(e["x"]))
        clip = {
            key: (x[i * 201 : (i + 1) * 201] if x.ndim and len(x) == 201 * 65 else x)
            for key, x in data.items()
        }
        for lead in LEADS:
            first = a - lead
            assert first >= 0 and ref[i, first, 1] >= 0
            actual, termination = rollout(clip, actor, it, model(root), first)
            row = measure(e, actual, first)
            results[str(20 * lead)].append(
                dict(clip=names[i], reference=e, first=first, ended_by=termination, **row)
            )
    return dict(events=table, results=results, summary={k: summary(v) for k, v in results.items()})


def baseline(root, assets, teacher):
    torch.set_num_threads(1)
    assert sha(teacher) == PROFILE["teacher_sha256"] and not torch.cuda.is_available()
    actor = torch.jit.load(str(teacher), map_location="cpu").eval()
    report = restart(root, assets, actor)
    for ms, expected in [("100", [11, 9, 2]), ("400", [3, 1, 0])]:
        row = report["summary"][ms]
        assert [row[k] for k in ("order", "sustained", "deep")] == expected, row
    report.update(teacher_sha=sha(teacher), xml_sha=sha(model(root)), train_sha=PROFILE["train_sha256"])
    return report
