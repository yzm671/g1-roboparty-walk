"""Pair each late event with exact-state reference restarts at fixed leads."""

from pathlib import Path
import sys
import numpy as np
import torch
from evaluate import read, write, sha, INTERFACE
from v8_audit import model, PROFILE
from v9_support import schedule
from v10_eval import planned
from v10_sequence import data_path


def restart(actor, it, xml, data, nominal):
    tasks = [x for x in schedule(data)[1] if x["behind"]]
    rows = []
    for e, full, index in zip(tasks, nominal["events"], nominal["path"], strict=True):
        if e["start"] < 20:
            continue
        assert full["task"] == e
        for lead in (20, 5):
            first = e["start"] - lead
            trial = planned(actor, it, xml, data, first, [e])
            plan = trial["plans"][0]
            fixed = plan["rows"][index]
            rows.append(
                dict(
                    peak=e["k"],
                    lead=lead,
                    full=full,
                    mode=index,
                    fixed=fixed,
                    alternatives=plan["rows"],
                    begin=plan["begin"],
                    end=plan["end"],
                )
            )
    return rows


def main(root, results):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    teacher = root / "outputs/g1_v6_contact/start_A_1550/policy.pt"
    assert sha(teacher) == PROFILE["teacher_sha256"]
    actor = torch.jit.load(str(teacher), map_location="cpu").eval()
    name = "dev_00"
    path = data_path(root, name)
    manifest = read(root / "data/g1_multi_v2/manifest.json")
    assert sha(model(root)) == manifest["xml_sha256"]
    assert sha(path) == next(r["ref_sha256"] for r in manifest["scenes"] if r["name"] == name)
    with np.load(path) as f:
        data = dict(f)
    nominal = read(results / "sequence.json")[name]["nominal"]
    write(results / "restart.json", restart(actor, read(INTERFACE), model(root), data, nominal))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
