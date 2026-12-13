"""Verify the direct Newton dump and its two frozen XML comparisons without trusting nominal estimates."""

from pathlib import Path
import argparse
import numpy as np

from contact_metrics import unpack, stances, agreement
from v4_bank import read, write, digest


def verify(probe, mj):
    cfg = read(probe / "data/constraint_settings.json")
    audit = read(probe / "data/report.json")
    limits = read(probe / "limits/limits.json")
    closed = read(probe / "closed/closed.json")
    review = read(mj / "verified.json")
    source = read(Path(__file__).with_name("v6b.json"))
    assert audit["passed"] and audit["device"] == "cpu" and not audit["events_active"]
    assert audit["source_sha256"] == review["source"] == source["source_sha256"]
    assert audit["teacher_sha256"] == source["teacher_sha256"]
    assert max(audit["max_state_error"]) < 1e-4 and audit["first_action_max_error"] < 1e-4
    assert limits["parameter_source"] == closed["parameter_source"] == "runtime"
    assert limits["all"]["reset_error"]["max_N"] < 0.01
    assert len(limits["joint_settings"]) == 4
    for joint, values in limits["joint_settings"].items():
        (i,) = [i for i, label in enumerate(cfg["labels"]) if label.endswith(joint)]
        np.testing.assert_allclose(cfg["jnt_solref"][i], values["newton"], rtol=0, atol=0)
        np.testing.assert_allclose(values["mj_imp"], values["newton_imp"], atol=1e-5, rtol=0)
        assert np.isfinite(values["newton"]).all()
    assert set(closed["pairs"]) == set(review["rows"]) and len(closed["pairs"]) == 6
    probe_data = unpack(probe / "data/matched.npz")
    free = unpack(probe / "data/native.npz")
    assert np.array_equal(free["keys"], probe_data["keys"])
    assert set(free["keys"].tolist()) == set(closed["pairs"])
    rows = {}
    for i, key in enumerate(free["keys"].tolist()):
        z = unpack(mj / (key + ".npz"))
        ctrl = closed["pairs"][key]["control"]
        changed = closed["pairs"][key]["ankles"]
        assert ctrl == review["rows"][key]["result"] and ctrl["success"] and changed["success"]
        assert ctrl["steps"] == changed["steps"] == 201
        assert not free["done"][:-1, i].any() and free["done"][-1, i]
        assert np.flatnonzero(free["stop_terms"][-1, i]).tolist() == [
            audit["termination_terms"].index("clip_end")
        ]
        f = z["force"]
        nf = probe_data["force"][:, i]
        actual = free["force"][:, i]
        assert f.shape == nf.shape == actual.shape == (201, 2)
        tau = float(abs(z["tau"] - probe_data["applied"][:, i]).max())
        assert tau < 0.001
        match = agreement(f >= 20, nf >= 20)
        mask = stances(f, z["speed"])[1]
        ok = stances(nf, probe_data["speed"][:, i])[1]
        assert match["same"] == 402 and np.array_equal(mask, ok)
        rows[key] = dict(
            tau_error=tau,
            match=match,
            stance_frames=int(mask.sum()),
            native_match=agreement(f >= 20, actual >= 20),
            native_peak_cm=stances(actual, free["speed"][:, i])[0][0]["cm"],
            control=ctrl,
            modified=changed,
        )
    return dict(
        passed=True,
        commit=(probe / "commit").read_text().strip(),
        rows=rows,
        settings=limits["joint_settings"],
        forces=limits["all"],
        hashes={
            f: digest(probe / f)
            for f in (
                "data/constraint_settings.json",
                "data/report.json",
                "data/matched.npz",
                "data/native.npz",
                "limits/limits.json",
                "closed/closed.json",
            )
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("probe", "mj", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    result = verify(a.probe, a.mj)
    write(a.out, result)
    print("Newton direct probe passed", result["forces"], flush=True)
