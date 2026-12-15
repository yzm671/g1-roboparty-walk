"""Frozen dev_00 swing-leg intervention. Never installed in training or evaluation."""

from pathlib import Path
import sys
import numpy as np
import torch

from audit_contact_substeps import Substeps
from evaluate import simulate, INTERFACE, read, sha, write
from v7_reference import worst


def probe(policy, ref, xml):
    it = read(INTERFACE)
    assert it["act_joint_names"] == it["obs_joint_names"]
    joint = it["act_joint_names"]
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    out = {}
    for label, side, parts in [
        ("unmodified", "left", []),
        ("left_yaw", "left", ["hip_yaw"]),
        ("left_knee", "left", ["knee"]),
        ("left_both", "left", ["hip_yaw", "knee"]),
        ("opposite_side", "right", ["hip_yaw", "knee"]),
    ]:
        idx = [joint.index(side + "_" + p + "_joint") for p in parts]
        k = 0

        def action(o):
            nonlocal k
            a = actor(o).clone()
            if 123 <= k < 125 and idx:
                # Set PD position targets to measured position for these two cycles only.
                q = o[:, 64:93] + torch.tensor(it["default_q"])
                hold = (q - torch.tensor(it["action_offset"])) / torch.tensor(it["action_scale"])
                a[:, idx] = hold[:, idx]
            k += 1
            return a

        rec = Substeps()
        row = simulate(action, it, xml, ref, "v5", substep_observer=rec)
        f, v = np.array(rec.rows).transpose(1, 0, 2)
        assert row["success"] and len(v) == 2010
        if not idx:
            original = f, v
        else:
            np.testing.assert_array_equal(f[:1230], original[0][:1230])
            np.testing.assert_array_equal(v[:1230], original[1][:1230])
        assert f[1249, 0] < 20
        start = int(np.flatnonzero(f[1250:, 0] >= 20)[0] + 1250)
        assert np.all(f[start : start + 21, 0] >= 20)
        x = v[1250:1290, 0].reshape(4, 10)
        y = v[1259:1300:10, 0]
        assert np.all(f[1259:1300:10, 0] >= 20)
        legacy = float((y[1:] + y[:-1]).sum())
        out[label] = dict(
            result=row,
            start_ms=2 * (start + 1),
            arrival_m_s=float(v[start, 0]),
            contact40_cm=float(0.1 * (v[start + 1 : start + 21, 0] + v[start : start + 20, 0]).sum()),
            peak500=worst(f, v, 1, 0),
            first_qualified_cm=legacy,
            base_capped_cm=min(legacy, 2.0),
            fixed80_dense_cm=float(x.sum() * 0.2),
            fixed80_four_cm=float(
                (0.25 * (x[:, 1] + x[:, 2] + x[:, 6] + x[:, 7]) + 0.5 * (x[:, 4] + x[:, 9])).sum()
            ),
        )
        print(label, start, out[label]["contact40_cm"], out[label]["peak500"]["cm"], flush=True)
    return out


if __name__ == "__main__":
    root, prior, file = map(Path, sys.argv[1:])
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    policy = prior / "B/reviews/1600/policy.pt"
    baseline = read(policy.parent / "results.json")
    assert sha(policy) == baseline["policy_sha256"]
    data = root / "data/g1_multi_v2"
    plan = read(data / "manifest.json")
    ref = data / "refs/dev_00.npz"
    xml = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(xml) == plan["xml_sha256"]
    assert sha(ref) == next(s["ref_sha256"] for s in plan["scenes"] if s["name"] == "dev_00")
    trials = probe(policy, ref, xml)
    assert trials["unmodified"]["result"] == baseline["results"]["dev_00"]
    write(file, dict(policy=sha(policy), reference=sha(ref), asset=sha(xml), trials=trials))
