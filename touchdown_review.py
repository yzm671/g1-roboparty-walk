"""Frozen signal checks for training clips and post-run development comparisons."""

import numpy as np
import torch

from audit_contact_mj import ContactTrace
from audit_contact_substeps import Substeps
from contact_metrics import high_resolution, stances
from evaluate import INTERFACE, read, sha, simulate
from stance import StanceDistance
from touchdown import EntryStats, paired
from v5 import support_cost


def signal(trace, joints):
    f = torch.from_numpy(trace["force"]).float()
    v = torch.from_numpy(trace["proxy"]).float()
    q = torch.from_numpy(trace["q"]).float()
    h = StanceDistance(1, "cpu")
    audit = EntryStats(1, "cpu", joints)
    base_cost = 0.0
    for i in range(len(f)):
        extra = audit.step(h, f[i : i + 1], v[i : i + 1], q[i : i + 1])
        dist = h.step(f[i : i + 1], v[i : i + 1])
        torch.testing.assert_close(dist[0], torch.from_numpy(trace["ds"][i]))
        base, _ = support_cost(dist, h.path)
        assert torch.equal(paired(base, extra, "entry_A"), base)
        assert torch.isfinite(extra).all() and (extra >= 0).all() and (extra <= 1).all()
        assert torch.all(paired(base, extra, "entry_B") >= base)
        base_cost += base.item()
    return dict(base_cost=base_cost, **audit.summary())


def replay(root, policy, split, expected=None):
    assert split in ("train", "dev")
    bank = root / "data/g1_multi_v2"
    manifest = read(bank / "manifest.json")
    interface = read(INTERFACE)
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(asset) == manifest["xml_sha256"]
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    entries = [r for r in manifest["scenes"] if r["split"] == split]
    if split == "train":
        entries = entries[:3]
    else:
        assert expected["policy_sha256"] == sha(policy) and len(entries) == 4
    result = {}
    for r in entries:
        k = r["name"]
        ref = bank / "refs" / (k + ".npz")
        assert sha(ref) == r["ref_sha256"]
        tap = ContactTrace(interface["act_joint_names"])
        high = Substeps()
        review = simulate(actor, interface, asset, ref, extended="v5", observer=tap, substep_observer=high)
        if expected is not None:
            assert review == expected["results"][k]
        row = dict(result=review)
        result[k] = row
        if not review["success"]:
            continue
        trace = tap.collect()
        f, v = np.asarray(high.rows).transpose(1, 0, 2)
        np.testing.assert_allclose(f[9::10], trace["force"], atol=1e-4, rtol=0)
        np.testing.assert_allclose(v[9::10], trace["speed"], atol=1e-6, rtol=0)
        dense = high_resolution(dict(force=f, speed=v))
        segments = stances(trace["force"], trace["speed"])[0]
        row.update(
            total_cm=sum(t["cm"] for t in segments),
            high_total_cm=dense["total_cm"],
            high_peak_cm=dense["peak_cm"],
            entry40_cm=sum(x["entry40_cm"] for x in dense["rows"]),
            impulse_Ns=dense["impulse_Ns"],
            peak_N=dense["peak_N"],
            signal=signal(trace, interface["act_joint_names"]),
        )
    return result
