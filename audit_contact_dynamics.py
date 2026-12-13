"""Compare paired nominal rollouts with and without the sole ankle solref change."""

from pathlib import Path
import argparse
import xml.etree.ElementTree as ET

import numpy as np
import torch

from audit_contact_mj import ContactTrace, POLICIES, SCENES
from evaluate import INTERFACE, read, sha, simulate, write


def main():
    cli = argparse.ArgumentParser()
    for name in ("root", "run", "capture", "limits", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    it = read(INTERFACE)
    results = read(a.capture / "verified.json")
    limits = read(a.limits / "limits.json")
    field = "estimated" if limits["parameter_source"] == "builder_defaults_xml_inertia" else "newton"
    xml = a.root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(xml) == results["model"]
    tree = ET.parse(xml)
    compiler = tree.find("compiler")
    compiler.set("meshdir", str((xml.parent / compiler.attrib["meshdir"]).resolve()))
    control = a.out / "control.xml"
    variant = a.out / "ankles.xml"
    tree.write(control)
    assert len(limits["joint_settings"]) == 4
    for n, data in limits["joint_settings"].items():
        assert "_ankle_" in n
        joint = tree.find(f".//joint[@name='{n}']")
        assert joint is not None and "solreflimit" not in joint.attrib
        joint.set("solreflimit", " ".join(str(x) for x in data[field]))
    tree.write(variant)
    pairs = {}
    for arm, expected in POLICIES.items():
        path = a.run / arm / "reviews/1550/policy.pt"
        assert sha(path) == expected
        policy = torch.jit.load(str(path), map_location="cpu").eval()
        for clip in SCENES:
            key = arm + "_" + clip
            review = results["rows"][key]
            ref = a.root / "data/g1_multi_v2/refs" / (clip + ".npz")
            assert sha(ref) == review["ref_sha"]
            baseline = simulate(policy, it, control, ref, extended="v5")
            assert baseline == review["result"]
            recorder = ContactTrace(it["act_joint_names"])
            test = simulate(policy, it, variant, ref, extended="v5", observer=recorder)
            rows = recorder.collect()
            np.savez_compressed(a.out / (key + ".npz"), force=rows["force"], speed=rows["speed"])
            pairs[key] = dict(control=baseline, ankles=test, peak_N=float(rows["force"].max()))
            print(key, test["steps"], test["max_slip_cm"], test["endpoint_cm"], flush=True)
    write(a.out / "closed.json", dict(parameter_source=limits["parameter_source"], pairs=pairs))


if __name__ == "__main__":
    main()
