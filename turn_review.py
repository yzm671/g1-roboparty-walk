"""Frozen turn diagnostics for V4. The tracked event is a peak along a reference-defined axis."""

from pathlib import Path
import statistics

import numpy as np
import torch

from evaluate import INTERFACE, read, sha, simulate


def turn_lag(target, actual, centers):
    # Use a single projection for both trajectories, independent of the policy's heading.
    a, b = centers
    before = target[a + 5] - target[a - 5]
    after = target[b + 5] - target[b - 5]
    axis = before / np.linalg.norm(before) - after / np.linalg.norm(after)
    axis /= np.linalg.norm(axis)
    left = max(0, a - 10)
    right = min(len(target) - 1, b + 25)

    def peak(points, start, end):
        return start + int(np.argmax(points[start : end + 1] @ axis))

    reference = peak(target, a - 5, b + 5)
    assert left < reference < right
    record = dict(reference_step=reference, actual_step=None, lag_s=None, search=[left, right])
    if len(actual) <= right:
        return record
    event = peak(actual, left, right)
    if left < event < right:
        record.update(actual_step=event, lag_s=(event - reference) / 50)
    return record


def turn_summary(rows):
    def average(field, absolute=False):
        if not all(x["success"] and x[field] is not None for x in rows.values()):
            return None
        return statistics.fmean(abs(x[field]) if absolute else x[field] for x in rows.values())

    return dict(
        total=len(rows),
        complete=sum(x["success"] for x in rows.values()),
        passed=sum(x["pass"] for x in rows.values()),
        measured=sum(x["lag_s"] is not None for x in rows.values()),
        mean_abs_lag_s=average("lag_s", True),
        endpoint_cm=average("endpoint_cm"),
        slip_cm=average("max_slip_cm"),
    )


def review_turns(root, policy, manifest, *, split="turn_dev", extended="preview"):
    spec = read(manifest)
    assert spec["split"] == split and spec["clips"]
    directory = root / "data" / spec["directory"]
    assert directory.parent == root / "data" and directory.name.startswith("g1_candidate_")
    model = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    assert sha(model) == read(root / "data/g1_multi_v2/manifest.json")["xml_sha256"]
    interface = read(INTERFACE)
    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    rows = {}
    for row in spec["clips"]:
        name = row["name"]
        assert name not in rows and Path(name).name == name
        path = directory / "refs" / (name + ".npz")
        assert sha(path) == row["ref_sha256"]
        with np.load(path, allow_pickle=False) as clip:
            target = clip["body_pos_w"][:, clip["body_names"].tolist().index("pelvis"), :2].astype(float)
        actual = [target[0].copy()]

        def record(model, data, *args):
            actual.append(data.qpos[:2].copy())

        result = simulate(actor, interface, model, path, extended=extended, seed=None, observer=record)
        assert len(actual) == result["steps"] + 1
        event = turn_lag(target, np.asarray(actual), row["reversal_centers"])
        rows[name] = dict(**result, **event)
    return dict(
        policy_sha256=sha(policy),
        manifest_sha256=sha(manifest),
        split=split,
        results=rows,
        summary=turn_summary(rows),
    )
