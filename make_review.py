"""Build a standalone offline review for the archived G1 V3 run. Python standard library."""

import argparse
import base64
import json
from pathlib import Path

# The annotations in the template are specific to these four frozen TorchScript policies.
POLICIES = {
    "600": "ac701cd4c7a9d691db2b7bc9e7f7087b6d92d595705492a7ab6604063b86d0da",
    "700": "9e637be5d40586fb62f0c42154e52ce8257e4e3a4f851d0986baf6423d54c224",
    "1300": "d774f0d7ea2154923e7cd140b8bf0e005c6943443b49d6c092c59731906bbfff",
    "1600": "14182a4330eda6b0dc24250cf80214d31527248534f7de03d014480ded8c2953",
}


def shortlist(folder, expected):
    pool = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
    probe = json.loads((folder / "probe.json").read_text(encoding="utf-8"))
    assert probe["policy_sha256"] == expected
    assert {s["name"] for s in pool["clips"] if s["passed"]} == set(probe["results"])
    rows = []
    selected = []
    for motion in pool["clips"]:
        if not motion["passed"]:
            continue
        name = motion["name"]
        q = probe["results"][name]
        # Filter by the reference motion alone. The policy's outcome is for display only.
        take = q["reversal_delta_v"] > pool["train_max"]
        data = dict(
            name=name,
            source=motion["source"] + ".bvh",
            start=motion["start"],
            end=motion["start"] + 120,
            source_sha256=q["source_sha256"],
            ref_sha256=q["ref_sha256"],
            reversal_delta_v=q["reversal_delta_v"],
            reversal_angle_deg=q["reversal_angle_deg"],
        )
        if take:
            selected.append(data)
        rows.append(
            dict(
                **data,
                include=take,
                delta_v=motion["delta_v"],
                steps=q["steps"],
                endpoint_cm=q["endpoint_cm"],
                max_slip_cm=q["max_slip_cm"],
                passed=q["pass"],
            )
        )
    assert len(rows) == 16 and len(selected) == 5 and sum(i["steps"] == 201 for i in rows) == 15
    assert not any(i["passed"] for i in rows)
    manifest = dict(
        purpose="training_candidates_only",
        applied=False,
        directory=pool["directory"],
        warmup_frames=60,
        source_fps=30,
        ref_fps=50,
        filter=dict(
            min_speed_m_s=0.25,
            min_angle_deg=90,
            avg_seconds=0.2,
            center_spacing_seconds=0.4,
            delta_v_strictly_above_m_s=pool["train_max"],
        ),
        clips=selected,
    )
    (folder / "shortlist.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return sorted(rows, key=lambda x: -x["reversal_delta_v"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    root = parser.parse_args().work
    metrics = root / "metrics" if (root / "metrics").is_dir() else root / "frames"
    video = root / "G1-walk-comparison.mp4"
    if not video.is_file():
        video = root / "replay" / video.name
    diag = json.loads((metrics / "diagnostics.json").read_text(encoding="utf-8"))
    curves = json.loads((metrics / "details.json").read_text(encoding="utf-8"))["curves"]
    assert diag["hz"] == 50 and diag["seed"] is None
    assert {i: p["sha256"] for i, p in diag["policies"].items()} == POLICIES
    for i, policy in diag["policies"].items():
        results = policy["results"]
        assert len(results) == 16 and sum(r["archive_match"] is True for r in results.values()) == (
            16 if i in ("600", "1300") else 5
        )
        for clip in curves:
            assert all(len(x) == results[clip]["steps"] for x in curves[clip][i].values())
    assert len(curves["test_02"]["1300"]["dz"]) == 160
    assert round(curves["test_02"]["1300"]["dz"][-1], 2) == -25.63
    assert round(curves["holdout_01"]["1300"]["xy"][-1], 2) == 81.29
    candidates = shortlist(metrics if (metrics / "candidates.json").exists() else root, POLICIES["1300"])
    data = json.dumps(
        dict(curves=curves, policies=diag["policies"], candidates=candidates),
        allow_nan=False,
        separators=(",", ":"),
    )
    doc = Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")
    assert doc.count("__MOVIE__") == doc.count("__DATA__") == 1
    doc = doc.replace("__DATA__", data.replace("<", r"\u003c")).replace(
        "__MOVIE__", base64.b64encode(video.read_bytes()).decode("ascii")
    )
    dest = root / "G1-review.html"
    dest.write_text(doc, encoding="utf-8")
    print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
