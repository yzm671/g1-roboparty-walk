"""Build an isolated G1 bank. Recompute all derived features after changing a pose."""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from contact_metrics import segments
from quality import metrics
from v4_bank import FIXED, digest, read, write
from v6b_run import V5, PROFILE
from v8_audit import model, bank_data
from v9_support import schedule
from v14_repair import Repair, reflect
from v14_windows import disjoint, split, turns, WINDOWS

EXTRA = ("train_extra_02", "train_extra_12", "train_extra_16", "train_extra_18", "train_extra_19")
MIRROR = (
    "train_07",
    "train_11",
    "train_42",
    "train_extra_01",
    "train_extra_04",
    "train_extra_06",
    "train_extra_02",
    "train_extra_18",
)


def converter(root, bank):
    spec = mj.MjSpec.from_file(str(model(root).with_suffix(".urdf")))
    spec.compiler.fusestatic = False
    spec.compiler.meshdir = "."
    spec.body("pelvis").add_freejoint(name="floating_base")
    m = spec.compile()
    joints = bank["joint_names"].tolist()
    bodies = bank["body_names"].tolist()
    assert [m.body(i).name for i in range(1, m.nbody)] == bodies and len(bodies) == 40
    assert [m.joint(i).name for i in range(1, m.njnt)] == joints and len(joints) == 29
    path = root / "repo/robolab/scripts/tools/hhtools/convert_motion.py"
    loader = importlib.util.spec_from_file_location("conv", path)
    conv = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(conv)

    def convert(q, names):
        arr = q.copy()
        arr[:, 3:7] = q[:, [4, 5, 6, 3]]
        return {k: np.asarray(v) for k, v in conv.convert_motion(m, joints, bodies, arr, names, 50.0).items()}

    return convert


def sole(x):
    ids = [x["body_names"].tolist().index(s + "_ankle_roll_link") for s in ("left", "right")]
    rot = Rotation.from_quat(x["body_quat_w"][:, ids].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
    pts = np.array([[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]])
    xyz = x["body_pos_w"][:, ids, None, :] + np.einsum("tfij,kj->tfki", rot, pts)
    xyz[..., 2] -= 0.005
    return xyz


def transfers(xyz):
    """Kinematic proxy only. A low toe or heel must also be slow at the floor."""
    v = np.linalg.norm(np.diff(xyz[..., :2], axis=0), axis=-1) * 50
    low = np.maximum(xyz[:-1, ..., 2], xyz[1:, ..., 2]) < 0.008
    support = (low & (v < 0.2)).any(2)
    spans = sorted(
        (int(a), int(b), s)
        for s in (0, 1)
        for a, b in segments(support[:, s] & ~support[:, 1 - s])
        if b - a >= 5
    )
    return [
        [j, s, t]
        for (_, b, s), (j, _, t) in zip(spans, spans[1:])
        if s != t and j - b <= 20 and np.all(support[b:j].any(1))
    ]


def coverage(x):
    events = schedule(x)[1]
    return dict(
        crossing=[[int(e["k"]), int(e["swing"]), bool(e["behind"])] for e in events],
        turns=turns(x["body_pos_w"][:, 0, :2].astype(float)),
        transfer=transfers(sole(x)),
    )


def total(rows):
    return dict(
        clips=len(rows),
        chained_turns=sum(len(r["turns"]) >= 2 for r in rows),
        crossing=[sum(e[1] == s for r in rows for e in r["crossing"]) for s in (0, 1)],
        rear=[sum(e[1] == s and e[2] for r in rows for e in r["crossing"]) for s in (0, 1)],
        transfer=[sum(e[1] == s for r in rows for e in r["transfer"]) for s in (0, 1)],
    )


def window(bank, i):
    return {k: v if k in FIXED else v[i * 201 : (i + 1) * 201] for k, v in bank.items()}


def additions(root, mine, occupied):
    pool = root / "outputs/g1_v3_review"
    probe = read(pool / "probe.json")["results"]
    current = read(mine / "mine.json")
    eligible = [
        (read(pool / "candidates.json")["directory"], name, probe[name]["ref_sha256"]) for name in EXTRA
    ]
    assert [s["name"] for s in current["entries"]] == [w[0] for w in WINDOWS]
    for row in current["entries"]:
        # The first take requires over 130 mm sole displacement to resolve a deep hip contact.
        if row["name"] != "train_chain_00" and row["split"] == "train" and len(row["centers"]) >= 2:
            eligible.append((current["directory"], row["name"], row["sha256"]))
    for directory, name, checksum in eligible:
        path = root / "data" / directory / "refs" / (name + ".npz")
        assert path.parents[1].parent == root / "data" and digest(path) == checksum
        row = read(path.with_suffix(".json"))
        assert row["name"] == name and row["ik_warmup_frames"] == 60 and row["end"] == row["start"] + 120
        disjoint(row, occupied)
        assert any(
            s.get("split") == "train" and s["source"] == row["source"] and s.get("sha256") == row["sha256"]
            for s in occupied
        )
        occupied.append(row)
        with np.load(path) as f:
            yield dict(**row, split="train", ref_sha256=checksum), dict(f)


def build(root, dest, assets, mine):
    src = assets / "B_bank"
    for path, key in (
        (src / "manifest.json", "bank_b"),
        (assets / "turn_dev.json", "turn_dev"),
        (assets / "blind.json", "blind"),
    ):
        assert digest(path) == V5[key]
    parent = read(src / "manifest.json")
    assert parent["xml_sha256"] == digest(model(root))
    assert parent["urdf_sha256"] == digest(model(root).with_suffix(".urdf"))
    train, protected = split(assets)
    names, old, *_ = bank_data(assets)
    convert = converter(root, old)
    m = mj.MjModel.from_xml_path(str(model(root)))
    report = {}
    clips = {}
    rows = {}
    folder = dest / "refs"
    folder.mkdir()

    def process(row, x, mirror=False):
        name = row["name"]
        assert name not in rows
        r = Repair(m, x)
        q = reflect(r.q, r.names) if mirror else r.q
        out, before = r.repair(q)
        y = convert(out, r.names) if before["pairs"] or mirror else x
        # Recover the source support height after pelvis articulation. No XY translation.
        dz = sole(x)[..., 2].min((1, 2)) - sole(y)[..., 2].min((1, 2))
        if np.max(abs(dz)) > 1e-6:
            assert np.max(abs(dz)) < 0.005, (name, np.max(abs(dz)))
            out[:, 2] += dz
            y = convert(out, r.names)
        dense = Repair(m, y)
        residual = dense.audit(dense.q, 10)
        if residual["pairs"]:
            out = dense.project_arms(dense.q.copy(), 10)
            y = convert(out, r.names)
        for k in FIXED:
            np.testing.assert_array_equal(y[k], old[k])
        for k in y.keys() - FIXED:
            assert y[k].shape == (201, *old[k].shape[1:]) and y[k].dtype == old[k].dtype
            assert np.isfinite(y[k]).all()
        np.testing.assert_allclose(np.linalg.norm(y["body_quat_w"], axis=2), 1.0, atol=1e-5)
        check = Repair(m, y)
        np.testing.assert_allclose(check.q[:, :2], q[:, :2], atol=1e-6)
        err = float(np.maximum(check.lo - check.q[:, 7:], check.q[:, 7:] - check.hi).max())
        assert err < 1e-5
        after = check.audit(check.q, 10) if residual["pairs"] else residual
        assert not after["pairs"], (name, after)
        xyz = sole(y)
        z = xyz[..., 2].min((1, 2))
        prior = sole(x)
        if mirror:
            prior = prior[:, ::-1][:, :, [1, 0, 3, 2]] * [1, -1, 1]
        drift = np.linalg.norm(prior - xyz, axis=3)
        planted = prior[..., 2] < 0.008
        path = folder / (name + ".npz")
        np.savez_compressed(path, **y)
        score = metrics(path)
        stats = dict(
            prior=before,
            residual_500hz=residual,
            after=after,
            quality=score,
            before_events=coverage(x),
            events=coverage(y),
            ground_mm=[1000 * float(z.min()), 1000 * float(z.max())],
            limit_error_rad=max(0, err),
            planted_shift_mm=1000 * float(drift[planted].max()),
            peak_shift_mm=1000 * float(drift.max()),
            joint_change_rad=float(abs(out[:, 7:] - q[:, 7:]).max()),
        )
        report[name] = stats
        print(
            name,
            before["frames"],
            np.round(
                [
                    *stats["ground_mm"],
                    stats["planted_shift_mm"],
                    stats["joint_change_rad"],
                    score["peak_joint_v"],
                ],
                4,
            ),
            flush=True,
        )
        clips[name] = y
        rows[name] = dict(row, input_sha256=row["ref_sha256"], ref_sha256=digest(path))

    for i, row in enumerate(train):
        assert row["name"] == names[i]
        process(row, window(old, i))
    for row, x in additions(root, mine, train + protected):
        process(row, x)
    for name in MIRROR:
        process(dict(rows[name], name="mirror_" + name, mirror_of=name), clips[name], True)
    original = total([report[n]["before_events"] for n in names])
    current = total([r["events"] for r in report.values()])
    write(dest / "audit.json", report)
    print(original, current, flush=True)
    for name, r in report.items():
        q = r["quality"]
        assert q["support_v50"] <= 0.12 and q["high_slip_frac"] <= 0.2 and q["peak_joint_v"] <= 20, (name, q)
        assert r["ground_mm"][0] >= -0.01 and r["ground_mm"][1] <= 4.01 and r["planted_shift_mm"] <= 5, (
            name,
            r,
        )
        assert r["joint_change_rad"] < 0.40, (name, r)
    for k in ("crossing", "rear", "transfer"):
        assert all(b > a for a, b in zip(original[k], current[k]))
    assert current["chained_turns"] >= original["chained_turns"] + 2
    bank = dest / "bank"
    bank.mkdir()
    np.savez_compressed(
        bank / "train.npz",
        **{k: v if k in FIXED else np.concatenate([x[k] for x in clips.values()]) for k, v in old.items()},
    )
    with np.load(bank / "train.npz") as f:
        final = dict(f)
    for i, x in enumerate(clips.values()):
        for k, v in window(final, i).items():
            np.testing.assert_array_equal(v, x[k])
    manifest = dict(
        parent,
        scenes=[s for s in parent["scenes"] if s["split"] != "train"] + list(rows.values()),
        train_count=len(rows),
        train_sha256=digest(bank / "train.npz"),
        parent_manifest_sha256=V5["bank_b"],
        parent_train_sha256=PROFILE["train_sha256"],
        version="v14",
        audit_sha256=digest(dest / "audit.json"),
    )
    write(bank / "manifest.json", manifest)
    collisions = [report[n]["prior"] for n in names]
    write(
        dest / "build.json",
        dict(
            passed=True,
            original=original,
            expanded=current,
            source_affected=sum(bool(c["pairs"]) for c in collisions),
            source_frames=sum(c["frames"] for c in collisions),
            source_max_mm=max(p["max_mm"] for c in collisions for p in c["pairs"].values()),
            checked_poses=len(rows) * 201,
            checked_interpolated=len(rows) * 1800,
            audit_hz=500,
            final_collisions=0,
            manifest_sha256=digest(bank / "manifest.json"),
            train_sha256=manifest["train_sha256"],
        ),
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
