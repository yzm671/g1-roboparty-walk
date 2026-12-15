"""Frozen-policy crossover, timing and contact diagnostics. No PPO or simulator changes."""

from pathlib import Path
from io import BytesIO
import sys
import numpy as np
import mujoco as mj
import torch

from audit_contact_substeps import Substeps
from contact_metrics import high_resolution, segments, integral_cm, stances
from evaluate import INTERFACE, read, simulate, sha, write


def local_spacing(left, right, yaw):
    # Positive x means left ankle is forward, negative y means the ankles crossed.
    dx, dy = (left[..., :2] - right[..., :2]).T
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * dx + s * dy, c * dy - s * dx], axis=-1)


def reference_spacing(data):
    names = data["body_names"].tolist()
    left, right = [names.index(s + "_ankle_roll_link") for s in ("left", "right")]
    p = data["body_pos_w"].astype(float)
    x, y, z, w = data["body_quat_w"][:, names.index("pelvis")].astype(float).T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return local_spacing(p[:, left], p[:, right], yaw)


def actual_spacing(m, d, feet):
    a = d.xmat[m.body("pelvis").id]
    return local_spacing(d.xpos[feet[0]], d.xpos[feet[1]], np.arctan2(a[3], a[0]))


def crossings(ref):
    rows = []
    for a, b in segments(ref[:, 1] < 0):
        k = int(a + ref[a:b, 1].argmin())
        rows.append(dict(start=int(a), end=int(b - 1), k=k, x=float(ref[k, 0]), y=float(ref[k, 1])))
    return rows


def compare_steps(ref, actual):
    # Frame 0 is the reference initialization. The last post-step frame repeats frame 200.
    measured = np.vstack([ref[:1], actual])[: len(ref)]
    rows = []
    for row in crossings(ref):
        a, b, k = row["start"], row["end"] + 1, row["k"]
        sample = measured[a:b]
        if not len(sample):
            rows.append(dict(**row, observed=False))
            continue
        near = measured[max(a - 5, 0) : b + 5]
        rows.append(
            dict(
                **row,
                observed=len(measured) >= b,
                xy_at_peak=measured[k].tolist() if len(measured) > k else None,
                min_y=float(sample[:, 1].min()),
                min_y_pad100=float(near[:, 1].min()),
                correct_order_pad100=bool(((near[:, 1] < 0) & (near[:, 0] * row["x"] > 0)).any()),
            )
        )
    return dict(episodes=rows, actual_min_y=float(measured[1:, 1].min()))


def attribution(m, d, floor, feet, side):
    # Resolve the same pressure centroid as evaluate.contacts, not the ankle origin.
    load = 0.0
    point = np.zeros(3)
    for j, c in enumerate(d.contact):
        if floor not in c.geom:
            continue
        other = [g for g in c.geom if g != floor][0]
        if m.geom_bodyid[other] != feet[side]:
            continue
        force = np.zeros(6)
        mj.mj_contactForce(m, d, j, force)
        point += c.pos * abs(force[0])
        load += abs(force[0])
    point /= load
    jac = np.empty((3, m.nv))
    mj.mj_jac(m, d, jac, None, point, feet[side])
    parts = jac * d.qvel
    v = parts.sum(1)
    direction = v[:2] / max(1.0e-12, np.linalg.norm(v[:2]))
    xy = direction @ parts[:2]
    names = [m.joint(int(m.dof_jntid[i])).name for i in range(6, m.nv)]
    return dict(
        point=point.tolist(),
        velocity=v.tolist(),
        speed=float(np.linalg.norm(v[:2])),
        projected_m_s=dict(base=float(xy[:6].sum()), **dict(zip(names, xy[6:].tolist(), strict=True))),
        dq=dict(zip(names, d.qvel[6:].tolist(), strict=True)),
    )


class Trace(Substeps):
    def __init__(self):
        super().__init__()
        self.spacing = []
        self.starts = {}
        self.touch = []
        self.q = []

    def __call__(self, m, d, floor, feet):
        super().__call__(m, d, floor, feet)
        a = self.copy
        self.q.append(np.r_[a.qpos, a.qvel, a.ctrl])
        self.spacing.append(actual_spacing(m, a, feet))
        i = len(self.rows) - 1
        if i < 1499:
            return
        for c in a.contact:
            if floor not in c.geom:
                self.touch.append(i)
                break
        if self.rows[i][0][0] >= 20 and self.rows[i - 1][0][0] < 20:
            event = attribution(m, a, floor, feet, 0)
            assert abs(event["speed"] - self.rows[i][1][0]) < 1e-7
            self.starts[i] = event


def event_metrics(f, v, trace):
    dense = high_resolution(dict(force=f, speed=v))
    coarse = stances(f[9::10], v[9::10])[0]
    events = []
    for row in dense["rows"]:
        if row["side"] != "L" or not 1801 <= row["first"] <= 1900:
            continue
        start, stop = row["first"] - 1, row["last"] - 1
        first = (start // 10 + 1) * 10 - 1
        end = ((stop + 1) // 10) * 10 - 1
        part = integral_cm(v[start : first + 1, 0], 500)
        events.append(
            dict(
                **row,
                start_ms=2 * (start + 1),
                end_ms=2 * (stop + 1),
                arrival=trace.starts[start],
                missed_before_grid_cm=part,
                grid_cm=integral_cm(v[first : end + 1 : 10, 0]) if end - first >= 40 else None,
                toe_off_ms=int(2 * (np.flatnonzero(f[:start, 0] >= 20)[-1] + 1)),
            )
        )
    # Compare a fixed interval too, so shortening a contact cannot hide a peak.
    window = v[1750:1950]
    return dict(
        peak_cm=dense["peak_cm"],
        total_cm=dense["total_cm"],
        main=dense["rows"][0],
        peak50=coarse[0],
        left_events=events,
        both_feet_3500_3900_cm=float(window.sum() * 0.2),
        self_contact_samples_3500_3900=sum(1750 <= i < 1950 for i in trace.touch),
        right_periods_ms=[
            [int(2 * a + 2), int(2 * b)] for a, b in segments(f[:, 1] >= 20) if b > 1750 and a < 1900
        ],
        high=dense["rows"],
    )


def run_trial(nets, it, asset, ref, label, donor=None, start=0, end=0, cols=None, seed=None, baseline=None):
    k = 0
    actions = []

    def act(x):
        nonlocal k
        u = nets[label](x).clone()
        if start <= k < end:
            if donor == "hold":
                q = x[:, 64:93] + torch.tensor(it["default_q"])
                alt = (q - torch.tensor(it["action_offset"])) / torch.tensor(it["action_scale"])
            else:
                alt = nets[donor](x)
            if cols is None:
                u = alt
            else:
                u[:, cols] = alt[:, cols]
        actions.append(u[0].numpy().copy())
        k += 1
        return u

    tap = Trace()
    result = simulate(act, it, asset, ref, "v5", seed=seed, substep_observer=tap)
    f, v = np.array(tap.rows).transpose(1, 0, 2)
    a = dict(
        force=f, speed=v, spacing=np.array(tap.spacing), states=np.array(tap.q), actions=np.array(actions)
    )
    if baseline is not None:
        for key, z in a.items():
            n = start if key == "actions" else 10 * start
            np.testing.assert_array_equal(z[:n], baseline[key][:n])
    with np.load(ref) as data:
        tracking = compare_steps(reference_spacing(data), a["spacing"][9::10])
    row = dict(
        policy=label,
        donor=donor,
        first=start,
        exclusive_end=end,
        columns=cols,
        result=result,
        tracking=tracking,
    )
    if result["success"]:
        row.update(event_metrics(f, v, tap))
    return row, a


def survey(bank, asset, it, nets, out):
    manifest = read(bank / "manifest.json")
    names = [r["name"] for r in manifest["scenes"] if r["split"] == "train"]
    assert (
        len(names) == 65
        and sha(bank / "train.npz")
        == manifest["train_sha256"]
        == read(INTERFACE.with_name("v6b.json"))["train_sha256"]
    )
    with np.load(bank / "train.npz") as data:
        all_clips = dict(data)
    results = {}
    for j, name in enumerate(names):
        sample = {
            k: (v[j * 201 : (j + 1) * 201] if v.ndim and len(v) == 201 * 65 else v)
            for k, v in all_clips.items()
        }
        ref = reference_spacing(sample)
        windows = crossings(ref)
        # Include either lead leg. Threshold is for describing training coverage only.
        if ref[:, 1].min() > -0.1:
            continue
        f = BytesIO()
        np.savez(f, **sample)
        trials = {}
        for label in ("A1550", "V7_1575"):
            obs = []

            def observe(m, d, floor, feet, forces, speeds):
                obs.append(actual_spacing(m, d, feet))

            f.seek(0)
            r = simulate(nets[label], it, asset, f, "v5", observer=observe)
            trials[label] = dict(result=r, tracking=compare_steps(ref, obs))
        results[name] = dict(reference=windows, trials=trials)
        print(
            name,
            [(n, x["result"]["steps"], round(x["tracking"]["actual_min_y"], 3)) for n, x in trials.items()],
            flush=True,
        )
    write(out / "coverage.json", dict(size=len(names), selected=results))


def study(root, run, assets, out):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available() and read(run / "final_status") == read(run / "exit_code") == 0
    summary = run / "final/summary.json"
    assert sha(summary) == "e3fb18e363119364970219dd3af2db41ace774a47031df843be6d64e3529914e"
    rows = read(summary)["rows"]
    nets = {}
    for label, r in rows.items():
        path = Path(r["policy"])
        assert path.resolve().is_relative_to(root.resolve()) and sha(path) == r["sha256"]
        nets[label] = torch.jit.load(str(path), map_location="cpu").eval()
    it = read(INTERFACE)
    assert it["obs_joint_names"] == it["act_joint_names"]
    assert [it["act_joint_names"][j] for j in (2, 3, 8, 9)] == [
        s + "_" + j + "_joint" for s in ("left", "right") for j in ("hip_yaw", "knee")
    ]
    data = root / "data/g1_multi_v2"
    ref = data / "refs/dev_00.npz"
    asset = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    m = read(data / "manifest.json")
    assert sha(asset) == m["xml_sha256"] and sha(ref) == next(
        x["ref_sha256"] for x in m["scenes"] if x["name"] == "dev_00"
    )
    write(
        out / "sources.json",
        dict(
            policies={k: v["sha256"] for k, v in rows.items()},
            xml=sha(asset),
            ref=sha(ref),
            summary=sha(summary),
        ),
    )
    baselines = {}
    results = {}

    def record(name, label, *args, seed=None):
        row, z = run_trial(
            nets, it, asset, ref, label, *args, seed=seed, baseline=baselines.get((label, seed))
        )
        if not args:
            baselines[label, seed] = z
            np.savez_compressed(out / (name + ".npz"), **z)
            old = read(run / "final" / (label + ("_500hz.json" if seed is None else "_perturbed.json")))
            if seed is None:
                assert row["result"] == old["dev_00"]["result"]
                assert abs(row["peak_cm"] - rows[label]["peaks"]["dev_00"]) < 1.0e-6
            else:
                assert row["result"] == old["results"]["dev_00"]
        print(name, row["result"]["steps"], row.get("peak_cm"), row.get("both_feet_3500_3900_cm"), flush=True)
        results[name] = row
        write(out / "events.json", results)

    v, a, c = "V7_1575", "A1550", "control1575"
    for name in (v, a, c):
        record(name, name)
    for donor in (a, c):
        for start, end in [(165, 201), (180, 201), (176, 180), (184, 187)]:
            record(f"{donor}_{start}_{end}", v, donor, start, end)
    for start in (174, 175, 177, 178, 180):
        record(f"offset_{start}", v, a, start, start + 4)
    for group, cols in [("legs", list(range(12))), ("upper", list(range(12, 29)))]:
        record(group, v, a, 176, 180, cols)
    for name, cols in [
        ("roll", [1]),
        ("yaw", [2]),
        ("knee", [3]),
        ("both", [2, 3]),
        ("opposite", [8, 9]),
        ("triple", [1, 2, 3]),
        ("right_triple", [7, 8, 9]),
    ]:
        record("hold_" + name, v, "hold", 184, 186, cols)
    record("reverse", a, v, 176, 180)
    record("perturbed", v, seed=43)
    record("perturbed_swap", v, a, 176, 180, seed=43)
    record("perturbed_hold", v, "hold", 184, 186, [1, 2, 3], seed=43)
    survey(assets / "B_bank", asset, it, nets, out)


if __name__ == "__main__":
    study(*map(Path, sys.argv[1:]))
