"""Offline matched contact measurements for captured 50 Hz, 500 Hz and Newton traces."""

from pathlib import Path
import argparse
import csv
import json

import numpy as np


def segments(x):
    return np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2)


def integral_cm(v, hz=50):
    return float(np.sum(v[1:] + v[:-1]) * 50 / hz)


def high_resolution(high):
    """Diagnostic only. Keep 80 ms first-to-last and the same load threshold."""
    f, v = high["force"], high["speed"]
    assert f.shape == v.shape == (2010, 2) and np.all(v[f < 20] == 0)
    rows = []
    for j in range(2):
        for a, b in segments(f[:, j] >= 20):
            if b - a < 41:
                continue
            x = v[a:b, j]
            rows.append(
                dict(
                    side="LR"[j],
                    first=int(a + 1),
                    last=int(b),
                    cm=integral_cm(x, 500),
                    mean_N=float(f[a:b, j].mean()),
                    peak_N=float(f[a:b, j].max()),
                    entry40_cm=integral_cm(x[:21], 500),
                    exit40_cm=integral_cm(x[-21:], 500),
                    mid_cm=integral_cm(x[20:-20], 500),
                )
            )
    rows.sort(key=lambda r: -r["cm"])
    return dict(**summary(rows), rows=rows, peak_N=float(f.max()), impulse_Ns=(f.sum(axis=0) / 500).tolist())


def stances(force, speed, proxy=None, high=None, loads=None, ds=None):
    """Time windows are 1-based, inclusive in the public record."""
    valid = np.zeros_like(force, dtype=bool)
    distance = np.zeros_like(force, dtype=float)
    rows = []
    for j in range(2):
        for a, b in segments(force[:, j] >= 20):
            if b - a < 5:
                continue
            valid[a:b, j] = True
            v = speed[a:b, j].astype(float)
            f = force[a:b, j]
            inc = v[:-1] + v[1:]
            distance[a + 1 : b, j] = np.cumsum(inc)
            peak = int(v.argmax())
            r = dict(
                side="LR"[j],
                first=int(a + 1),
                last=int(b),
                samples=int(b - a),
                cm=integral_cm(v),
                mean_N=float(f.mean()),
                peak_N=float(f.max()),
                min_N=float(f.min()),
                peak_speed=float(v.max()),
                peak_step=int(a + peak + 1),
                force_at_peak_N=float(f[peak]),
                first4_cm=float(inc[:4].sum()),
                last4_cm=float(inc[-4:].sum()),
                above150_cm=float(inc[(f[1:] + f[:-1]) * 0.5 >= 150].sum()),
            )
            if loads is not None:
                r["heel_at_peak"] = float(loads[a + peak, j, :2].sum() / f[peak])
            if proxy is not None:
                r["proxy_cm"] = integral_cm(proxy[a:b, j].astype(float))
            if ds is not None:
                billed = ds[a:b, j].astype(float) * 100
                assert abs(billed.sum() - r["proxy_cm"]) < 1e-4
                z = np.cumsum(billed)

                def integral(x):
                    return 0.5 * np.clip(x - 1, 0, 1) ** 2 + np.maximum(0, x - 2)

                raw = integral(z) - integral(z - billed)
                r.update(
                    first_charge_cm=float(billed[4]),
                    base_trim_cm=float((billed - 2).clip(min=0).sum()),
                    extra_unclipped_cm=float(raw.sum()),
                    extra_capped_cm=float(np.minimum(raw, 1).sum()),
                )
            if high is not None:
                # MuJoCo post-step frames 1,2,...,201 coincide with substeps 10,20,...,2010.
                f2 = high["force"][(a + 1) * 10 - 1 : b * 10, j]
                v2 = high["speed"][(a + 1) * 10 - 1 : b * 10, j]
                assert len(v2) == 10 * (b - a - 1) + 1 and np.all(v2[f2 < 20] == 0)
                r.update(
                    dense_cm=integral_cm(v2, 500),
                    dense_loaded=float(np.mean(f2 >= 20)),
                    dense_gaps=len(segments(f2 < 20)),
                    dense_peak_N=float(f2.max()),
                    dense_above150_cm=integral_cm(np.where(f2 >= 150, v2, 0), 500),
                    dense_entry40_cm=integral_cm(v2[:21], 500),
                    dense_exit40_cm=integral_cm(v2[-21:], 500),
                )
            rows.append(r)
    return sorted(rows, key=lambda x: -x["cm"]), valid, distance


def summary(rows):
    return dict(
        count=len(rows),
        over_2=sum(r["cm"] > 2 for r in rows),
        total_cm=sum(r["cm"] for r in rows),
        peak_cm=rows[0]["cm"] if rows else None,
        worst=rows[0] if rows else None,
    )


def agreement(a, b):
    both = int((a & b).sum())
    return dict(
        n=a.size,
        both=both,
        only_mj=int((a & ~b).sum()),
        only_newton=int((~a & b).sum()),
        same=int((a == b).sum()),
        agreement=float((a == b).mean()),
        iou=float(both / max(1, (a | b).sum())),
    )


def metrics(m, hi=None, probe=None, native=None):
    f = m["force"]
    assert np.array_equal(f >= 20, m["valid"])
    rows, mask, dist = stances(f, m["speed"], m["proxy"], hi, m["loads"], m["ds"])
    data = dict(
        mj=summary(rows),
        rows=rows,
        peak_N=float(f.max()),
        mean_loaded_N=float(f[f >= 20].mean()),
        loaded_frames=int((f >= 20).sum()),
        stance_frames=int(mask.sum()),
        proxy_max_cm=max(x["proxy_cm"] for x in rows),
        speed_mae=float(abs(m["speed"] - m["proxy"])[f >= 20].mean()),
    )
    series = dict(force=f, speed=m["speed"], path=dist, stance=mask, heel=m["loads"][:, :, :2].sum(-1))
    if hi is not None:
        assert np.max(abs(hi["force"][9::10] - f)) < 1e-4
        offsets = [summary(stances(hi["force"][i::10], hi["speed"][i::10])[0])["peak_cm"] for i in range(10)]
        assert abs(offsets[9] - rows[0]["cm"]) < 1e-5
        data.update(
            phase_sweep_cm=offsets,
            dense_same_windows_cm=sum(x["dense_cm"] for x in rows),
            high=high_resolution(hi),
        )
    if probe is not None:
        nf = probe["force"]
        other, ok, _ = stances(nf, probe["speed"])
        data["matched"] = dict(
            loaded=agreement(f >= 20, nf >= 20),
            stance=agreement(mask, ok),
            force_mae=float(abs(f - nf).mean()),
            matched_peak_N=float(nf.max()),
            errors=probe["state_errors"].max(0).tolist(),
            probe_support=summary(other),
        )
        if "applied" in probe:
            data["matched"]["tau_err_max"] = float(abs(m["tau"] - probe["applied"]).max())
            data["matched"]["tau_mae"] = float(abs(m["tau"] - probe["applied"]).mean())
        series.update(matched=nf, matched_stance=ok)
    if native is not None:
        end = int(np.argmax(native["done"]) + 1) if native["done"].any() else len(native["force"])
        x = native["force"][:end]
        v = native["speed"][:end]
        contacts, valid, ndist = stances(x, v)
        data["native"] = dict(
            steps=end,
            stop=np.flatnonzero(native["stop_terms"][end - 1]).tolist(),
            force_peak=float(x.max()),
            loaded_frames=int((x >= 20).sum()),
            stance_frames=int(valid.sum()),
            support=summary(contacts),
            xy_error_cm=float(100 * np.linalg.norm(native["xy"][end - 1] - native["ref_xy"][end - 1])),
        )
        series.update(native=x, native_speed=np.where(x >= 20, v, 0), native_path=ndist)
    return data, series


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def unpack(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("directory", type=Path)
    folder = arg.parse_args().directory
    mj = folder / "mj/data"
    hi = folder / "hi/data"
    nw = folder / "nw/data"
    output = folder / "results"
    output.mkdir(exist_ok=True)
    report = read(mj / "verified.json")
    newton = (nw / "matched.npz").exists() and (nw / "native.npz").exists()
    if newton:
        probe, free = map(unpack, [nw / "matched.npz", nw / "native.npz"])
        assert np.array_equal(free["keys"], probe["keys"])

    def extract(x, key):
        i = x["keys"].tolist().index(key)
        return {k: a[:, i] for k, a in x.items() if k != "keys"}

    rows, series, records, samples = {}, {}, [], []
    for key, clip in report["rows"].items():
        m = unpack(mj / (key + ".npz"))
        high = unpack(hi / (key + ".npz")) if (hi / "checks.json").exists() else None
        r, s = metrics(
            m, high, extract(probe, key) if newton else None, extract(free, key) if newton else None
        )
        assert abs(r["mj"]["peak_cm"] - clip["result"]["max_slip_cm"]) < 1e-6
        rows[key] = r
        records.extend(dict(case=key, **item) for item in r["rows"])
        series[key] = {k: np.round(a.astype(float), 5).tolist() for k, a in s.items()}
        for i in range(201):
            for j in [0, 1]:
                samples.append(
                    dict(
                        case=key,
                        step=i + 1,
                        seconds=(i + 1) / 50,
                        side="LR"[j],
                        **{k: float(a[i, j]) if i < len(a) else None for k, a in s.items()},
                    )
                )
        print(
            key,
            "stance max/total",
            round(r["mj"]["peak_cm"], 3),
            round(r["mj"]["total_cm"], 3),
            "load",
            r["loaded_frames"],
            "qualified",
            r["stance_frames"],
            flush=True,
        )
    for k, obj in (("metrics", rows), ("curves", series)):
        (output / (k + ".json")).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    for name, arr in (("stances", records), ("foot_frames", samples)):
        with (output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(arr[0].keys()))
            w.writeheader()
            w.writerows(arr)
    if all("high" in row for row in rows.values()):
        dense = [dict(case=k, **d) for k, case in rows.items() for d in case["high"]["rows"]]
        with (output / "dense_stances.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dense[0].keys()))
            w.writeheader()
            w.writerows(dense)


if __name__ == "__main__":
    main()
