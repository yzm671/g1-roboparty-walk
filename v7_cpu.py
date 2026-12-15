"""Check the sensor estimator, native transition parity and one isolated CPU continuation."""

import sys
import subprocess
from pathlib import Path
import numpy as np
from v6b_run import frozen, make_command, verified, HERE
from v4_bank import read, write, digest

CPU = ["smoke", "A", 80, 6, 4]


def estimator(d):
    # 5 and 15 ms fall halfway between two 500 Hz samples. This is a
    # resampling test, not a second simulation or a Newton measurement.
    result = {}
    for name, record in read(d / "replay.json").items():
        if "physical" not in record:
            continue
        with np.load(d / (name + ".npz")) as data:
            f, v = data["force"], data["speed"]
        assert f.shape == v.shape == (2010, 2) and np.isfinite(f).all() and np.isfinite(v).all()
        assert (v[f < 20] == 0).all()
        x = v.reshape(-1, 10, 2)
        reference = x.sum(1) * 0.002
        end = x[:, 9] * 0.020
        four = (0.5 * (x[:, 1] + x[:, 2] + x[:, 6] + x[:, 7]) + x[:, 4] + x[:, 9]) * 0.005

        def error(y):
            return float(abs(y - reference).sum() * 100)

        result[name] = dict(single_cm=error(end), four_cm=error(four))
    assert len(result) == 8 and all(r["four_cm"] < r["single_cm"] for r in result.values())
    return result


def run(root, base, parent, assets, dest, audit):
    files = frozen(root, base, parent, assets)

    def launch(stage, flag):
        cmd = make_command(root, dest, assets, files, "cpu", stage) + [flag]
        print("CPU", stage, flag, flush=True)
        work = dest / ("runtime_" + stage[0])
        work.mkdir()
        with (dest / (stage[0] + ".log")).open("w") as log:
            subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)

    # Independent seeds and processes for the folded and unfolded transitions.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as pool:
        native = pool.submit(launch, ["native", "A", 80, 6, 4], "--native-probe")
        smoke = pool.submit(launch, CPU, "--physics-slip")
        with (dest / "tests.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-v"],
                cwd=HERE,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        write(dest / "estimator.json", estimator(audit))
        native.result()
        smoke.result()
    probe = read(dest / "native/report.json")
    report = verified(dest, assets, files, "cpu", CPU)
    assert probe["native_probe"] and probe["folded_before"] == report["folded_before"]
    assert report["physics_slip"]["physics_hz"] == 200
    parity = {}
    with np.load(dest / "native/transition.npz") as a, np.load(dest / "smoke/transition.npz") as b:
        for key in ("q", "dq", "pos", "phase", "done"):
            diff = float(abs(a[key].astype(float) - b[key]).max())
            parity[key] = diff
    write(dest / "parity.json", parity)
    assert max(parity.values()) < 1e-5, parity
    assert digest(files[0]) == report["source_sha256"]
    write(dest / "smoke_summary.json", report)
    print("Passed", parity, report["physics_slip"], flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
