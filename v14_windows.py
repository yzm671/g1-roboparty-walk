"""Mine unused training windows only. No policy outcomes enter this selection."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from contact_metrics import segments
from v4_bank import digest, distinct, read, write

WINDOWS = [
    ("train_chain_00", "walk2_subject1", 5380),
    ("train_chain_01", "walk4_subject1", 1810),
    ("train_chain_02", "walk2_subject1", 3734),
    ("train_chain_03", "walk3_subject2", 6862),
]


def turns(p):
    """Detect two non-overlapping changes of travel direction in a single take."""
    v = (p[10:] - p[:-10]) / 0.2
    a, b = v[:-20], v[20:]
    dv = np.linalg.norm(a - b, axis=1)
    ok = (
        (np.linalg.norm(a, axis=1) >= 0.25)
        & (np.linalg.norm(b, axis=1) >= 0.25)
        & ((a * b).sum(1) <= 0)
        & (dv >= 0.6)
    )
    peaks = [int(i + np.argmax(dv[i:j])) for i, j in segments(ok)]
    result = []
    for k in sorted(peaks, key=lambda j: -dv[j]):
        if all(abs(k - other) >= 30 for other in result):
            result.append(k)
    return [k + 15 for k in sorted(result)]


def split(assets):
    rows = read(assets / "B_bank/manifest.json")["scenes"]
    train = [s for s in rows if s["split"] == "train"]
    protected = [s for s in rows if s["split"] != "train"]
    for f in ("turn_dev", "blind"):
        protected += read(assets / (f + ".json"))["clips"]
    assert len(train) == 65 and len(protected) >= 8
    return train, protected


def disjoint(row, occupied):
    # Two performers in a training take can contribute distinct actions.
    # For evaluation takes exclude all simultaneous performers, including warmup.
    distinct(row, [x for x in occupied if x.get("split") != "train" or x["source"] == row["source"]])


def prepare(root, dest, assets):
    train, protected = split(assets)
    occupied = train + protected
    for name, src, start in WINDOWS:
        row = dict(name=name, source=src + ".bvh", start=start)
        disjoint(row, occupied)
        check = digest(Path(os.environ["LAFAN_DIR"]) / row["source"])
        assert any(s["source"] == row["source"] and s.get("sha256") == check for s in train)
        occupied.append(row)
    work = Path(tempfile.mkdtemp(prefix="g1_candidate_v14_", dir=root / "data"))
    (work / "refs").mkdir()
    for name in ("ik.py", "quality.py", "prepare.py"):
        shutil.copyfile(Path(__file__).with_name(name), work / name)
    write(work / "scenes.json", WINDOWS)
    env = dict(os.environ, MULTI_DATA=str(work), CUDA_VISIBLE_DEVICES="")
    subprocess.run([env["GMR_PYTHON"], "-IB", work / "ik.py"], env=env, check=True)
    subprocess.run([sys.executable, "-B", work / "prepare.py", "--screen-only"], env=env, check=True)
    entries = []
    for row in read(work / "quality.json"):
        path = work / "refs" / (row["name"] + ".npz")
        with np.load(path) as z:
            centers = turns(z["body_pos_w"][:, 0, :2].astype(float))
        entries.append(dict(**row, centers=centers, sha256=digest(path)))
        print(entries[-1], flush=True)
    write(dest / "mine.json", dict(directory=work.name, entries=entries))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
