"""Verify the frozen A1550 policy, event clocks and the real Newton training path."""

import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from v4_bank import read, write
from v6b_run import frozen, make_command, verified, HERE

CPU = ["smoke", "A", 128, 6, 4]


def run(root, base, parent, assets, dest):
    files = frozen(root, base, parent, assets)

    def smoke():
        cmd = make_command(root, dest, assets, files, "cpu", CPU) + ["--crossing"]
        write(dest / "command.json", cmd)
        print("Starting CPU Newton", CPU, flush=True)
        with (dest / "smoke.log").open("w") as log:
            subprocess.run(cmd, cwd=dest, check=True, stdout=log, stderr=subprocess.STDOUT)
        return verified(dest, assets, files, "cpu", CPU)

    def tests():
        with (dest / "tests.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-v"],
                cwd=HERE,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        training = pool.submit(smoke)
        checks = pool.submit(tests)
        from v8_audit import baseline

        report = baseline(root, assets, files[1])
        write(dest / "baseline.json", report)
        print("A1550 restart", report["summary"], flush=True)
        checks.result()
        result = training.result()
    c = result["crossing"]
    assert c["events"] == report["events"] and c["steps"] == 144 and not c["invalid"]
    assert result["source_sha256"] == read(HERE / "v6b.json")["source_sha256"]
    write(dest / "smoke_summary.json", result)
    print("Passed CPU", c, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
