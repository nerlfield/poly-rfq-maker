#!/usr/bin/env python3
"""One paper-only desk per capture. No feed clients or credential files here."""

import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def location(repo: Path):
    run = (repo / "data/v2-continuous/current").resolve(strict=True)
    if run.parent != (repo / "data/v2-continuous/runs").resolve():
        raise ValueError("Unrecognized source")
    return run, repo / "data/experiments" / (run.name + "-s0-h60")


def main(repo: Path, build: Path):
    os.umask(0o077)
    subprocess.run(["sha256sum", "--quiet", "--check", "sources.sha256"], cwd=build, check=True)
    while True:
        run, dst = location(repo)
        if (run / "state").read_text().strip().endswith(" recording") and shutil.disk_usage(
            dst.parent
        ).free > 10 * 2**30:
            break
        time.sleep(5)
    dst.mkdir(mode=0o700, exist_ok=True)
    if (dst / "manifest.json").exists() and not (dst / "paper.sqlite").exists():
        raise ValueError("Missing ledger; refusing to reset")
    # The desk also locks at startup. Never compete with an existing writer.
    with (dst / "paper.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.pop("PYTHONPATH", None)
    os.chdir(build)
    print(f"Starting simulated S0-H60 on {run.name}; independent ledger per capture", flush=True)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-B",
            "scripts/run_paper_desk.py",
            "--journal",
            str(run / "capture"),
            "--data-dir",
            str(dst),
        ],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
