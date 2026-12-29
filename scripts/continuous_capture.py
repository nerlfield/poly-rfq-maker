#!/usr/bin/env python3
"""Read-only, no time limit. One fresh v2 journal per listener lifetime."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

GIB = 1 << 30
BASE = Path(__file__).resolve().parents[1]
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def write(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n")
    tmp.replace(path)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def stop(child, timeout):
    if child is None:
        return None
    if child.poll() is None:
        child.terminate()
    try:
        return child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        return child.wait()


def supervise(repo, home):
    # The journal's own emergency limit is 5 GiB. Leave extra space for a clean
    # seal, a verified final archive pass, and other users of this filesystem.
    if shutil.disk_usage(home).free < 12 * GIB:
        print("Waiting for 12 GiB free to start; no history will be deleted.", flush=True)
        return 1
    if not (repo / ".env.clob").is_file():
        raise RuntimeError("Missing feed credential file")
    subprocess.run(["sha256sum", "--quiet", "--check", "sources.sha256"], cwd=BASE, check=True)
    run = (
        home
        / "runs"
        / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
    )
    run.mkdir(mode=0o700, parents=True)
    (run / "filter-state").symlink_to(home / "filter-state", target_is_directory=True)
    (run / "build").symlink_to(BASE, target_is_directory=True)
    (run / "tmp").mkdir()
    env = dict(os.environ, TMPDIR=str(run / "tmp"), SQLITE_TMPDIR=str(run / "tmp"))
    env.pop("PYTHONPATH", None)
    journal = run / "capture"
    pointer = home / "next-run"
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(run, target_is_directory=True)
    pointer.replace(home / "current")

    def state(message):
        write(run / "state", stamp() + " " + message)
        print(run.name, message, flush=True)

    def start(name, cmd, output=None):
        with (
            (run / (name + ".log")).open("ab") as err,
            (run / (output or (name + ".log"))).open("ab") as out,
        ):
            p = subprocess.Popen(
                [sys.executable, *cmd],
                cwd=BASE,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
            )
        write(run / (name + ".pid"), str(p.pid))
        return p

    listener = worker = None
    reason = "unexpected_exit"
    archive = ["scripts/run_storage_worker.py", "--journal", str(journal)]
    state("starting")
    try:
        listener = start(
            "listener",
            [
                "scripts/run_listener.py",
                "--env",
                str(repo / ".env.clob"),
                "--decision-only",
                "--journal",
                str(journal),
                "--log-level",
                "WARNING",
            ],
        )
        started = last_write = last_report = time.monotonic()
        warned = False
        while not STOP:
            now = time.monotonic()
            if listener.poll() is not None:
                reason = "listener_exited"
                break
            free = shutil.disk_usage(home).free
            if free < 10 * GIB:
                reason = "disk_reserve"
                break
            if free < 20 * GIB and not warned:
                warned = True
                print("Storage warning: below 20 GiB free", flush=True)
            if worker is None:
                if not any(journal.glob("*.seg")):
                    if now - started > 90:
                        reason = "no_commits"
                        break
                    time.sleep(0.25)
                    continue
                state("recording")
            if worker is None or worker.poll() is not None:
                if worker is not None:
                    print("Restarting archive worker; listener continues", flush=True)
                worker = start(
                    "worker", archive + ["--retire-after-seconds", "600"], "worker.jsonl"
                )
            # Progress independently of venue traffic: listener diagnostics every
            # 15s and one worker report after each successful publication pass.
            for path in (journal / "diagnostics").glob("*.jsonl"):
                if time.time() - path.stat().st_mtime < 45:
                    last_write = now
            report = run / "worker.jsonl"
            if report.stat().st_size and time.time() - report.stat().st_mtime < 45:
                last_report = now
            if now - last_write > 120 or now - last_report > 300:
                reason = "stalled_diagnostics" if now - last_write > 120 else "stalled_archive"
                break
            time.sleep(5)
        if STOP:
            reason = "operator_stop"
    finally:
        state("draining " + reason)
        rc = stop(listener, 60)
        stop(worker, 60)
        sealed = False
        if rc == 0 and (journal / "index.sqlite").is_file():
            final = start("drain", archive + ["--once"], "final-archive.json")
            try:
                if final.wait(timeout=150) == 0:
                    m = json.loads((run / "final-archive.json").read_text())
                    sealed = (
                        m["status"] == "sealed"
                        and m["high"] == m["archive_through"] == m["archive_checkpoint"]
                    )
            except subprocess.TimeoutExpired:
                stop(final, 5)
        state(("sealed " if sealed else "incomplete ") + reason)
    return 0 if sealed and reason == "operator_stop" else 1


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    repo = Path(sys.argv[1]).resolve()
    home = repo / "data" / "v2-continuous"
    (home / "filter-state").mkdir(parents=True, exist_ok=True)
    with (home / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(supervise(repo, home))
