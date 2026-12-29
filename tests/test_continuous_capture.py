"""Exercise supervisor boundaries without credentials, live sockets or systemd."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import continuous_capture as service


def test_low_space_no_session(tmp_path, monkeypatch):
    monkeypatch.setattr(
        service.shutil, "disk_usage", lambda _: SimpleNamespace(free=11 * service.GIB)
    )
    assert service.supervise(tmp_path, tmp_path) == 1
    assert not (tmp_path / "current").exists()


@pytest.mark.parametrize(
    "scenario", ["lost_worker", "low_disk", "lagged_checkpoint", "listener_exit"]
)
def test_supervision(tmp_path, monkeypatch, scenario):
    (tmp_path / ".env.clob").touch()
    (tmp_path / "filter-state").mkdir()
    monkeypatch.setattr(service, "STOP", False)
    monkeypatch.setattr(service.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(
        service.shutil, "disk_usage", lambda _: SimpleNamespace(free=free * service.GIB)
    )
    free = 25
    calls = []

    class Child:
        def __init__(self, cmd, **kwargs):
            self.pid = len(calls) + 1
            self.rc = None
            if "--decision-only" in cmd:
                calls.append("listener")
                root = Path(cmd[cmd.index("--journal") + 1])
                root.mkdir()
                (root / "1.seg").touch()
                (root / "index.sqlite").touch()
                if scenario == "listener_exit":
                    self.rc = 2
            elif "--once" in cmd:
                calls.append("drain")
                report = {
                    "status": "sealed",
                    "high": 42,
                    "archive_through": 42,
                    "archive_checkpoint": 40 if scenario == "lagged_checkpoint" else 42,
                }
                kwargs["stdout"].write(json.dumps(report).encode())
                self.rc = 0
            else:
                assert "--retire-after-seconds" in cmd and "600" in cmd
                calls.append("worker")
                if scenario == "lost_worker" and calls.count("worker") == 1:
                    self.rc = 1

        def poll(self):
            return self.rc

        def terminate(self):
            self.rc = 0

        def wait(self, timeout):
            return self.rc

    def advance(_):
        nonlocal free
        if scenario == "low_disk":
            free = 9
        elif scenario != "lost_worker" or calls.count("worker") == 2:
            service.request_stop()

    monkeypatch.setattr(service.time, "sleep", advance)
    monkeypatch.setattr(service.subprocess, "Popen", Child)
    assert service.supervise(tmp_path, tmp_path) == int(scenario != "lost_worker")
    assert calls.count("listener") == 1
    assert calls.count("worker") == {"lost_worker": 2, "listener_exit": 0}.get(scenario, 1)
    state = (tmp_path / "current/state").read_text()
    assert ("incomplete" in state) == (scenario in ("listener_exit", "lagged_checkpoint"))
