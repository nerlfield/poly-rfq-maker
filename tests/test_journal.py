"""Offline v2 durability drills. All broken files and subprocesses live under tmp_path."""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from poly_rfq.storage import journal
from poly_rfq.storage.journal import (
    Busy,
    Consumer,
    JournalError,
    JournalWriter,
    read,
    recover,
    status,
)
from poly_rfq.storage.journal_archive import archive_closed, retire
from poly_rfq.storage.journal_events import Event, Kind, LegView, Packet, Stamp
from poly_rfq.types import LegMeta
from tests.test_desk_replay import T, _book, _request, _settlement, _trade


def tick(i: int, gen: int = 1):
    return Packet.observation(Stamp("clock", gen, i, T + i, T + i), Kind.CLOCK, now_ns=T + i)


def leg(pid="a"):
    return LegView(
        pid,
        _book(pid, value=0.5000000000000001),
        LegMeta(pid, "condition"),
        1,
        2,
        T - 1,
        0.03333333333333333,
        True,
    )


def request(i=1, **kwargs):
    return Packet.request(
        Stamp("rfq", 1, i, T, T + 1),
        _request(),
        reason="ok",
        admitted=True,
        policy="policy-v1",
        **kwargs,
    )


def write(path: Path, count: int = 6):
    with JournalWriter(path, segment_bytes=1, batch_size=2) as writer:
        for i in range(1, count + 1):
            writer.offer(tick(i))
        assert writer.flush() == count


def test_request_cutoff_and_immutable_precision():
    a = leg()
    missing = LegView("b", None, None, None, None, None, 0, False, "disconnect", "unresolved")
    sibling = leg("sibling")
    packet = request(legs=(a, missing), siblings=(sibling,))
    a.book.best_ask = 0.9
    sibling.metadata.end_ts_ms = 123
    data = Event("cap", 1, packet.stamp, packet.kind, packet.body).data
    assert data["legs"][0]["book"]["best_ask"] != 0.9
    assert data["legs"][0]["book"]["vwap_mid_100"] == 0.5000000000000001
    assert data["siblings"][0]["metadata"]["end_ts_ms"] == 0
    assert data["legs"][1]["missing_book"] == "disconnect"
    assert data["request"]["jump_history_complete"] is False
    assert data["request"]["observed_jump_3m"] == 0.03333333333333333
    for bad in (
        replace(a, book=replace(a.book, observed_ts_ns=T + 1)),
        replace(a, metadata_available_ns=T + 1),
    ):
        with pytest.raises(ValueError, match="Future"):
            request(legs=(bad, missing))
    with pytest.raises(ValueError, match="order"):
        request(legs=(missing, a))
    with pytest.raises(ValueError):
        request(legs=(a, replace(missing, missing_book="")))
    with pytest.raises(ValueError):
        tick(0)
    with pytest.raises(ValueError):
        Packet.observation(a_stamp := tick(1).stamp, Kind.MID, pid="a", version=1, mid=float("nan"))
    assert (
        b"private-value"
        not in Packet.observation(a_stamp, Kind.CONNECTION, api_key="private-value").body
    )


def test_exact_stream_with_dedup_and_full_parquet_roundtrip(tmp_path):
    path = tmp_path / "run"
    tr = _trade()
    st = _settlement()
    messages = [
        Packet.observation(Stamp("market", 1, 1, T - 5, T - 4), Kind.CONNECTION, phase="connected"),
        Packet.observation(
            Stamp("market", 1, 2, T - 3, T - 3), Kind.SUBSCRIPTION, tokens=["a", "b"]
        ),
        Packet.observation(
            Stamp("market", 1, 3, T - 2, T - 2),
            Kind.SNAPSHOT,
            pid="a",
            version=1,
            bids=[[0.41, 22]],
        ),
        Packet.observation(
            Stamp("market", 1, 4, T - 1, T - 1), Kind.DELTA, pid="a", version=2, bids=[[0.42, 10]]
        ),
        Packet.observation(
            Stamp("meta", 1, 1, T - 1, T - 1), Kind.META, pid="a", version=1, kickoff_ms=1234
        ),
        request(legs=(leg(), leg("b"))),
        request(i=2, legs=(leg(), leg("b"))),
        Packet.request(
            Stamp("rfq", 1, 3, T, T + 1),
            _request("other"),
            admitted=False,
            reason="bot",
            policy="p",
        ),
        Packet.observation(Stamp("market", 1, 5, T + 1, T + 1), Kind.GAP, reason="disconnect"),
        Packet.observation(
            Stamp("market", 2, 1, T + 2, T + 2), Kind.MID, pid="a", version=3, mid=0.6
        ),
        Packet.confirmation(Stamp("rfq", 1, 4, tr.recv_ts_ns, tr.recv_ts_ns), tr),
        Packet.confirmation(Stamp("rfq2", 1, 1, tr.recv_ts_ns, tr.recv_ts_ns), tr),
        Packet.confirmation(Stamp("outcome", 1, 1, st.recv_ts_ns, st.recv_ts_ns), st),
    ]
    with JournalWriter(path, segment_bytes=1024, batch_size=2) as w:
        for i, packet in enumerate(messages, 1):
            assert w.offer(packet) == i
    events = list(read(path))
    assert [e.seq for e in events] == list(range(1, len(messages) + 1))
    assert [e.seq for e in events if e.admitted] == [6]
    assert [e.data["original_seq"] for e in events if e.kind == Kind.DUPLICATE] == [6, 11]
    assert events[7].data["reason"] == "bot"
    assert sum(e.kind == Kind.TRADE for e in events) == 1
    assert archive_closed(path) > 1
    assert archive_closed(path) == 0
    assert list(read(path, archive=True)) == events
    assert list(read(path, after=4, through=10, archive=True)) == events[4:10]
    assert recover(path)["discarded_bytes"] == 0


def test_checkpoints_replay_only_unacknowledged_delivery_and_protect_retention(tmp_path):
    path = tmp_path / "run"
    write(path)
    paper = Consumer(path, "paper", "one")
    recorder = Consumer(path, "recorder", "a")
    assert [e.seq for e in paper.poll(2)] == [1, 2]
    with pytest.raises(JournalError):
        paper.poll()
    assert [e.seq for e in recorder.poll(5)] == [1, 2, 3, 4, 5]
    recorder.checkpoint(b"ledger5")
    stale = Consumer(path, "paper", "one")
    assert [e.seq for e in stale.poll(3)] == [1, 2, 3]
    stale.checkpoint(b"ledger3")
    with pytest.raises(JournalError, match="advanced"):
        paper.checkpoint(b"ledger2")
    with pytest.raises(JournalError, match="Profile"):
        Consumer(path, "paper", "changed")
    with pytest.raises(JournalError, match="verified first"):
        retire(path, 1)
    assert archive_closed(path) == 3
    with pytest.raises(JournalError, match="lagging"):
        retire(path, 3)
    retire(path, 1)
    assert not journal._path(path, 1).exists()
    assert list(read(path)) == list(read(path, archive=True))
    resumed = Consumer(path, "paper", "one")
    assert resumed.state == b"ledger3"
    assert [e.seq for e in resumed.poll()] == [4, 5, 6]
    resumed.checkpoint(b"ledger6")
    assert resumed.poll() == [] and status(path)["consumers"] == {"paper": 6, "recorder": 5}
    late = Consumer(path, "late", "a")
    assert [e.seq for e in late.poll(2)] == [1, 2]
    with pytest.raises(FileExistsError):
        JournalWriter(path)


def test_visibility_is_after_disk_sync_and_reader_does_not_block_producer(tmp_path, monkeypatch):
    path = tmp_path / "run"
    reached = threading.Event()
    release = threading.Event()
    original = os.fsync
    with JournalWriter(path, batch_size=1) as w:

        def delay(fd):
            if os.readlink(f"/proc/self/fd/{fd}").endswith(".seg"):
                reached.set()
                assert release.wait(5)
            return original(fd)

        monkeypatch.setattr(os, "fsync", delay)
        try:
            w.offer(tick(1))
            assert reached.wait(5)
            w.offer(tick(2))
            assert status(path)["high"] == 0
            assert list(read(path)) == []
            with pytest.raises(Busy):
                recover(path)
        finally:
            release.set()
        assert w.flush() == 2
        assert [e.seq for e in read(path)] == [1, 2]
        assert archive_closed(path) == 0
    assert archive_closed(path) == 1


@pytest.mark.parametrize("counter,generation", [(1, 1), (3, 1), (2, 0)])
def test_hole_or_regression_blocks_consumer(tmp_path, counter, generation):
    path = tmp_path / "run"
    with pytest.raises(JournalError, match="gap or regression"), JournalWriter(path) as w:
        w.offer(tick(1))
        w.flush()
        w.offer(tick(counter, generation))
    with pytest.raises(JournalError, match="Incomplete"):
        Consumer(path, "desk", "s0")
    assert [e.seq for e in read(path, audit=True)] == [1]
    assert recover(path)["status"] == "incomplete"


@pytest.mark.parametrize("failure", ["short", "checksum", "missing", "hole"])
def test_never_repair_damage_inside_a_committed_chunk(tmp_path, failure):
    path = tmp_path / "run"
    write(path)
    part = journal._path(path, 3)
    if failure == "missing":
        part.unlink()
    elif failure == "hole":
        with journal._db(path) as db:
            db.execute("DELETE FROM chunks WHERE first=3")
    else:
        data = part.read_bytes()
        part.write_bytes(data[:-2] if failure == "short" else data[:-1] + b"!")
    with pytest.raises(JournalError):
        list(read(path))
    with pytest.raises(JournalError):
        recover(path)
    assert status(path, audit=True)["status"] == "incomplete"
    assert status(path, audit=True)["high"] == 6


def test_parquet_loss_prevents_retirement(tmp_path):
    path = tmp_path / "run"
    write(path, 2)
    reader = Consumer(path, "paper", "s0")
    reader.poll()
    reader.checkpoint(b"ok")
    archive_closed(path)
    next((path / "archive").glob("*.parquet")).unlink()
    with pytest.raises(FileNotFoundError):
        retire(path, 1)
    assert journal._path(path, 1).exists() and len(list(read(path))) == 2


def test_queue_full_is_fatal_not_a_dropped_packet(tmp_path, monkeypatch):
    path = tmp_path / "run"
    entered = threading.Event()
    release = threading.Event()
    original = journal._Appender.commit

    def pause(self, batch):
        entered.set()
        assert release.wait(5)
        return original(self, batch)

    monkeypatch.setattr(journal._Appender, "commit", pause)
    writer = JournalWriter(path, capacity=1, batch_size=1)
    try:
        writer.offer(tick(1))
        assert entered.wait(5)
        writer.offer(tick(2))
        with pytest.raises(JournalError, match="overflow"):
            writer.offer(tick(3))
    finally:
        release.set()
        with pytest.raises(JournalError, match="overflow"):
            writer.close()
    with pytest.raises(JournalError):
        list(read(path))
    assert "overflow" in status(path, audit=True)["error"]


def test_enospc_never_acknowledges_a_failed_commit(tmp_path, monkeypatch):
    path = tmp_path / "run"
    with pytest.raises(JournalError, match="disk full"), JournalWriter(path, batch_size=1) as w:
        w.offer(tick(1))
        w.flush()

        def full(fd):
            raise OSError(errno.ENOSPC, "disk full")

        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", full)
            w.offer(tick(2))
            w.flush()
    assert status(path, audit=True)["high"] == 1
    recovered = recover(path)
    assert recovered["discarded_bytes"] > 0 and recovered["status"] == "incomplete"
    assert [e.seq for e in read(path, audit=True)] == [1]


@pytest.mark.parametrize("segment_bytes", [1, 1 << 20])
def test_kill_before_watermark_and_recover_tail(tmp_path, segment_bytes):
    path = tmp_path / "run"
    # Kill a real subprocess after fsync of segment bytes, before publishing SQLite state.
    program = """
import os,signal,sys
from pathlib import Path
from poly_rfq.storage.journal import JournalWriter
from poly_rfq.storage.journal_events import Kind,Stamp,Packet
writer=JournalWriter(Path(sys.argv[1]),batch_size=1,segment_bytes=int(sys.argv[2]))
writer.offer(Packet.observation(Stamp('c',1,1,1,1),Kind.CLOCK))
writer.flush()
original=os.fsync
def crash(fd):
    original(fd)
    if os.readlink(f'/proc/self/fd/{fd}').endswith('.seg'):
        os.kill(os.getpid(), signal.SIGKILL)
os.fsync=crash
writer.offer(Packet.observation(Stamp('c',1,2,2,2),Kind.CLOCK))
writer.flush()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, str(path), str(segment_bytes)],
        cwd=Path(__file__).resolve().parents[1],
        timeout=15,
    )
    assert result.returncode == -signal.SIGKILL
    assert status(path, audit=True)["status"] == "unclean"
    with pytest.raises(JournalError, match="Unclean"):
        list(read(path))
    info = recover(path)
    assert info["discarded_bytes"] > 0 and info["high"] == 1 and info["status"] == "incomplete"
    assert "unknown gap" in info["error"]
    assert recover(path)["discarded_bytes"] == 0
    assert [e.seq for e in read(path, audit=True)] == [1]
    with pytest.raises(JournalError, match="Incomplete"):
        list(read(path))


def test_integrity_failure_blocks_other_consumers_and_unacknowledged_batch(tmp_path):
    path = tmp_path / "run"
    write(path)
    a, b = Consumer(path, "a", "a1"), Consumer(path, "b", "b1")
    a.poll(2)
    journal._path(path, 3).unlink()
    with pytest.raises(JournalError, match="Missing segment"):
        b.poll()
    with pytest.raises(JournalError, match="Incomplete"):
        a.checkpoint(b"new")
    assert status(path, audit=True)["consumers"] == {"a": 0, "b": 0}


def test_byte_limit_fails_closed(tmp_path):
    path = tmp_path / "run"
    with pytest.raises(JournalError, match="overflow"), JournalWriter(path, queue_bytes=2) as w:
        w.offer(tick(1))
    assert status(path, audit=True)["status"] == "incomplete"


def test_no_future_jump_or_calibration_inputs():
    with pytest.raises(ValueError, match="Future jump"):
        request(legs=(replace(leg(), jump_observed_ns=T + 1), leg("b")))
    with pytest.raises(ValueError, match="Future calibration"):
        request(legs=(leg(), leg("b")), calibration={"available_ns": T + 1, "model": "x"})
    packet = request(legs=(leg(), leg("b")), calibration={"available_ns": T, "model": "v1"})
    assert b'"model":"v1"' in packet.body


def test_closed_segment_archive_does_not_include_live_tail(tmp_path):
    path = tmp_path / "run"
    with JournalWriter(path, segment_bytes=1, batch_size=1) as w:
        for i in range(1, 4):
            w.offer(tick(i))
        assert w.flush() == 3
        assert archive_closed(path) == 2
        assert len(list(read(path, through=2, archive=True))) == 2
        with pytest.raises(JournalError, match="verified archive"):
            list(read(path, archive=True))
        assert status(path)["status"] == "open"
        w.offer(tick(4))
        w.flush()
    assert archive_closed(path) == 2
    assert list(read(path, archive=True)) == list(read(path))


def test_independent_subprocess_restarts_against_live_writer(tmp_path):
    path = tmp_path / "run"
    program = """
import sys
from pathlib import Path
from poly_rfq.storage.journal import Consumer
c=Consumer(Path(sys.argv[1]),'external','p1')
rows=c.poll()
previous=c.state.decode() or 'empty'
c.checkpoint(str(rows[-1].seq).encode())
print(previous,rows[0].seq,rows[-1].seq)
"""

    def restart():
        return subprocess.check_output(
            [sys.executable, "-B", "-c", program, str(path)],
            text=True,
            cwd=Path(__file__).resolve().parents[1],
            timeout=15,
        ).strip()

    with JournalWriter(path, batch_size=1) as writer:
        writer.offer(tick(1))
        writer.flush()
        assert restart() == "empty 1 1"
        writer.offer(tick(2))
        writer.offer(tick(3))
        writer.flush()
        assert restart() == "1 2 3"
    assert status(path)["consumers"] == {"external": 3}


def test_corrupt_retired_parquet_is_not_skipped(tmp_path):
    path = tmp_path / "run"
    write(path, 2)
    consumer = Consumer(path, "archive", "one")
    consumer.poll()
    consumer.checkpoint(b"snapshot2")
    archive_closed(path)
    retire(path, 1)
    next((path / "archive").glob("*.parquet")).write_bytes(b"not a parquet file")
    with pytest.raises((JournalError, ValueError, OSError)):
        list(read(path))
    assert status(path, audit=True)["status"] == "incomplete"


def test_shared_archive_groups_keep_per_commit_boundaries(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from poly_rfq.storage import journal_archive

    monkeypatch.setattr(journal_archive, "_GROUP_ROWS", 10)
    path = tmp_path / "run"
    with JournalWriter(path, batch_size=1) as writer:
        for i in range(1, 26):
            writer.offer(tick(i))
    original = list(read(path))
    assert archive_closed(path) == 1
    meta = pq.read_metadata(next((path / "archive").glob("*.parquet")))
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [10, 10, 5]
    assert list(read(path, after=7, through=22, archive=True)) == original[7:22]
    c = Consumer(path, "lagged", "v1")
    assert c.poll(25) == original
    c.checkpoint(b"final")
    retire(path, 1)
    assert list(read(path, after=19, through=23)) == original[19:23]


def test_mixed_plain_and_compressed_blocks_verify_before_delivery(tmp_path):
    path = tmp_path / "run"
    with JournalWriter(path, batch_size=1) as writer:
        writer.offer(tick(1))
        writer.offer(Packet.observation(Stamp("clock", 1, 2, T, T), Kind.CLOCK, detail="a" * 10000))
    segment = journal._path(path, 1)
    content = bytearray(segment.read_bytes())
    assert not content.startswith(journal._MAGIC) and journal._MAGIC in content
    assert len(content) < 1000
    assert len(list(read(path))) == 2
    content[-1] ^= 1
    segment.write_bytes(content)
    c = Consumer(path, "reader", "v1")
    with pytest.raises(JournalError, match="compressed journal block"):
        c.poll(2)
    assert status(path, audit=True)["status"] == "incomplete"


def test_legacy_archive_one_group_per_commit(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from poly_rfq.storage.journal_archive import SCHEMA

    path = tmp_path / "run"
    with JournalWriter(path, batch_size=1) as writer:
        for i in range(1, 6):
            writer.offer(tick(i))
    original = list(read(path))
    archive_closed(path)
    parquet = next((path / "archive").glob("*.parquet"))
    with pq.ParquetWriter(parquet, SCHEMA, compression="zstd") as legacy:
        for event in original:
            legacy.write_table(pa.Table.from_pylist([event.row()], schema=SCHEMA))
    assert list(read(path, after=1, archive=True)) == original[1:]


def test_default_layout_bounds_archive_and_hot_overhead(tmp_path):
    import pyarrow.parquet as pq

    # Many very small commits used to pay for a complete Parquet group per flush.
    # Thresholds are deliberately loose, rather than exact zstd-version-dependent sizes.
    path = tmp_path / "run"
    with JournalWriter(path, batch_size=8) as w:
        for i in range(1, 1025):
            w.offer(
                Packet.observation(
                    Stamp("clob", 1, i, T + i, T + i),
                    Kind.DELTA,
                    pid="repeat",
                    version=i,
                    price=0.49,
                    size=200 + i % 20,
                )
            )
    assert archive_closed(path) == 1
    file = next((path / "archive").glob("*.parquet"))
    assert pq.read_metadata(file).num_row_groups == 1
    plain = sum(len(journal._frame(e)) for e in read(path))
    assert file.stat().st_size < plain // 5
    assert status(path)["hot_bytes"] < plain // 2
    assert list(read(path, archive=True)) == list(read(path))
