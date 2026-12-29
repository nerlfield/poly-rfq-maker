"""Offline tests for the two-hour paper watch. No live state or services required."""
import json
import os
from types import SimpleNamespace

import pytest

from scripts import paper_watch as watch


END = 29_970_000
NOW = (END + 1) * 60 * watch.NS


def sample(i, ws=0):
    return dict(updated_ns=(i + 1) * 60 * watch.NS, capture_id='abc', ledger='pass',
                previous_minute_utc=watch.minute(i * 60), alerts=[],
                forward_minute={'UNHEALTHY_LEG_WS': ws, 'QUOTED': 100 - ws},
                feed=dict(requests=i, clob_frames=i, rfq_reconnects=0, clob_reconnects=0),
                committed=i, archive_through=i, through_seq=i)


def test_recovered_spike_counted_once():
    rows = [sample(i) for i in range(END - 120, END)]
    rows.insert(4, sample(END - 116, 95))  # superseded, same minute
    rows[5] = sample(END - 116, 88)
    c, incidents = watch.review_history(rows, 'abc', NOW, END)
    assert (c['minutes'], c['decisions'], c['ws_rejects']) == (120, 12000, 88)
    assert c['worst']['pct'] == 88
    assert incidents == ['high_ws_rejections']


def test_no_splicing_or_silent_data_loss():
    rows = [sample(i) for i in range(END - 120, END)]
    rows[20]['capture_id'] = 'other'
    c, issues = watch.review_history(rows, 'abc', NOW, END)
    assert c['minutes'] == 119
    assert set(issues) >= {'capture_changed', 'incomplete_minute_history', 'monitor_gap'}


def put(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row) + '\n')


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, 'services', lambda: {'capture.service': 'active'})
    monkeypatch.setattr(watch.shutil, 'disk_usage', lambda p: SimpleNamespace(free=40 * 2**30))
    run = tmp_path / 'v2-continuous/current'
    worker = run / 'worker.jsonl'
    put(worker, dict(capture_id='abc', status='open'))
    os.utime(worker, ns=(NOW, NOW))
    (run / 'state').write_text('recording')
    out = tmp_path / 'phase6'
    put(out / 'health.json', sample(END))
    (out / 'health.jsonl').write_text(''.join(json.dumps(sample(i)) + '\n'
                                            for i in range(END - 120, END)) + '{')
    for name in watch.DESKS:
        control = name == 'control'
        desk = tmp_path / 'experiments/current-s0-h60' if control else tmp_path / 'sizing-v1' / name / 'current'
        audit = out / 'current' if control else tmp_path / 'sizing-audits-v1' / name / 'current'
        strategy = 's0-h60' if control else 's0-h60-' + name
        put(desk / 'status.json', dict(updated_ns=NOW, status='running', mode='forward',
            last_sequence=77, lag_seconds=0, counts=dict(received=10, quoted=1, executed=0),
            open_positions=0, realized_pnl=0, capture_id='abc', strategy=strategy))
        put(audit / 'parity.json', dict(status='pass', cutoff_ns=NOW, capture_id='abc',
            through_seq=75, strategy=strategy, rust=dict(status='pass', through_seq=75)))
    return tmp_path


def test_healthy_including_partial_append(data):
    r = watch.review(data, NOW)
    assert not r['alerts'] and not r['incidents']
    assert len(r['desks']) == 4 and r['coverage']['minutes'] == 120


def test_stopped_desk_and_failed_proof(data, monkeypatch):
    monkeypatch.setattr(watch, 'services', lambda: {'sizing@cap10.service': 'inactive'})
    path = data / 'sizing-v1/cap10/current/status.json'
    put(path, dict(json.loads(path.read_text()), updated_ns=NOW - 90 * watch.NS))
    proof = data / 'sizing-audits-v1/cap10g25/current/parity.json'
    put(proof, dict(json.loads(proof.read_text()), rust={'status': 'failed'}))
    r = watch.review(data, NOW)
    assert set(r['alerts']) >= {'cap10:stale', 'cap10g25:replay_failed', 'sizing@cap10.service:inactive'}
    out = data / 'paper-watch'
    watch.publish(out, r)
    assert 'cap10:stale' in (out / 'alerts.log').read_text()
    assert json.loads((out / 'latest.json').read_text()) == r


def test_missing_recorder_is_not_green(data):
    (data / 'v2-continuous/current/worker.jsonl').unlink()
    assert 'capture_unavailable' in watch.review(data, NOW)['alerts']
