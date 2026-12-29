#!/usr/bin/env python3
"""Read-only S0-H60 service/coverage review. No trading, restarts or live DB scans."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import syslog
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESKS = ('control', 'cap10', 'cap10g10', 'cap10g25')
NS = 10**9
WINDOW = 120


def minute(ts):
    return datetime.fromtimestamp(ts, UTC).strftime('%Y-%m-%dT%H:%MZ')


def coverage(samples, end_minute):
    """Use the most recent sample for each *completed* forward minute, once."""
    start = minute((end_minute - WINDOW) * 60)
    stop = minute(end_minute * 60)
    rows = {}
    for row in samples:
        label = row.get('previous_minute_utc', '')
        if start <= label < stop and 'forward_minute' in row:
            rows[label] = row['forward_minute']
    total = Counter()
    worst = None
    high = silent = 0
    for label, counts in sorted(rows.items()):
        total.update(counts)
        n = sum(counts.values())
        if n < 100:
            continue
        pct = 100 * counts.get('UNHEALTHY_LEG_WS', 0) / n
        high += pct >= 10
        silent += counts.get('QUOTED', 0) == 0
        if worst is None or pct > worst['pct']:
            worst = dict(at=label, pct=pct, decisions=n)
    if worst:
        worst['pct'] = round(worst['pct'], 2)
    return dict(start=start, end_exclusive=stop, minutes=len(rows), decisions=sum(total.values()),
                quotes=total['QUOTED'], ws_rejects=total['UNHEALTHY_LEG_WS'], stale=total['STALE_LEG'],
                ws_pct=round(100 * total['UNHEALTHY_LEG_WS'] / max(1, sum(total.values())), 2),
                high_ws_minutes=high, no_quote_minutes=silent, worst=worst)


def recent_lines(path, limit=4 * 1024 * 1024):
    """Bound reads even for multi-day sessions. Ignore an unfinished append."""
    with path.open('rb') as f:
        offset = max(0, os.fstat(f.fileno()).st_size - limit)
        if offset:
            f.seek(offset - 1)
            f.readline()
        for line in f:
            if line.endswith(b'\n'):
                yield json.loads(line)


def desk_check(data, session, cid, name, now):
    base = name == 'control'
    ledger = data / 'experiments' / (session + '-s0-h60') if base else data / 'sizing-v1' / name / session
    audit = (data / 'phase6' if base else data / 'sizing-audits-v1' / name) / session
    expected = 's0-h60' if base else 's0-h60-' + name
    alerts = []
    result = {}
    try:
        s = json.loads((ledger / 'status.json').read_bytes())
        age = (now - s['updated_ns']) / NS
        result.update(mode=s['mode'], age_s=round(age, 1), seq=s['last_sequence'],
                      lag_s=round(s['lag_seconds'], 2), received=s['counts']['received'],
                      quotes=s['counts']['quoted'], fills=s['counts']['executed'],
                      open=s['open_positions'], realized_incl_catchup=round(s['realized_pnl'], 2))
        if s['capture_id'] != cid or s.get('strategy', 's0-h60') != expected:
            alerts.append('wrong_session_or_strategy')
        if s['status'] not in ('running', 'waiting') or s['mode'] != 'forward':
            alerts.append('not_forward')
        if not -3 <= age <= 30 or not -3 <= age + s['lag_seconds'] <= 30:
            alerts.append('stale')
    except (OSError, KeyError, TypeError, ValueError):
        alerts.append('status_unavailable')
    try:
        proof = json.loads((audit / 'parity.json').read_bytes())
        seq = proof['through_seq']
        rust = proof['rust']
        age = (now - proof['cutoff_ns']) / NS
        valid = (proof['capture_id'] == cid and proof.get('strategy', 's0-h60') == expected
                 and proof['status'] == rust['status'] == 'pass'
                 and 0 < seq == rust['through_seq'] and seq <= result.get('seq', 0))
        result.update(parity='pass' if valid else 'failed', cutoff=minute(proof['cutoff_ns']/NS),
                      verified_seq=seq, cutoff_age_min=round(age / 60, 1))
        if not valid:
            alerts.append('replay_failed')
        # Sizing timers wait 60-68 min *after completion* before running again.
        if not -3 <= age <= (90 if base else 150) * 60:
            alerts.append('replay_stale')
    except (OSError, KeyError, TypeError, ValueError):
        alerts.append('replay_unverified')
    result['alerts'] = alerts
    return result


def services():
    units = ['capture.service', 'monitor.service', 'paper.service', 'reconcile.timer']
    user_units = [f'sizing@{s}.service' for s in DESKS[1:]] + [f'sizing-audit@{s}.timer' for s in DESKS[1:]]
    states = {}
    for user, names in [(False, units), (True, user_units)]:
        args = ['/usr/bin/systemctl'] + (['--user'] if user else [])
        env = dict(os.environ, XDG_RUNTIME_DIR=f'/run/user/{os.getuid()}')
        try:
            proc = subprocess.run(args + ['is-active'] + ['poly-rfq-' + n for n in names],
                                  timeout=5, capture_output=True, text=True, env=env)
            lines = proc.stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            lines = []
        if len(lines) != len(names):
            lines = ['unknown'] * len(names)
        states.update(zip(names, lines, strict=True))
    return states


def review_history(samples, cid, now, end_minute):
    """Keep historical coverage problems separate from the most recent health verdict."""
    start = (end_minute - WINDOW) * 60 * NS
    rows = [s for s in samples if s['updated_ns'] >= start]
    same = [s for s in rows if s.get('capture_id') == cid and s.get('ledger') == 'pass']
    c = coverage(same, end_minute)
    issues = []
    if c['minutes'] < WINDOW:
        issues.append('incomplete_minute_history')
    if any(s.get('capture_id') not in (None, cid) for s in rows):
        issues.append('capture_changed')
    if c['high_ws_minutes']:
        issues.append('high_ws_rejections')
    if c['no_quote_minutes']:
        issues.append('no_forward_quotes')
    if not c['decisions']:
        issues.append('no_forward_decisions')
    if not same:
        return c, issues + ['no_monitor_samples']
    times = [start] + [r['updated_ns'] for r in same] + [now]
    c['max_sample_gap_s'] = round(max(b - a for a, b in zip(times, times[1:])) / NS, 1)
    if c['max_sample_gap_s'] > 90:
        issues.append('monitor_gap')
    c['sample_alert_counts'] = dict(Counter(k for r in rows for k in r.get('alerts', [])))
    issues.extend(k for k in c['sample_alert_counts'] if k != 'feed_reconnect')
    first, last = same[0], same[-1]
    for key in ('rfq_reconnects', 'clob_reconnects', 'requests', 'clob_frames'):
        c[key] = last['feed'][key] - first['feed'][key]
        if c[key] < 0:
            issues.append('feed_counter_reset')
    if c['rfq_reconnects']:
        issues.append('rfq_reconnect')
    if c['clob_reconnects'] >= 5:
        issues.append('market_reconnect_burst')
    for k in ('committed', 'archive_through', 'through_seq'):
        if last[k] <= first[k]:
            issues.append(k + '_stalled')
    for k in ('requests', 'clob_frames'):
        if c[k] <= 0:
            issues.append(k + '_stalled')
    return c, sorted(set(issues))


def review(data, now):
    """One short read-only pass. A lost data source must never look like a clean check."""
    alerts = []
    states = services()
    alerts.extend(f'{name}:{state}' for name, state in states.items() if state != 'active')
    free = round(shutil.disk_usage(data).free / 2**30, 2)
    if free < 30:
        alerts.append('disk_below_30GiB' if free >= 20 else 'disk_below_paper_reserve')
    report = dict(updated_ns=now, checked_utc=minute(now / NS), free_gib=free,
                  services=states, alerts=alerts, incidents=[], desks={})
    path = data / 'v2-continuous/current'
    try:
        run = path.resolve(strict=True)
        report['session'] = run.name
        if (run / 'state').read_text().split()[-1:] != ['recording']:
            alerts.append('capture_not_recording')
        worker = run / 'worker.jsonl'
        last = list(recent_lines(worker, 32768))[-1]
        cid = report['capture_id'] = last['capture_id']
        if last['status'] != 'open' or not -3 <= (now - worker.stat().st_mtime_ns) / NS <= 60:
            alerts.append('recorder_worker_stale_or_closed')
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        alerts.append('capture_unavailable')
        return report
    for name in DESKS:
        desk = report['desks'][name] = desk_check(data, run.name, cid, name, now)
        alerts.extend(f'{name}:{a}' for a in desk['alerts'])
    base = data / 'phase6'
    try:
        h = json.loads((base / 'health.json').read_bytes())
        if not -3 <= (now - h['updated_ns']) / NS <= 90:
            alerts.append('monitor_stale')
        if h.get('capture_id') != cid or h.get('ledger') != 'pass':
            alerts.append('monitor_unverified')
        else:
            report['latest_minute'] = h['previous_minute_utc']
            report['latest_ws_rejects'] = h['forward_minute'].get('UNHEALTHY_LEG_WS', 0)
            report['latest_decisions'] = sum(h['forward_minute'].values())
            alerts.extend(h['alerts'])
    except (OSError, KeyError, TypeError, ValueError):
        alerts.append('monitor_unavailable')
    try:
        # One minute of publication grace. A fixed boundary keeps runs contiguous.
        end = now // NS // 60 - 1
        report['coverage'], report['incidents'] = review_history(
            recent_lines(base / 'health.jsonl'), cid, now, end)
    except (OSError, KeyError, TypeError, ValueError):
        alerts.append('history_unavailable')
    if path.resolve() != run:
        alerts.append('capture_switched_during_review')
    return report


def summary(report):
    c = report.get('coverage', {})
    status = 'ALERT' if report['alerts'] else ('INCIDENT' if report['incidents'] else 'OK')
    return (f"{report['checked_utc']} {status} now={','.join(report['alerts']) or 'clear'} "
            f"window={','.join(report['incidents']) or 'clear'} "
            f"ws={c.get('ws_rejects', '?')}/{c.get('decisions', '?')} "
            f"high_ws_min={c.get('high_ws_minutes', '?')}/{c.get('minutes', '?')} "
            f"free_gib={report.get('free_gib', '?')}")


def publish(out, report):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    encoded = json.dumps(report, allow_nan=False, sort_keys=True) + '\n'
    temp = out / f'.latest-{os.getpid()}.tmp'
    temp.write_text(encoded)
    temp.replace(out / 'latest.json')
    with (out / 'history.jsonl').open('a') as f:
        f.write(encoded)
    if report['alerts'] or report['incidents']:
        with (out / 'alerts.log').open('a') as f:
            f.write(summary(report) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='Write private reports and log to syslog')
    args = parser.parse_args()
    os.umask(0o077)
    now = time.time_ns()
    try:
        report = review(ROOT / 'data', now)
    except Exception as exc:
        report = dict(updated_ns=now, checked_utc=minute(now / NS), incidents=[],
                      alerts=['review_failed:' + type(exc).__name__])
    if args.record:
        syslog.openlog('poly-rfq-watch')
        priority = syslog.LOG_ERR if report['alerts'] else (
            syslog.LOG_WARNING if report['incidents'] else syslog.LOG_INFO)
        syslog.syslog(priority, summary(report))
        publish(ROOT / 'data/paper-watch', report)
    print(summary(report) if args.record else json.dumps(report, indent=2))
    return int(bool(report['alerts'] or report['incidents']))


if __name__ == '__main__':
    raise SystemExit(main())
