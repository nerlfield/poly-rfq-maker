# Continuous decision capture

Installed 2026-12-22 22:26 UTC as `poly-rfq-capture.service` (systemd, runs as the service user). No deadline, no trading, no paper process. It starts at boot. The earlier timed run's 24-hour postflight passed; it stopped at 20:57 UTC, so do **not** splice the subsequent gap into replay as a quiet market. Continuous mode starts a separate interval with updated H60-v1 evidence, not retroactive H60 measurements for older data.

Run from `~/trading/poly-rfq-maker`:

```sh
systemctl status poly-rfq-capture.service --no-pager
D=$(realpath data/v2-continuous/current)  # pin the interval before inspecting
cat "$D/state"
tail -1 "$D/worker.jsonl"
tail -200 "$D"/capture/diagnostics/*.jsonl | grep '"event":"health"' | tail -1
df -h data/v2-continuous
.venv/bin/python "$D/build/scripts/journal.py" "$D/capture" status
```

Check RFQs, depth and commits are increasing, diagnostics recent, reconnects and queue losses, and `archive_checkpoint` advancing as segments close. The current open segment is not archived until rotation. A running process alone does not prove market coverage. `worker.jsonl` gives lag, free bytes and actual persistent byte counts. `runs/` keeps every interval; `current` is a symlink. Use the journal reader, retaining the full directory including SQLite indexes and Parquet. Decision mode saves RFQ-time views, metadata, heartbeat verdicts, jumps, executions, and outcomes; not full intermediate depth. Do not run the legacy replay against this as if it were normalized v1 data. See `independent_capture.md` and `ws_quote_guard.md`.

`sudo systemctl stop poly-rfq-capture` asks the supervisor to stop the listener, drain the archive and check final watermarks. Use `start` to resume in a **new** directory. `disable --now` also cancels startup at boot. Stopping or restarting creates a real gap, including history warm-up. A worker failure restarts that worker against the current listener. A listener failure or sustained loss of diagnostic / worker progress causes a new run. Failed runs are preserved, not marked clean or appended to. Check the last `state` and run postflight on sealed intervals using `.venv/bin/python "$D/build/scripts/capture_report.py" "$D/capture"`; it may take over an hour on a day of data. Do not run two collectors concurrently.

10 minutes of raw journal are kept after verification, subject to all consumers acknowledging. Replay archives are **never** auto-pruned. Warning below 20 GiB free, controlled stop below 10, restart when at least 12 GiB is free. The journal has its own 5 GiB emergency limit. Arrange additional storage before the reserve is reached. An interval may consume more space than the archive alone due to scratch and deduplication data.

Render `deploy/poly-rfq-capture.service.in` and `deploy/poly-rfq-paper.service.in` locally by replacing `@ROOT@`, `@USER@` and `@GROUP@` with the absolute checkout path, service account and group. Keep the rendered `.service` files out of Git. `data/v2-continuous/release` points to a pinned Python/config snapshot with `sources.sha256` verified at startup. The project virtual environment and `.env.clob` are referenced externally. The unit sets read-only filesystem access except for the continuous capture tree and private temporary space. Repo edits alone do not change the pinned build. Never copy credentials into a build or a replay package.
