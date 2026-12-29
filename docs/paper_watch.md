# S0-H60 two-hour health review

The service user’s crontab on the UTC host runs `scripts/paper_watch.py --record` at
**01:35, 03:35, …, 23:35 UTC**. It is separate from the paper desks, the
recorder, and the hourly replay timers. No trading, restart, data deletion or
exchange access. The four sizing portfolios share the same feed. A replay pass
means consistency at the recorded cutoff, not that the feed was timely.

```sh
cd ~/trading/poly-rfq-maker
crontab -l | grep paper_watch
python3 -m json.tool data/paper-watch/latest.json
tail -5 data/paper-watch/alerts.log
/usr/bin/python3 -I -B scripts/paper_watch.py  # read-only, no publication
```

`latest.json` is replaced atomically. `history.jsonl` records each published
review. The private `alerts.log` and local system log (tag `poly-rfq-watch`)
flag problems. There is no outbound notification or chat integration. If no
report has appeared for over two hours plus a few minutes, check cron and the
host itself. An offline host cannot run or report on itself. To disable this
review only, remove the `paper_watch.py` line with `crontab -e`.

- `ALERT`: present issue. Check the recorder, archive worker, live monitor,
  system/user services, timers, session IDs, all four desk statuses and replay
  results. Desk age or event lag over 30 s is stale. Python/Rust must agree on
  the sequence; cutoffs expire at 90 min for the control or 150 min for sizing
  (sizing timers wait an hour **after** the previous check finishes). Free disk
  below 30 GiB warns ahead of the 20 GiB paper pause. Do not delete archives.
- `INCIDENT`: no current alert, but the lookback caught a problem. The control
  monitor samples about every 30 s. Each complete forward minute is counted once,
  with one minute allowed for publication. A minute with at least 100 decisions
  triggers on 10% or more WebSocket rejections or no quotes. Also check RFQ
  reconnects, five or more market reconnects, missing samples, changed captures,
  stalls and prior monitor alerts. Differential feed counters are sampled near
  the window boundaries. The sizing desks are point checks, not minute histories.
- Exit 0 means clear. Exit 1 means inspect `alerts` or `incidents`. Desk counts
  and P&L include catch-up; use `scripts/sizing_status.py --verified` for a
  common-forward comparison. This review does not scan Parquet for delayed books.

## 2026-12-26 incident, 18:52–19:16 UTC (exclusive end)

Session `20261225T212406Z-6e5640e4`. Joined original forward control decisions to
archived RFQs by sequence, RFQ ID and receipt time. **Only requested legs** were
included, not optional calibration siblings. 82,202 of 116,412 decisions were
blocked by `UNHEALTHY_LEG_WS`. Of those, 70,329 involved `clob-0` and 27,229
involved multiple unverified shards (overlapping groups). The RFQ socket did not
reconnect; 12 market disconnects, including 9 on `clob-0`, had no received close
code. The data do not isolate remote throttling from local read backlog.

All 1,434 accepted quotes had valid H60 evidence, yet 431 had a leg whose
local receipt minus exchange timestamp exceeded five seconds. For 157 quotes a
leg was over 60 seconds old by exchange timestamp at the request. These are
observed time differences, not proof of transport latency: a quiet book's
snapshot can carry an old timestamp. No fill in any desk originated during this
interval at the time of the check. Missed opportunities cannot be inferred from
rejection counts; other quote filters could also have blocked those tickets.

For follow-up, measure per-shard message rates, queue age, heartbeat delays and
exchange-versus-receipt skew separately for snapshots and incremental updates.
Compare healthy and affected windows before changing the guard or replay policy.
