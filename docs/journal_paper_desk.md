# Phase 5 — journal-driven S0-H60 paper desk

This is a **dry-run research portfolio**, not a trading gateway. The only execution adapter simulates fills at the desk's own quoted price, up to the smaller of the offered and confirmed sizes. The venue's observed clearing price is a competition proxy, not proof of allocation. The 400 ms deadline is recorded but not enforced. The desk creates no exchange connections, needs no credentials, and submits no orders. Do not omit `--journal`: that selects the separate legacy launcher.

## Run and resume

Run from the project root. Pin the capture path before selecting an output directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=$(realpath data/v2-continuous/current/capture)
out="data/experiments/$(basename "$(dirname "$src")")-s0-h60"
.venv/bin/python scripts/run_paper_desk.py --journal "$src" --data-dir "$out"
```

- Follows until interrupted (SIGINT/SIGTERM), the capture seals, or a check fails. Repeat **the same command with the same paths** to resume. Use `--duration-seconds 90` for a bounded test; time includes catching up. Ctrl-C permits an in-progress batch to finish. No UI or independent shadow portfolios start in this mode.
- First run processes from the session header, not from the latest RFQ. If the head advances during replay it continues through that backlog before following. An interrupted process replays only uncommitted work. Waiting on a quiet journal does not advance the event clock or release pending collateral. At cutoff, pending quotes are still reserved.
- A changed capture ID, feed header, settings, pricing-code fingerprint, or schema requires a **new ledger directory**. One writer per experiment. An explicit path stays pinned even if `current` changes. A new recording session is **not** automatically stitched onto the old one. Do not copy existing P&L into a new experiment.
- Requires `decisions-v1` or `depth-v2`, `h60-v1` and a 180 s observation window. The older 24-hour recording without health proofs is not an H60 source. The legacy 15-second study remains separate.
- To stop, stop the paper process only. Do not stop the recorder, open new RFQ sockets, or remove journal segments. Paper uses the committed reader and an independent SQLite checkpoint; it does not pin temporary segments. The reader falls back to verified Parquet after segment retirement. The index and archive must remain available. On missing or corrupt committed data, investigate the capture and do not skip ahead.

## Inspect and reproduce

```bash
cat "$out/status.json"   # periodic watermark, lag, pending and executed risk, counts and cash
cat "$out/manifest.json" # pinned inputs and effective settings
# Replay to a fixed cutoff in a NEW directory, using the same source and build.
seq=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["through_seq"])' "$out/report.json")
.venv/bin/python scripts/run_paper_desk.py --journal "$src" --data-dir "$out-replay" --through-seq "$seq"
cmp "$out/report.json" "$out-replay/report.json"
# For a report with simulated fills, independently check size, price, timing and settlement:
.venv/bin/python scripts/verify_desk_fills.py "$out/report.json" --data-dir "$src"
```

`--once` instead of `--through-seq` replays to the committed head sampled at startup. `report.json` is written on clean exit, not on every batch; `status.json` is a monitoring aid. Check its update time and the process, especially after SIGKILL. Never use the JSON summaries for recovery. The independent fill verifier requires at least one fill. A zero-fill comparison validates decisions, not execution or profitability.

`paper.sqlite` holds one atomic sequence/state checkpoint and an ordered, compressed batch log. The saved state includes pending offers (also those whose confirmations may have been missed), open and settled fills, exposure maps and counters, cash, observed outcomes, retained position marks, and a chained decision digest. Read `poly_rfq.execution.journal_runner.records(Path(out))` to iterate `(delivery, row)` and verify the log. `replay`, `catchup` and `forward` are delivery tags and not inputs to the strategy. A forward batch begins beyond the launch watermark, reaches the sampled open head, and its first event is under one second old at delivery. This is **not** a submission latency guarantee. Summary counts and P&L include all phases; a forward-only observation inherits earlier portfolio risk. Use the quote's delivery tag, not the later settlement's, when attributing performance.

## Reproducibility and limits

- Python paper and `poly_rfq.backtest.desk_replay.replay_journal(src, through=seq)` use the same `JournalDesk.apply_event`. No local arrival timestamps for strategy time, no second requester filter or dedup policy. One S0-H60 ledger per process. See [Phase 6](paper_reconciliation.md) for the separate Rust tracker and hourly archive comparisons.
- Each ticket is self-contained: exact leg and calibration sibling inputs are frozen by the recorder. Pricing never looks up a later book. Calibration is scoped to that ticket. Position marks use the latest eligible journal observations seen for held legs, not an independent continuously updated depth cache. They are not used as quote inputs.
- `config/s0-v1.json` supplies the M7 risk/quote contract to Python and the Rust S0 study. The Rust profile is embedded at compile time: rebuild after a change. H60 is a separate feed policy. Keep historical controls on their original data, not inferred H60 proofs. Don't edit a running experiment's source tree.
- Run `python -m pytest -q tests/test_journal_desk.py` for crash/restore with both pending and open risk, a verified archive after retirement, gap uncertainty, duplicate confirmations, partial sizing, settlement, isolated configuration, and transactional read-failure checks.
