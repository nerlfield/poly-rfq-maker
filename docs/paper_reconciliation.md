# S0-H60 continuous paper reconciliation

From `~/trading/poly-rfq-maker`, run `.venv/bin/python scripts/paper_health.py` (or `watch -n 30 .venv/bin/python scripts/paper_health.py`). It reads reports and the desk status only. Exit 0 means no sampled alerts, 1 means review, 2 means unverified or stale. It will not display a passing sample older than 90 seconds as current. No notifications are sent externally.

```bash
systemctl status poly-rfq-{capture,paper,monitor}.service
systemctl list-timers poly-rfq-reconcile.timer
journalctl -u poly-rfq-monitor -u poly-rfq-reconcile --since '2 hours ago'
run=$(basename "$(readlink -f data/v2-continuous/current)")
.venv/bin/python -m json.tool data/phase6/health.json
.venv/bin/python -m json.tool data/phase6/"$run"/parity.json
```

## What to count

- `delivery.forward` counts a quote by the delivery mode of its original RFQ, not the confirmation or payout. `confirmed_forward` and `confirmed_catchup` further split fills. Initial backfill and any subsequent catch-up can affect subsequent inventory and prices: **one** S0-H60 portfolio, not an independent forward-only bankroll. A recorder session change creates a separate ledger; never splice its equity curve into this one. Review any previous run for open positions and unreconciled tail events.
- `unique_combos` counts distinct sets of leg IDs among filled offers. Separate messages can be repeat exposure to one outcome. No fill is a real allocation. `cash + executed_collateral = initial_cash + realized_pnl`; pending collateral is reserved, not spent. Unsettled positions are not booked as profit or loss.
- The strategy models submission at receipt and **does not enforce the venue deadline**. `already_late_at_receipt` is a lower bound on quotes that could not make it in production. Positive `min_receipt_slack_ms` for fills does not account for processing, signing, transit or allocation. `forward` means the batch was caught up at the journal head and under one second old at batch start, not that a particular order arrived on time.

## What is verified

- `poly-rfq-monitor.service`, roughly every 30 s: rechecks the durable paper checkpoint, compressed log digests and sequence, quote reservations, expiry, fill and settlement accounting, exposures and cash. Compares independent RFQ, CLOB, paper and archive progress. Alerts on stalls, missing heartbeats, drops, reconnects, non-forward operation, free space below 20 GiB, or a prior complete UTC minute with >=100 decisions and >=10% WS rejects or no quotes. A WS reject can also be a ticket-wide failure due to a missing leg. Read `data/phase6/health.jsonl` for history; adjacent samples may refer to the same minute. A warning is not by itself a replay discrepancy.
- `poly-rfq-reconcile.timer` invokes a low-priority **oneshot** on the hour (inactive after a successful run is expected). It snapshots a fixed committed ledger cutoff, waits up to 600 s for archival, verifies Parquet chunks in sequence, then independently advances Python and Rust from the last verified checkpoint. It never follows the moving head during a comparison. `verified_cutoff_age_s` is measured from event time; >90 minutes is stale. Events after `checked_through` are **not** covered yet. The jobs have no network access; the recorder and paper directories are read-only in their sandbox. A failed check does not stop the recorder or desk.
- Python must reproduce the entire decision stream, trace, and end-state digest. A separate evidence check tests each reported fill against its observed request, competitive blended price, trade size, chronology, collateral, and known leg payouts. Rust receives the observations only, not paper prices. It recomputes book checks, guard decisions, cross-game fair value, quotes, sizing, limits, reservations, executions, positions and settlements. Exact reason, micro-price and micro-size agreement; fair values within 1e-12 at the precision logged by paper, money totals within $0.000001. Rust shares the Python archive decoder, sport/match parsing and M7 same-game physics. Rust does not independently validate marks, raw connectivity, venue allocation, or market model quality.
- `data/phase6/<run>/parity.jsonl` stores attempts. `counts` and `delivery` are cumulative; `events_checked`, `rust.decisions_checked` and `rust.trades_checked` are for the increment `(after_seq, through_seq]`. Original bootstrap checks labeled `python-parquet-v1` were Python only. A mismatch retains the last good audit base; inspect `error`, `difference` (when available) and the journal before rerunning. A missing approval, stale audit, or failed Rust verification is not a pass. Inspect `systemctl status` if a job terminates before producing a result.

## Settlement clock

The v2 evidence audit (both hourly and standalone) walks journal sequence order. On **every** event its clock advances to `max(previous clock, recv_ns)`. The first knowable payout for a leg fixes its evidence time. A subsequent combo from an older frame cannot move it backward, and a conflicting payout still fails. A future-dated combo becomes eligible only on the first journal event at or after its resolution time, unless the leg has independently resolved sooner. The expected fill settlement is the later of the trade confirmation's journal clock and the final leg's evidence time; equality is required to the nanosecond. Raw receipt times still govern execution chronology and TTL. This does not change the paper ledger or the legacy normalized-data verifier.

On first resume from a pre-clock `verified.z`, the job rebuilds only the evidence clock and confirmation times from the archived prefix, checks them against the restored state, then continues normal dual replay from the last passing sequence. This first check can take longer than an ordinary increment. The previous proof remains in place until all checks pass. `parity.json` still shows the last completed attempt while the job is in progress. A successful run stores the independent clock, first observations, and deferred payouts in the proof for subsequent increments.

## Build and maintenance

```bash
cd ~/trading/poly-rfq-maker
export CARGO_HOME=$PWD/data/study-tools/$(id -un)-rfq-cargo RUSTUP_HOME=$PWD/data/study-tools/$(id -un)-rfq-rust
export PATH=$CARGO_HOME/bin:$PATH
(cd rust_replay && CARGO_PROFILE_RELEASE_LTO=false CARGO_TARGET_DIR=$PWD/target/audit cargo build --release --offline -j2 --features journal-audit --bin journal_audit)
.venv/bin/python -B -m pytest -q tests/test_paper_audit.py tests/test_journal_desk.py
build=$(deploy/stage-paper-audit.sh)  # unprivileged, does not install
```

Staging checks `data/experiments/pinned/sources.sha256`, snapshots the paper code, overlays the audit files and extended physics bridge, and hashes the finished build. Inspect the rendered units. Only install the two audit services and the reconciliation timer, not the paper or capture units. Don't replace a running check. A changed Rust binary/bridge requires a full audit. Retain the old proofs, use a separate output directory during acceptance, and do not merge incompatible runs.

```bash
sudo install -m 0644 -o root -g root "$build"/poly-rfq-{monitor.service,reconcile.service,reconcile.timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now poly-rfq-monitor.service poly-rfq-reconcile.timer
sudo systemctl start --no-block poly-rfq-reconcile.service
```

For a manual full rebuild, use the **installed** pinned build, verify its checksums, and run as the unprivileged service user with `--full --rust "$build/journal_audit" --repo "$PWD"` on `"$build/scripts/reconcile_journal_paper.py"`. The audit lock prevents parallel writes. A full rebuild can be slow; do not delete `verified.z` or either live database. A successful full run replaces the audit base only. To disable monitoring independently, stop the monitor and timer; an active oneshot may finish. Paper and capture will continue.
