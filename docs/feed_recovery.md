# Phase 2 — WebSocket recovery and guarded paper profile

**Status: tested offline and in short read-only pilots; not deployed permanently.** The v2 recorder uses a shared journal. The paper launcher still has separate inputs. Only the local development tree has these changes.

## Behavior

- A detected market disconnect invalidates all books on that shard before close/backoff. The shard tracks desired and sent subscription versions. Unsubscribe, eviction and resolution discard affected depth. If a token returns on the same connection after an unsubscribe, the reader rotates that shard rather than assuming a delayed snapshot belongs to the new subscription.
- A token cannot supply prices again until a full snapshot arrives on its current socket. Increments, best-bid/ask frames and old generation data do not repair an absent book. Last trades, ticks and heartbeats do not extend depth freshness. Other shards can continue; a valid complementary source may supply its own depth with its original timestamp.
- A valid empty-side sentinel (0 bid / 1 ask) clears that side and prevents midpoint use until the book recovers. It does not unsubscribe the token. A book gap also invalidates affected soccer calibration buckets (including cached failed fits) and the affected 180-second midpoint histories. An unusable midpoint restarts the history. The 15-second maximum age of the current book is a separate constraint.
- When the last authenticated RFQ socket drops, outstanding quotes retain their reservations until confirmation or expiry. A later observed trade can still fill once. Otherwise `counts.uncertain_expired` is a subset of `expired` excluded from `timed_out` and `outbid`. This does not reconstruct unobserved fills. Pending offers are still ephemeral on a process restart; exact checkpoint recovery requires the planned journal.

## Paper launch settings

Existing invocations keep the legacy 30-minute request cutoff and disabled jump guard. To opt into the stricter profile, use the following **arguments** on an approved paper run, not on the recorder:

```text
--guarded-s0 --data-dir data/experiments/m7_s0_continuous_v1
```

Use a new, empty directory. The profile marker prevents loading an existing legacy ledger, switching the directory back to legacy, changing the 30-minute buffer, or running `--fresh` over an existing guarded ledger. This is a profile check, not a full code/configuration manifest. A new experiment still needs its own directory.

The profile requires complete history on **every** leg and rejects a trailing range of 4¢ or more. A sports quote must expire at least 30 minutes before kickoff (25-second TTL). All four paper portfolios receive these guards. The submission deadline is observed but not enforced. After a cold start or a book gap, affected legs require 180 seconds of continuous observations before eligibility. This is intentionally stricter than legacy S0; historical P&L must not be attributed to this profile.

## Recording and replay

- New recordings add normalized `feed_gaps` rows (`session`, `book`, `rfq`) and optional `observed_jump_3m` and `jump_history_complete` fields to `rfq_requests`. Use the updated recorder, compactor and replay readers together. A dropped gap can invalidate a session: inspect diagnostics for write errors, lost events and incomplete shutdowns before using the data.
- Replay orders gaps before book snapshots and requests at equal timestamps. `session` clears market books, jump state and calibration and flags outstanding offers; `book` invalidates listed positions; `rfq` flags pending confirmations without clearing market books. Trade-triggered snapshots remain after the trade. The supplied jump feature is at request level, not a raw midpoint tape suitable for testing different horizons.
- Both Python and Rust retain on-demand jump reconstruction for older recordings without the fields. They cannot infer missing historical connectivity. Market-wide capture and approval for a bounded live test are separate from the offline verification here.

## Verify locally

```sh
cargo build --release --locked --manifest-path rust_replay/Cargo.toml
python -m pytest -q tests/test_feed_recovery.py tests/test_feed_health.py tests/test_storage_and_recovery.py tests/test_catalog_and_mirror.py
```

The forced-disconnect test uses loopback sockets, not venue credentials. The end-to-end fixture compares the decision digest and accounting of all six guarded portfolios in Python and Rust; build the binary first. A separate launcher test compacts mock collector events and confirms they survive the JSONL → Parquet → replay round trip.

Historical control: the Dec 9, 2026 one-hour slice (545,907 admitted requests, 59 S0 quotes, no fills) reproduced the frozen six portfolios, raw counts and verification results. The old HTML immutability test still expects a different 124-hour report than the 27.59-hour file in this working tree. No baseline reports were overwritten.
