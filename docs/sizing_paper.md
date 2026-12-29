# S0-H60 sizing test (paper only)

Question: can a limit on repeated offers reduce the influence of one outcome without losing most distinct parlay opportunities? The working choice, not an established winner, is `cap10g25`. Compare the three arms to isolate the repeat limit; the existing control also measures the change from the historical per-RFQ maximum.

| Ledger | Max maker collateral per request | Max gross pending + open on identical legs |
| --- | ---: | ---: |
| Original S0-H60 (separate system service) | $500 | no extra cap |
| `cap10` | $10 | no extra cap |
| `cap10g25` | $10 | $25 |
| `cap10g10` | $10 | $10 |

These are **caps**, not mandatory sizes or taker stakes. Small RFQs are not rounded up. The same unordered set of position IDs counts together even across requesters and opposite directions. A fully reserved $10, $10 leaves at most $5 under `cap10g25`. The five-share minimum still applies. A partial simulated fill replaces the reservation with actual filled collateral. Timeout, losing on price and settlement free the relevant collateral. Distinct parlays can still share legs or games; existing limits on these remain in force. Positions affect subsequent skew and quotes in each desk independently.

Each service reads the committed journal with no exchange access. It replays from sequence 1 on first startup, preserving causal risk but labeling this catch-up. A new capture gets a new ledger; never splice sessions or add alternative portfolios together. No S0 control, feed subscription, pricing, health, deadline or venue-fill assumption changes. Simulated fills are not evidence of actual allocation or of meeting the 400 ms deadline.

## Inspect

```bash
systemctl --user list-units 'poly-rfq-sizing*'
systemctl --user list-timers 'poly-rfq-sizing*'
.venv/bin/python -B scripts/paper_health.py
.venv/bin/python -B scripts/sizing_status.py             # current, provisional
.venv/bin/python -B scripts/sizing_status.py --verified  # minimum common replay cutoff
```

The comparison joins the original quote decisions on journal sequence, RFQ and receipt time, **only when all four processed the request forward**. Later confirmations and payouts count by the matching quote even if the confirmation or payout arrived during catch-up. All desks are clipped at one shared journal sequence. The script reads compressed decision logs, so it can take time on long sessions. Exit 2 means no common interval or not enough replay results yet. Forward exposure can inherit earlier risk; the comparison is not a separate flat-start simulation.

`Late` = already past the submission deadline at receipt. `Settled USD` = cumulative collateral of included settled fills; return uses that denominator, not bankroll. `Open USD` = included unresolved collateral, not profit. `Top parlay USD` = largest cumulative filled amount on one leg set, not total outstanding reservations. The ex-winners diagnostic removes up to three positive settled parlay totals **within each portfolio**; it is not a trading rule. Pay attention to unique settled outcomes, open exposure, and sensitivity to individual winners. Do not select a winner from quote counts or a few fills.

Ledger: `data/sizing-v1/<profile>/<session>/`. Replay evidence: `data/sizing-audits-v1/<profile>/<session>/parity.json`. Independent timers verify Python and Rust against archived observations at a fixed ledger cutoff, not the moving head. Checks are randomized and repeat about an hour after completion. As in [the control audit](paper_reconciliation.md), the Rust implementation shares some physics and input parsing. Review the cutoff, replay failure, recording gaps, non-forward delivery or stale desk before interpreting results. The final tail after a recorder switch may require offline reconciliation of the old session.

## Install or reproduce

Use the same verified pinned control as the active paper service. Follow [the audit build instructions](paper_reconciliation.md) to build the updated Rust verifier and set the project environment. Run `tests/test_sizing_paper.py` and check a real H60 prefix before installing. The staging script never starts or replaces a service.

```bash
build=$(deploy/stage-sizing.sh)
# Inspect the three templates; for a first install only:
mkdir -p ~/.config/systemd/user
install -m 0600 "$build"/poly-rfq-sizing* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now poly-rfq-sizing@{cap10,cap10g10,cap10g25}.service \
  poly-rfq-sizing-audit@{cap10,cap10g10,cap10g25}.timer
```

User units run while the user manager runs. Without login lingering, they may stop at last logout and resume with catch-up at next login. Leave the system recorder/control alone. Each desk pauses below 20 GiB free, without deleting anything. Builds and profiles are pinned: changes to strategy code require fresh experiment paths; do not overwrite live ledgers or releases. To stop only this experiment:

```bash
systemctl --user disable --now poly-rfq-sizing-audit@{cap10,cap10g10,cap10g25}.timer \
  poly-rfq-sizing@{cap10,cap10g10,cap10g25}.service
```

Allow already active one-shot checks to finish. For offline replay, use `replay_journal(capture, through=seq, archive=True, sizing='cap10g25')` with the matching build. Leave `sizing` unspecified for original S0-H60. Do not infer identical outcomes from the name: compare configuration, source, cutoff and trace.
