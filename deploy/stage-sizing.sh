#!/bin/bash
# Prepare a self-contained user-service release. No service changes here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=$(pwd -P)
[[ $root =~ ^/[a-zA-Z0-9_./-]+$ && $(id -u) != 0 ]]
mkdir -p data/sizing-builds data/{sizing-v1,sizing-audits-v1}/{cap10,cap10g10,cap10g25}
build=$(mktemp -d "$root/data/sizing-builds/s0.XXXXXXXX")
# Start from the verified control, not a changing copy of the project.
pinned=$(realpath data/experiments/pinned)
(cd "$pinned" && sha256sum --quiet -c sources.sha256)
cp -r "$pinned"/{scripts,poly_rfq,config} "$build/"
(cd "$build" && sha256sum --quiet -c "$pinned/sources.sha256")
cmp config/s0-v1.json "$build/config/s0-v1.json"
cp poly_rfq/execution/{s0,paper_desk,journal_runner,journal_desk}.py "$build/poly_rfq/execution/"
cp poly_rfq/storage/{audit,journal}.py "$build/poly_rfq/storage/"
cp poly_rfq/backtest/{desk_replay,paper_audit,paper_monitor,paper_evidence,paper_rust}.py "$build/poly_rfq/backtest/"
cp scripts/{continuous_paper,sizing_paper,monitor_journal_paper,reconcile_journal_paper,physics_bridge,verify_desk_fills}.py "$build/scripts/"
install -m 0700 rust_replay/target/audit/release/journal_audit "$build/journal_audit"
(cd "$build" && find scripts poly_rfq config journal_audit -type f -print0 | sort -z | xargs -0 sha256sum >sources.sha256)
for name in poly-rfq-sizing@.service poly-rfq-sizing-audit@.service; do
    sed -e "s|@ROOT@|$root|g;s|@BUILD@|$build|g" "deploy/$name.in" >"$build/$name"
done
cp deploy/poly-rfq-sizing-audit@.timer "$build/"
systemd-analyze --user verify "$build"/poly-rfq-sizing*
echo "$build"
