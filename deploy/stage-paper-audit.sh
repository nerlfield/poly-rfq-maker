#!/bin/bash
# Prepare an unprivileged, pinned copy and the service definitions; no service changes here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=$(pwd -P)
user=$(id -un)
[[ $root =~ ^/[a-zA-Z0-9_./-]+$ && $user =~ ^[a-zA-Z0-9_-]+$ && $user != root ]]
mkdir -p data/phase6 data/audit-builds
build=$(mktemp -d "$root/data/audit-builds/s0.XXXXXXXX")
pinned=$(realpath data/experiments/pinned)
(cd "$pinned" && sha256sum --quiet -c sources.sha256)
cp -r "$pinned"/{scripts,poly_rfq,config} "$build/"
(cd "$build" && sha256sum --quiet -c "$pinned/sources.sha256")
cp poly_rfq/storage/audit.py "$build/poly_rfq/storage/"
cp scripts/{verify_desk_fills,continuous_paper,monitor_journal_paper,reconcile_journal_paper,paper_health,physics_bridge}.py "$build/scripts/"
cp poly_rfq/backtest/paper_{audit,evidence,monitor,rust}.py "$build/poly_rfq/backtest/"
install -m 0700 "${RFQ_RUST_AUDIT:-rust_replay/target/audit/release/journal_audit}" "$build/journal_audit"
(cd "$build" && find scripts poly_rfq config journal_audit -type f -print0 | sort -z | xargs -0 sha256sum >sources.sha256)
for job in poly-rfq-monitor.service poly-rfq-reconcile.service; do
  sed -e "s|@USER@|$user|g;s|@ROOT@|$root|g;s|@BUILD@|$build|g" "deploy/$job.in" > "$build/$job"
done
cp deploy/poly-rfq-reconcile.timer "$build/"
systemd-analyze verify "$build"/poly-rfq-*
echo "$build"
