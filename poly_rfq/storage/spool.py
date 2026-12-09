"""Unbuffered crash-safe rotating JSONL spool writer with auth-frame redaction & disk guard."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from poly_rfq.storage.schemas import TABLE_SCHEMAS

log = logging.getLogger(__name__)

_SENSITIVE_KEYS = frozenset(
    {
        "secret",
        "apikey",
        "api_key",
        "passphrase",
        "private_key",
        "privatekey",
        "poly_api_secret",
        "poly_api_key",
        "poly_passphrase",
        "poly_api_passphrase",
        "signer_address",
        "maker_address",
        "address",
    }
)


def redact_payload_for_storage(payload: Any) -> Any:
    """Recursively scrub credentials and wallet addresses from auth/sensitive frames.

    Public market data (RFQs, books, trades, catalog) passes through untouched;
    auth messages have credentials and wallet identities redacted so recorded data
    contains zero private secrets or personal wallet addresses.
    """
    if isinstance(payload, dict):
        is_auth_frame = str(payload.get("type", "")).lower() == "auth"
        out: dict[str, Any] = {}
        for k, v in payload.items():
            kl = k.lower()
            if kl in _SENSITIVE_KEYS or (is_auth_frame and kl in ("auth", "identity")):
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_payload_for_storage(v)
        return out
    if isinstance(payload, list):
        return [redact_payload_for_storage(item) for item in payload]
    return payload


def utc_bucket_key(ts_ns: int, rotate_minutes: int) -> tuple[str, str]:
    """Return (YYYY-MM-DD, HHMM) aligned to rotate_minutes UTC boundaries."""
    dt = datetime.fromtimestamp(ts_ns / 1e9, tz=UTC)
    floored_min = (dt.minute // rotate_minutes) * rotate_minutes
    return dt.strftime("%Y-%m-%d"), f"{dt.hour:02d}{floored_min:02d}"


class RotatingJsonlSpool:
    """Appends JSONL records to UTC-rotated files under `<data_dir>/_live/<table>/`.

    Designed to be fast and crash-safe:
    - Each record is serialized to UTF-8 JSON + newline and written unbuffered (`buffering=0`).
    - Rotates automatically on UTC `rotate_minutes` boundaries so the separate Parquet worker
      can cleanly compact closed files without touching active files.
    - Periodically checks free disk space (`min_free_gib`); pauses writes gracefully rather
      than risking ENOSPC corruption or deleting recorded data.
    """

    def __init__(
        self,
        data_dir: str | Path,
        rotate_minutes: int = 5,
        min_free_gib: float = 5.0,
        disk_check_interval_s: float = 30.0,
        writer_tag: str = "",
        spool_subdir: str = "_live",
    ) -> None:
        if rotate_minutes <= 0 or 60 % rotate_minutes != 0:
            raise ValueError(f"rotate_minutes must divide 60 evenly, got {rotate_minutes}")
        self.data_dir = Path(data_dir)
        self.live_dir = self.data_dir / spool_subdir
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.rotate_minutes = rotate_minutes
        self.min_free_gib = min_free_gib
        self.disk_check_interval_s = disk_check_interval_s
        self.writer_tag = writer_tag or f"p{os.getpid()}"

        self._handles: dict[str, tuple[str, Path, Any]] = {}
        self._last_disk_check_mono: float = 0.0
        self._paused_low_disk: bool = False
        self._last_free_gib: float = self.check_free_gib(force=True)
        self.records_written: int = 0
        self.records_dropped_low_disk: int = 0

    @property
    def paused_low_disk(self) -> bool:
        return self._paused_low_disk

    @property
    def last_free_gib(self) -> float:
        return self._last_free_gib

    def check_free_gib(self, *, force: bool = False) -> float:
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_disk_check_mono) < self.disk_check_interval_s:
            return self._last_free_gib
        self._last_disk_check_mono = now_mono
        usage = shutil.disk_usage(self.live_dir)
        free_gib = usage.free / (1024**3)
        self._last_free_gib = free_gib
        was_paused = self._paused_low_disk
        self._paused_low_disk = free_gib < self.min_free_gib
        if self._paused_low_disk and not was_paused:
            log.error(
                "Disk space low (%.2f GiB free < %.2f GiB guard); pausing spool writes.",
                free_gib,
                self.min_free_gib,
            )
        elif not self._paused_low_disk and was_paused:
            log.info("Disk space recovered (%.2f GiB free); resuming spool writes.", free_gib)
        return free_gib

    def write(self, table_name: str, record: dict[str, Any], ts_ns: int | None = None) -> bool:
        """Append one record to the rotating JSONL spool. Returns False if paused on low disk."""
        if table_name not in TABLE_SCHEMAS:
            raise KeyError(f"Unknown table: {table_name!r}")

        self.check_free_gib(force=False)
        if self._paused_low_disk:
            self.records_dropped_low_disk += 1
            return False

        now_ns = time.time_ns()
        event_ts_ns = (
            ts_ns
            if ts_ns is not None
            else int(record.get("recv_ts_ns") or record.get("ts_ns") or now_ns)
        )
        out_record = dict(record)
        out_record.setdefault("write_ts_ns", now_ns)

        date_str, hhmm = utc_bucket_key(event_ts_ns, self.rotate_minutes)
        bucket_id = f"{date_str}_{hhmm}"
        handle = self._get_or_rotate_handle(table_name, bucket_id)

        line = (json.dumps(out_record, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        handle.write(line)
        self.records_written += 1
        return True

    def write_raw_frame(
        self,
        *,
        stream: str,
        conn_id: str,
        session_id: str,
        msg_type: str,
        payload: dict[str, Any] | list[Any] | str,
        recv_ts_ns: int,
        exchange_ts_ms: int = 0,
        rfq_id: str = "",
        is_outbound_auth: bool = False,
    ) -> bool:
        """Archive a raw WS wire frame unconditionally (excluding outbound auth secrets)."""
        if is_outbound_auth:
            return False
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
                safe_payload = redact_payload_for_storage(parsed)
                payload_json = json.dumps(safe_payload, separators=(",", ":"), ensure_ascii=False)
            except json.JSONDecodeError:
                payload_json = payload
        else:
            safe_payload = redact_payload_for_storage(payload)
            payload_json = json.dumps(safe_payload, separators=(",", ":"), ensure_ascii=False)
        return self.write(
            "raw_messages",
            {
                "exchange_ts_ms": int(exchange_ts_ms),
                "recv_ts_ns": int(recv_ts_ns),
                "write_ts_ns": time.time_ns(),
                "stream": stream,
                "conn_id": conn_id,
                "session_id": session_id,
                "msg_type": msg_type,
                "rfq_id": rfq_id,
                "payload_json": payload_json,
            },
            ts_ns=recv_ts_ns,
        )

    def _get_or_rotate_handle(self, table_name: str, bucket_id: str) -> Any:
        existing = self._handles.get(table_name)
        if existing is not None:
            cur_bucket, _, fh = existing
            if cur_bucket == bucket_id:
                return fh
            fh.close()
            del self._handles[table_name]

        table_dir = self.live_dir / table_name
        table_dir.mkdir(parents=True, exist_ok=True)
        path = table_dir / f"{bucket_id}_{self.writer_tag}.jsonl"
        fh = path.open("ab", buffering=0)
        self._handles[table_name] = (bucket_id, path, fh)
        return fh

    def close_stale_handles(self, now_ns: int | None = None) -> int:
        """Close handles from prior UTC rotation windows so the Parquet worker compacts them."""
        ts = time.time_ns() if now_ns is None else now_ns
        date_str, hhmm = utc_bucket_key(ts, self.rotate_minutes)
        current_bucket = f"{date_str}_{hhmm}"
        closed = 0
        for table_name in list(self._handles.keys()):
            cur_bucket, _, fh = self._handles[table_name]
            if cur_bucket < current_bucket:
                fh.close()
                del self._handles[table_name]
                closed += 1
        return closed

    def close(self) -> None:
        for _, _, fh in self._handles.values():
            with contextlib.suppress(OSError):
                fh.close()
        self._handles.clear()
