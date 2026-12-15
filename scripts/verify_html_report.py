#!/usr/bin/env python3
"""Independent HTML report verifier for reports/poly_rfq_report.html.

Checks:
1. Pronoun de-slop in visible prose and alt/title/figcaption attributes.
2. Banned AI-slop / stale phrases in visible text and alt/title/figcaption.
3. Fresh data verification against reports/live_eda_summary.json (when present).
4. Internal cross-tab & replay consistency (M7 from desk_backtest.json; Paper across Tabs 7, 1, 5).
5. Baseline immutability (desk_backtest.json / desk_sweeps.json SHA-256 & invariants) and dynamic daemon liveness.
6. Structural integrity (7 tabs, valid PNG base64 images, EXP_DATA & Mermaid parse, no NaN/undefined/None in tables).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import html as html_lib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HTML = ROOT / "reports" / "poly_rfq_report.html"
DEFAULT_BACKTEST = ROOT / "reports" / "desk_backtest.json"
DEFAULT_SWEEPS = ROOT / "reports" / "desk_sweeps.json"
DEFAULT_EDA_SUMMARY = ROOT / "reports" / "live_eda_summary.json"
DEFAULT_HEALTH_URL = "http://127.0.0.1:8787/health"

EXPECTED_TABS = (
    "tab-overview",
    "tab-ingestion",
    "tab-infra",
    "tab-model",
    "tab-risk",
    "tab-backtest",
    "tab-paper",
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

STALE_TAB2_MARKERS = (
    r"\b49\.4\s*h\b",
    r"\b45\.70\s*M\b",
    r"\b24,920\b",
    r"\b11,162\b",
    r"\b67,072\b",
    r"\b39,529\b",
)

BANNED_PHRASE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("day 1", r"\bday[ \t]+1(?![\d×xX])\b"),
    ("day 2", r"\bday[ \t]+2(?![\d×xX])\b"),
    ("post-fix", r"\bpost-fix\b"),
    ("pre-fix", r"\bpre-fix\b"),
    ("zero memory leak verified", r"zero[ \t]+memory[ \t]+leak[ \t]+verified"),
    ("map vetos", r"map[ \t]+vetos"),
    ("hero drafts", r"hero[ \t]+drafts"),
    ("late lineups", r"late[ \t]+lineups"),
    (
        "10. market overview: competing makers & spreads",
        r"10\.[ \t]*market[ \t]+overview:[ \t]*competing[ \t]+makers[ \t]*&[ \t]*spreads",
    ),
    ("competing makers & spreads", r"competing[ \t]+makers[ \t]*&[ \t]*spreads"),
)

PRONOUN_PATTERNS: tuple[tuple[str, str, int], ...] = (
    ("we", r"\bwe\b", re.IGNORECASE),
    ("our", r"\bour\b", re.IGNORECASE),
    ("I", r"\bI\b", 0),
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationReport:
    passed: bool
    checks: list[CheckResult]
    baseline_hashes: dict[str, Any] = field(default_factory=dict)
    daemon_status: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
            "baseline_hashes": self.baseline_hashes,
            "daemon_status": self.daemon_status,
        }


def _norm_minus(text: str) -> str:
    return text.replace("\u2212", "-").replace("&minus;", "-")


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _collapse_ws_preserve_lines(text: str) -> str:
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _strip_blocks(html_text: str, strip_code: bool = True) -> str:
    tags = r"style|script|code|pre" if strip_code else r"style|script"
    cleaned = re.sub(rf"<({tags})\b[^>]*>.*?</\1>", " ", html_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.DOTALL)
    return cleaned


_BLOCK_BOUNDARY_RE = re.compile(
    r"</?(?:t[dh]|tr|thead|tbody|table|p|div|li|ul|ol|h[1-6]|summary|details|figcaption|figure|dt|dd|section|blockquote|br)\b[^>]*>",
    flags=re.IGNORECASE,
)


def _html_to_visible_text(
    fragment: str,
    strip_code: bool = True,
    strip_urls: bool = True,
    preserve_boundaries: bool = False,
) -> str:
    cleaned = _strip_blocks(fragment, strip_code=strip_code)
    if preserve_boundaries:
        cleaned = _BLOCK_BOUNDARY_RE.sub("\n", cleaned)
    text = re.sub(r"<[^>]+>", " ", cleaned)
    text = html_lib.unescape(text)
    if strip_urls:
        text = re.sub(r"https?://\S+", " ", text)
    if preserve_boundaries:
        return _collapse_ws_preserve_lines(text)
    return _collapse_ws(text)


def _extract_attr_and_figcaption_texts(
    html_text: str, strip_code: bool = True, strip_urls: bool = True
) -> list[tuple[str, str]]:
    cleaned = _strip_blocks(html_text, strip_code=strip_code)
    items: list[tuple[str, str]] = []
    for attr_name, _, val in re.findall(
        r'\b(alt|title)\s*=\s*(["\'])(.*?)\2', cleaned, flags=re.DOTALL | re.IGNORECASE
    ):
        txt = html_lib.unescape(val)
        if strip_urls:
            txt = re.sub(r"https?://\S+", " ", txt)
        txt = _collapse_ws(txt)
        if txt:
            items.append((f"attr:{attr_name.lower()}", txt))
    for cap in re.findall(r"<figcaption\b[^>]*>(.*?)</figcaption>", cleaned, flags=re.DOTALL | re.IGNORECASE):
        txt = _html_to_visible_text(cap, strip_code=strip_code, strip_urls=strip_urls)
        if txt:
            items.append(("figcaption", txt))
    return items


def _extract_tab_html(html_text: str, tab_id: str) -> str | None:
    pattern = re.compile(
        rf'<section\b[^>]*\bid\s*=\s*["\']{re.escape(tab_id)}["\'][^>]*>(.*?)</section>',
        flags=re.DOTALL | re.IGNORECASE,
    )
    m = pattern.search(html_text)
    return m.group(1) if m else None


def _snippet(text: str, start: int, end: int, radius: int = 45) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return text[lo:hi].strip()


def _parse_js_assigned_json(html_text: str, var_name: str) -> tuple[bool, Any, str | None]:
    m = re.search(rf"(?:const|let|var)\s+{re.escape(var_name)}\s*=\s*", html_text)
    if not m:
        return False, None, f"Missing JS variable {var_name}"
    decoder = json.JSONDecoder()
    try:
        val, _ = decoder.raw_decode(html_text, idx=m.end())
    except json.JSONDecodeError as exc:
        return False, None, f"Invalid JSON in {var_name}: {exc}"
    return True, val, None


def check_pronouns(html_text: str) -> CheckResult:
    errors: list[str] = []
    visible = _html_to_visible_text(
        html_text, strip_code=True, strip_urls=True, preserve_boundaries=True
    )
    extra_fields = _extract_attr_and_figcaption_texts(html_text, strip_code=True, strip_urls=True)

    counts: dict[str, int] = {}
    for label, pattern, flags in PRONOUN_PATTERNS:
        hits = list(re.finditer(pattern, visible, flags))
        counts[label] = len(hits)
        for m in hits[:5]:
            errors.append(f"Pronoun '{label}' in visible prose: '...{_snippet(visible, m.start(), m.end())}...'")
        for src, txt in extra_fields:
            for m in re.finditer(pattern, txt, flags):
                counts[label] += 1
                if len(errors) < 25:
                    errors.append(f"Pronoun '{label}' in {src}: '...{_snippet(txt, m.start(), m.end())}...'")

    return CheckResult(
        name="pronoun_deslop",
        passed=not errors,
        errors=errors,
        details={"counts": counts},
    )


def check_banned_phrases(html_text: str) -> CheckResult:
    errors: list[str] = []
    visible = _html_to_visible_text(
        html_text, strip_code=True, strip_urls=True, preserve_boundaries=True
    )
    extra_fields = _extract_attr_and_figcaption_texts(html_text, strip_code=True, strip_urls=True)

    counts: dict[str, int] = {}
    for label, pattern in BANNED_PHRASE_PATTERNS:
        hits = list(re.finditer(pattern, visible, re.IGNORECASE))
        counts[label] = len(hits)
        for m in hits[:5]:
            errors.append(f"Banned phrase '{label}' in visible text: '...{_snippet(visible, m.start(), m.end())}...'")
        for src, txt in extra_fields:
            for m in re.finditer(pattern, txt, re.IGNORECASE):
                counts[label] += 1
                if len(errors) < 40:
                    errors.append(f"Banned phrase '{label}' in {src}: '...{_snippet(txt, m.start(), m.end())}...'")

    return CheckResult(
        name="banned_phrases",
        passed=not errors,
        errors=errors,
        details={"counts": counts},
    )


def _walk_json_keys(obj: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            flat[key_path] = v
            flat.update(_walk_json_keys(v, key_path))
    return flat


def _find_first_number(
    flat: dict[str, Any], candidate_suffixes: tuple[str, ...], min_val: float | None = None
) -> float | None:
    for suffix in candidate_suffixes:
        for k, v in flat.items():
            if (k == suffix or k.endswith(f".{suffix}")) and isinstance(v, (int, float)) and not isinstance(v, bool):
                val = float(v)
                if min_val is None or val >= min_val:
                    return val
    return None


def _count_patterns(val: int) -> list[str]:
    pats = [rf"(?<![\d,]){re.escape(f'{val:,}')}(?![\d,])", rf"(?<![\d,]){val}(?![\d,])"]
    if val >= 1_000_000:
        m2 = f"{val / 1e6:.2f}"
        m1 = f"{val / 1e6:.1f}"
        pats.append(rf"(?<![\d.]){re.escape(m2)}\s*M\b")
        pats.append(rf"(?<![\d.]){re.escape(m1)}\s*M\b")
    elif val >= 1_000:
        k1 = f"{val / 1e3:.1f}"
        pats.append(rf"(?<![\d.]){re.escape(k1)}\s*k\b")
    return pats


def check_fresh_data(html_text: str, eda_summary_path: Path | None) -> CheckResult:
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}

    if eda_summary_path is None or not eda_summary_path.is_file():
        warnings.append(
            f"EDA summary file not found ({eda_summary_path}); skipping exact fresh-count comparison."
        )
        return CheckResult(name="fresh_data", passed=True, warnings=warnings, details={"skipped": True})

    try:
        eda = json.loads(eda_summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CheckResult(
            name="fresh_data",
            passed=False,
            errors=[f"Failed to parse {eda_summary_path}: {exc}"],
        )

    tab2_html = _extract_tab_html(html_text, "tab-ingestion")
    tab4_html = _extract_tab_html(html_text, "tab-model")
    if tab2_html is None:
        errors.append("Missing #tab-ingestion section for fresh-data verification.")
    if tab4_html is None:
        errors.append("Missing #tab-model section for fresh-data verification.")
    if errors:
        return CheckResult(name="fresh_data", passed=False, errors=errors)

    tab2_txt = _norm_minus(_html_to_visible_text(tab2_html, strip_code=False, strip_urls=True))
    tab4_txt = _norm_minus(_html_to_visible_text(tab4_html, strip_code=False, strip_urls=True))

    # 1. Assert stale 49.4h markers are absent from #tab-ingestion
    for pat in STALE_TAB2_MARKERS:
        m = re.search(pat, tab2_txt, re.IGNORECASE)
        if m:
            errors.append(
                f"Stale Tab 2 marker matched '{m.group(0)}': '...{_snippet(tab2_txt, m.start(), m.end())}...'."
            )

    # 2. Assert #tab-ingestion contains updated archive counts matching live_eda_summary.json
    flat = _walk_json_keys(eda)
    hours = _find_first_number(
        flat,
        ("archive_hours", "duration_hours", "window_hours", "span_hours", "hours"),
        min_val=50.0,
    )
    total_rfqs = _find_first_number(
        flat,
        ("stored_rfqs", "total_rfqs", "rfq_requests_rows", "n_rfq_requests", "rfq_requests"),
        min_val=1_000_000.0,
    )
    total_trades = _find_first_number(
        flat,
        ("unique_trades", "total_trades", "rfq_trades_rows", "n_trades", "trades"),
        min_val=1_000.0,
    )
    settled_trades = _find_first_number(
        flat,
        ("settled_trades", "n_settled_trades", "trades_settled", "settled_count"),
        min_val=1_000.0,
    )
    details["extracted_eda"] = {
        "hours": hours,
        "total_rfqs": total_rfqs,
        "total_trades": total_trades,
        "settled_trades": settled_trades,
    }

    if hours is not None:
        hour_cands = {
            f"{hours:.2f}",
            f"{hours:.1f}",
            f"{hours:.0f}",
        }
        if not any(re.search(rf"(?<![\d.]){re.escape(hc)}\s*(?:h|hours?|-hour)\b", tab2_txt, re.I) for hc in hour_cands):
            errors.append(f"#tab-ingestion missing updated archive hours ({sorted(hour_cands)}h) from {eda_summary_path.name}.")
    else:
        warnings.append("Could not infer archive hours field from live_eda_summary.json.")

    for label, val in (
        ("total_rfqs", total_rfqs),
        ("total_trades", total_trades),
        ("settled_trades", settled_trades),
    ):
        if val is not None:
            pats = _count_patterns(int(round(val)))
            if not any(re.search(p, tab2_txt) for p in pats):
                errors.append(
                    f"#tab-ingestion missing updated {label}={int(round(val)):,} from {eda_summary_path.name}."
                )

    # 3. Assert #tab-model reflects updated 144h+ same-game validation rather than stale 49.4h counts
    if re.search(r"\b49\.4\s*h\b", tab4_txt, re.IGNORECASE):
        errors.append("#tab-model still references stale 49.4h window.")

    t4_sg = eda.get("tab4_live_same_game_validation")
    if isinstance(t4_sg, dict) and isinstance(t4_sg.get("n_clean"), (int, float)) and not isinstance(t4_sg.get("n_clean"), bool):
        val_n = float(t4_sg["n_clean"])
    else:
        val_n = _find_first_number(
            flat,
            (
                "same_game_validation_n",
                "validation_n",
                "n_same_game_trades",
                "n_validation",
                "same_game_trades_n",
                "live_validation_n",
                "n_clean",
                "n_total_2leg_same_game",
            ),
            min_val=100.0,
        )
    details["extracted_eda"]["tab4_validation_n"] = val_n

    has_updated_hours_tab4 = bool(
        re.search(r"\b14[4-9](?:\.\d+)?\s*(?:h|hours?|-hour)\b", tab4_txt, re.IGNORECASE)
        or (
            hours is not None
            and any(
                re.search(rf"(?<![\d.]){re.escape(hc)}\s*(?:h|hours?|-hour)\b", tab4_txt, re.I)
                for hc in {f"{hours:.2f}", f"{hours:.1f}", f"{hours:.0f}"}
            )
        )
    )
    if not has_updated_hours_tab4:
        errors.append("#tab-model does not reference updated 144h+ archive window.")

    if val_n is not None:
        val_n_int = int(round(val_n))
        pats = _count_patterns(val_n_int)
        if not any(re.search(p, tab4_txt) for p in pats):
            errors.append(
                f"#tab-model missing updated same-game validation sample count n={val_n_int:,} from {eda_summary_path.name}."
            )
    elif re.search(r"\bn\s*=\s*410\b", tab4_txt, re.IGNORECASE) and not has_updated_hours_tab4:
        errors.append("#tab-model relies only on stale n=410 validation sample without 144h+ update.")

    return CheckResult(
        name="fresh_data",
        passed=not errors,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def _num_regex_variants(val: float, kind: str) -> list[str]:
    """Build strict boundary regexes matching formatted numbers in HTML text."""
    if kind == "usd":
        neg = val < 0
        sign = r"-\s*" if neg else r"\+?\s*"
        mag = f"{abs(val):,.2f}"
        mag_int = f"{round(abs(val)):,}"
        return [
            rf"{sign}\${re.escape(mag)}(?!\d)",
            rf"{sign}\${re.escape(mag_int)}(?![\d]|\.\d)",
        ]
    if kind == "cents":
        sign = r"\+" if val > 0 else (r"-" if val < 0 else r"[+\-]?")
        mag = f"{abs(val):.2f}"
        return [rf"{sign}{re.escape(mag)}\s*(?:¢|cents?|c/sh|¢/sh)?(?![\d]|\.\d)"]
    if kind == "int":
        iv = int(round(val))
        return [rf"(?<![\d,.]){re.escape(f'{iv:,}')}(?![\d,])"]
    if kind == "shares":
        iv = int(round(val))
        f2 = f"{val:,.2f}"
        f1 = f"{val:,.1f}"
        return [
            rf"(?<![\d,.]){re.escape(f2)}(?![\d])",
            rf"(?<![\d,.]){re.escape(f1)}(?![\d])",
            rf"(?<![\d,.]){re.escape(f'{iv:,}')}(?![\d,])",
        ]
    if kind == "pct":
        sign = r"\+" if val > 0 else (r"-" if val < 0 else r"[+\-]?")
        mag = f"{abs(val):.2f}"
        return [rf"{sign}{re.escape(mag)}\s*%"]
    if kind == "sharpe":
        sign = r"\+" if val > 0 else (r"-" if val < 0 else r"[+\-]?")
        mag = f"{abs(val):.2f}"
        return [rf"{sign}{re.escape(mag)}(?![\d]|\.\d)"]
    raise ValueError(f"Unknown kind: {kind}")


def _matches_any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def _extract_tables(html_fragment: str) -> list[tuple[list[str], list[list[str]]]]:
    tables: list[tuple[list[str], list[list[str]]]] = []
    no_scripts = _strip_blocks(html_fragment, strip_code=False)
    for tbl in re.findall(r"<table\b[^>]*>(.*?)</table>", no_scripts, flags=re.DOTALL | re.IGNORECASE):
        rows: list[list[str]] = []
        for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", tbl, flags=re.DOTALL | re.IGNORECASE):
            cells = [
                _norm_minus(_collapse_ws(html_lib.unescape(re.sub(r"<[^>]+>", " ", c))))
                for c in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", tr, flags=re.DOTALL | re.IGNORECASE)
            ]
            if cells:
                rows.append(cells)
        if rows:
            tables.append((rows[0], rows[1:]))
    return tables


def _parse_float_token(token: str) -> float | None:
    cleaned = _norm_minus(token).replace(",", "").replace("$", "").replace("%", "").replace("¢", "").strip()
    m = re.search(r"([+\-]?\d+(?:\.\d+)?)", cleaned)
    return float(m.group(1)) if m else None


def _extract_paper_metrics_from_tab7(tab7_html: str) -> tuple[dict[str, float], list[str]]:
    errors: list[str] = []
    metrics: dict[str, float] = {}
    tables = _extract_tables(tab7_html)

    # 1. Extract from Unified / Side-by-side tables inside #tab-paper using column headers
    for headers, data_rows in tables:
        h_lower = [h.lower() for h in headers]
        paper_col: int | None = None
        for idx, h in enumerate(h_lower):
            if "paper" in h:
                paper_col = idx
                break
        if paper_col is None and len(h_lower) >= 2 and h_lower[0] == "metric" and h_lower[1] == "value":
            paper_col = 1
        if paper_col is None:
            continue

        for cells in data_rows:
            if len(cells) <= paper_col:
                continue
            label = cells[0].lower()
            val_cell = cells[paper_col]

            def _record(key: str, val: float | None, tol: float = 0.05) -> None:
                if val is None:
                    return
                if key in metrics and abs(metrics[key] - val) > tol:
                    errors.append(
                        f"#tab-paper table mismatch for Paper {key}: {metrics[key]} vs {val}."
                    )
                else:
                    metrics[key] = val

            if "executed fills" in label:
                _record("executed", _parse_float_token(val_cell), tol=0.5)
            elif "settled / open fills" in label:
                m = re.match(r"(\d[\d,]*)\s*/\s*(\d[\d,]*)", val_cell)
                if m:
                    _record("settled", float(m.group(1).replace(",", "")), tol=0.5)
            elif "total volume" in label and "shares" in label:
                _record("shares", _parse_float_token(val_cell), tol=0.5)
            elif "total volume" in label and "notional" in label:
                _record("notional", _parse_float_token(val_cell), tol=0.5)
            elif "expected ev" in label and "share" in label:
                _record("ev_per_share", _parse_float_token(val_cell), tol=0.02)
            elif "realized / total mtm" in label:
                parts = val_cell.split("/")
                _record("realized_pnl", _parse_float_token(parts[0]), tol=0.05)
            elif "roi on $50" in label:
                parts = val_cell.split("/")
                _record("roi", _parse_float_token(parts[0]), tol=0.02)
            elif "realized sharpe" in label:
                parts = val_cell.split("/")
                _record("sharpe", _parse_float_token(parts[0]), tol=0.02)

    # 2. Check Tab 7 stat-strip consistency against Tab 7 tables
    tab7_txt = _norm_minus(_html_to_visible_text(tab7_html, strip_code=False, strip_urls=True))

    # Fallback prose extraction if any metric was not found in tables
    if "settled" not in metrics:
        m = re.search(r"holds\s+(\d[\d,]*)\s+settled\s+and\s+(\d[\d,]*)\s+open", tab7_txt, re.I)
        if m:
            metrics["settled"] = float(m.group(1).replace(",", ""))
    if "executed" not in metrics and "settled" in metrics:
        m = re.search(r"(\d[\d,]*)\s+settled\s+and\s+(\d[\d,]*)\s+open", tab7_txt, re.I)
        if m:
            metrics["executed"] = float(m.group(1).replace(",", "")) + float(m.group(2).replace(",", ""))

    required_keys = (
        "realized_pnl",
        "ev_per_share",
        "executed",
        "settled",
        "shares",
        "notional",
        "roi",
        "sharpe",
    )
    missing = [k for k in required_keys if k not in metrics]
    if missing:
        errors.append(f"Could not extract Paper headline metric(s) from #tab-paper: {', '.join(missing)}.")
        return metrics, errors

    # Verify Tab 7 visible text (including stat-strip) contains consistent values for all extracted Paper metrics
    for key, kind in (
        ("realized_pnl", "usd"),
        ("ev_per_share", "cents"),
        ("executed", "int"),
        ("settled", "int"),
        ("shares", "shares"),
        ("notional", "usd"),
        ("roi", "pct"),
        ("sharpe", "sharpe"),
    ):
        if not _matches_any(_num_regex_variants(metrics[key], kind), tab7_txt):
            errors.append(f"#tab-paper internal inconsistency for Paper {key}={metrics[key]}.")

    return metrics, errors


def _extract_loss_forensics_from_tab6(tab6_html: str) -> tuple[dict[str, float], list[str]]:
    errors: list[str] = []
    forensics: dict[str, float] = {}
    tab6_txt = _norm_minus(_html_to_visible_text(tab6_html, strip_code=False, strip_urls=True))

    patterns = (
        ("leak_pre5m", r"Leak\s*#1[^$]{0,60}?([+\-]?\s*\$[\d,]+(?:\.\d+)?)"),
        ("leak_jump4c", r"Leak\s*#2[^$]{0,60}?([+\-]?\s*\$[\d,]+(?:\.\d+)?)"),
        ("filtered_5m_4c", r"Filtered\s+Estimate\s*\([^)]*\)[^$]{0,40}?([+\-]?\s*\$[\d,]+(?:\.\d+)?)"),
    )
    for key, pat in patterns:
        m = re.search(pat, tab6_txt, flags=re.IGNORECASE)
        if m:
            val = _parse_float_token(m.group(1))
            if val is not None:
                forensics[key] = round(val, 2)

    missing = [k for k, _ in patterns if k not in forensics]
    if missing:
        errors.append(f"Could not extract loss forensics metric(s) from #tab-backtest: {', '.join(missing)}.")

    return forensics, errors


def check_cross_tab_consistency(
    html_text: str,
    backtest_path: Path,
    sweeps_path: Path | None = DEFAULT_SWEEPS,
) -> CheckResult:
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}

    if not backtest_path.is_file():
        return CheckResult(
            name="cross_tab_consistency",
            passed=False,
            errors=[f"Missing backtest JSON: {backtest_path}"],
        )

    bt = json.loads(backtest_path.read_text(encoding="utf-8"))
    m7 = bt["strategies"]["m7"]["summary"]
    m7_counts = m7["counts"]

    expected_m7 = {
        "realized_pnl": ("usd", round(float(m7["realized_pnl_usd"]), 2)),
        "ev_per_share": ("cents", round(float(m7["ev_per_share_all_cents"]), 2)),
        "shares": ("shares", round(float(m7["total_volume_shares"]), 2)),
        "notional": ("usd", round(float(m7["total_volume_notional_usd"]), 2)),
        "executed": ("int", float(m7_counts["executed"])),
        "settled": ("int", float(m7["settled_fills"])),
        "roi": ("pct", round(float(m7["roi_realized_bankroll_pct"]), 2)),
        "sharpe": ("sharpe", round(float(m7["sharpe_per_fill"]), 2)),
    }
    details["expected_m7"] = {k: v for k, (_, v) in expected_m7.items()}

    tab_texts: dict[str, str] = {}
    tab_raw: dict[str, str] = {}
    for tid in ("tab-overview", "tab-risk", "tab-backtest", "tab-paper"):
        sec = _extract_tab_html(html_text, tid)
        if sec is None:
            errors.append(f"Missing required section #{tid}.")
        else:
            tab_raw[tid] = sec
            tab_texts[tid] = _norm_minus(_html_to_visible_text(sec, strip_code=False, strip_urls=True))

    if errors:
        return CheckResult(name="cross_tab_consistency", passed=False, errors=errors, details=details)

    # 1. Verify M7 replay metrics appear consistently across Tabs 1, 5, 6, 7
    for tid in ("tab-overview", "tab-risk", "tab-backtest", "tab-paper"):
        txt = tab_texts[tid]
        missing_m7: list[str] = []
        for metric_name, (kind, val) in expected_m7.items():
            if not _matches_any(_num_regex_variants(val, kind), txt):
                missing_m7.append(f"{metric_name}={val}")
        if not re.search(r"EV\s*/\s*sh|EV\s*/\s*share|Expected\s+EV", txt, re.IGNORECASE):
            missing_m7.append("EV/sh label")
        if not re.search(r"\bSharpe\b", txt, re.IGNORECASE):
            missing_m7.append("Sharpe label")
        if not re.search(r"\bROI\b", txt, re.IGNORECASE):
            missing_m7.append("ROI label")
        if missing_m7:
            errors.append(f"#{tid} missing/mismatched M7 replay metric(s): {', '.join(missing_m7)}.")

    # 2. Extract Paper headline metrics from Tab 7 and verify against Tab 1 & Tab 5
    paper_metrics, p_errs = _extract_paper_metrics_from_tab7(tab_raw["tab-paper"])
    errors.extend(p_errs)
    details["extracted_paper_tab7"] = paper_metrics

    if not p_errs:
        tab1_txt = tab_texts["tab-overview"]
        # Tab 1 must show matching Paper headline metrics (realized_pnl, ev_per_share, executed, settled, roi, sharpe;
        # and if shares/notional are shown in Live Paper context, they must match)
        for key, kind in (
            ("realized_pnl", "usd"),
            ("ev_per_share", "cents"),
            ("executed", "int"),
            ("settled", "int"),
            ("roi", "pct"),
            ("sharpe", "sharpe"),
        ):
            if not _matches_any(_num_regex_variants(paper_metrics[key], kind), tab1_txt):
                errors.append(
                    f"#tab-overview missing or mismatched Paper {key}={paper_metrics[key]} (from #tab-paper)."
                )

        # Check Live Paper context in Tab 1 for any contradictory shares/notional/PnL
        m_lp1 = re.search(r"Live\s+Paper\b.{0,220}", tab1_txt, re.IGNORECASE)
        if m_lp1:
            lp_snip = m_lp1.group(0)
            m_sh = re.search(r"([\d,]+(?:\.\d+)?)\s*(?:sh|shares)\b", lp_snip, re.IGNORECASE)
            if m_sh:
                sh_val = float(m_sh.group(1).replace(",", ""))
                if abs(sh_val - paper_metrics["shares"]) > 1.0:
                    errors.append(
                        f"#tab-overview Live Paper shares ({sh_val}) contradicts #tab-paper ({paper_metrics['shares']})."
                    )
            m_not = re.search(r"\$([\d,]+(?:\.\d+)?)\s*notional\b", lp_snip, re.IGNORECASE)
            if m_not:
                not_val = float(m_not.group(1).replace(",", ""))
                if abs(not_val - paper_metrics["notional"]) > 1.0:
                    errors.append(
                        f"#tab-overview Live Paper notional (${not_val}) contradicts #tab-paper (${paper_metrics['notional']})."
                    )

        # Tab 5: verify Live Paper EV/sh, ROI, and Sharpe match Tab 7 and check any Live Paper table column for contradictions
        tab5_txt = tab_texts["tab-risk"]
        for key, kind in (
            ("ev_per_share", "cents"),
            ("roi", "pct"),
            ("sharpe", "sharpe"),
        ):
            if not _matches_any(_num_regex_variants(paper_metrics[key], kind), tab5_txt):
                errors.append(
                    f"#tab-risk missing or mismatched Paper {key}={paper_metrics[key]} (from #tab-paper)."
                )

        for headers, data_rows in _extract_tables(tab_raw["tab-risk"]):
            h_lower = [h.lower() for h in headers]
            paper_col: int | None = None
            for idx, h in enumerate(h_lower):
                if "paper" in h:
                    paper_col = idx
                    break
            if paper_col is None:
                continue
            for cells in data_rows:
                if len(cells) <= paper_col:
                    continue
                row_label = cells[0].lower()
                val_str = cells[paper_col]
                if "expected ev" in row_label:
                    ev_val = _parse_float_token(val_str)
                    if ev_val is not None and abs(ev_val - paper_metrics["ev_per_share"]) > 0.02:
                        errors.append(
                            f"#tab-risk table Paper EV/sh ({ev_val}) contradicts #tab-paper ({paper_metrics['ev_per_share']})."
                        )
                elif "realized" in row_label and ("p&l" in row_label or "pnl" in row_label):
                    pnl_val = _parse_float_token(val_str)
                    if pnl_val is not None and abs(pnl_val - paper_metrics["realized_pnl"]) > 0.05:
                        errors.append(
                            f"#tab-risk table Paper realized P&L ({pnl_val}) contradicts #tab-paper ({paper_metrics['realized_pnl']})."
                        )
                elif "roi" in row_label and "50k" in row_label:
                    roi_val = _parse_float_token(val_str.split("/")[0])
                    if roi_val is not None and abs(roi_val - paper_metrics["roi"]) > 0.02:
                        errors.append(
                            f"#tab-risk table Paper ROI ({roi_val}%) contradicts #tab-paper ({paper_metrics['roi']}%)."
                        )
                elif "sharpe" in row_label:
                    sh_val = _parse_float_token(val_str.split("/")[0])
                    if sh_val is not None and abs(sh_val - paper_metrics["sharpe"]) > 0.02:
                        errors.append(
                            f"#tab-risk table Paper Sharpe ({sh_val}) contradicts #tab-paper ({paper_metrics['sharpe']})."
                        )
                elif "shares" in row_label:
                    sh_val = _parse_float_token(val_str)
                    if sh_val is not None and abs(sh_val - paper_metrics["shares"]) > 1.0:
                        errors.append(
                            f"#tab-risk table Paper shares ({sh_val}) contradicts #tab-paper ({paper_metrics['shares']})."
                        )
                elif "notional" in row_label:
                    not_val = _parse_float_token(val_str)
                    if not_val is not None and abs(not_val - paper_metrics["notional"]) > 1.0:
                        errors.append(
                            f"#tab-risk table Paper notional ({not_val}) contradicts #tab-paper (${paper_metrics['notional']})."
                        )

    # 3. Verify Tab 1 TL;DR loss forensics match Tab 6 (#tab-backtest)
    forensics, f_errs = _extract_loss_forensics_from_tab6(tab_raw["tab-backtest"])
    errors.extend(f_errs)
    details["extracted_loss_forensics_tab6"] = forensics
    if not f_errs:
        tab1_txt = tab_texts["tab-overview"]
        missing_lf: list[str] = []
        for lf_key, lf_val in forensics.items():
            if not _matches_any(_num_regex_variants(lf_val, "usd"), tab1_txt):
                missing_lf.append(f"{lf_key}={lf_val}")
        if missing_lf:
            errors.append(
                f"#tab-overview TL;DR missing/mismatched Tab 6 loss forensics: {', '.join(missing_lf)}."
            )

    # 4. Verify Tab 5 (#tab-risk) reflects desk_sweeps.json $500k Asym saturation metrics
    if sweeps_path is not None and sweeps_path.is_file():
        sw = json.loads(sweeps_path.read_text(encoding="utf-8"))
        asym_rows = sw.get("capital_saturation_asym") or []
        row_500k = next((r for r in asym_rows if float(r.get("initial_cash", 0.0)) == 500_000.0), None)
        if row_500k is None and asym_rows:
            row_500k = max(asym_rows, key=lambda r: float(r.get("initial_cash", 0.0)))
        if row_500k is not None and float(sw.get("duration_hours", 0.0)) > 0.0:
            dur_days = float(sw["duration_hours"]) / 24.0
            s500 = row_500k["summary"]
            exp_all_500 = round(float(s500["exp_pnl_all_usd"]), 2)
            exp_day_500 = exp_all_500 / dur_days
            util_500 = float(s500["peak_exec_locked_usd"]) / float(row_500k["initial_cash"]) * 100.0
            details["expected_saturation_500k"] = {
                "exp_pnl_all_usd": exp_all_500,
                "exp_per_day_usd": round(exp_day_500, 2),
                "peak_exec_util_pct": round(util_500, 2),
            }
            tab5_txt = tab_texts["tab-risk"]
            has_edge_500 = _matches_any(_num_regex_variants(exp_all_500, "usd"), tab5_txt) or _matches_any(
                _num_regex_variants(exp_day_500, "usd"), tab5_txt
            )
            if not has_edge_500:
                errors.append(
                    f"#tab-risk missing $500k Asym saturation expected edge (${exp_all_500:,.2f} / ${exp_day_500:,.0f}/day) from {sweeps_path.name}."
                )
            util_pats = [
                rf"(?<![\d.]){re.escape(f'{util_500:.1f}')}\s*%",
                rf"(?<![\d.]){re.escape(f'{util_500:.2f}')}\s*%",
            ]
            if not _matches_any(util_pats, tab5_txt):
                errors.append(
                    f"#tab-risk missing $500k Asym peak executed utilization ({util_500:.1f}%) from {sweeps_path.name}."
                )

    return CheckResult(
        name="cross_tab_consistency",
        passed=not errors,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_baseline_immutability(
    backtest_path: Path,
    sweeps_path: Path,
    manifest_path: Path | None = None,
    record_manifest: bool = False,
) -> CheckResult:
    errors: list[str] = []
    warnings: list[str] = []
    hashes: dict[str, Any] = {}

    for label, path in (("desk_backtest", backtest_path), ("desk_sweeps", sweeps_path)):
        if not path.is_file():
            errors.append(f"Missing baseline file: {path}")
        else:
            st = path.stat()
            hashes[label] = {
                "path": str(path),
                "sha256": _sha256_file(path),
                "size_bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            }

    if backtest_path.is_file():
        try:
            bt = json.loads(backtest_path.read_text(encoding="utf-8"))
            dur_h = (bt["end_ns"] - bt["start_ns"]) / 3.6e12
            m7 = bt["strategies"]["m7"]["summary"]
            executed = int(m7["counts"]["executed"])
            settled = int(m7["settled_fills"])
            realized = round(float(m7["realized_pnl_usd"]), 2)
            exp_all = round(float(m7["exp_pnl_all_usd"]), 2)
            exp_set = round(float(m7["exp_pnl_settled_usd"]), 2)
            hashes["desk_backtest"]["invariants"] = {
                "duration_hours": round(dur_h, 4),
                "m7_executed": executed,
                "m7_settled": settled,
                "m7_realized_pnl_usd": realized,
            }
            if abs(dur_h - 124.0) > 0.1:
                errors.append(f"desk_backtest.json duration changed: {dur_h:.2f}h (expected ~124.0h).")
            if executed != 286:
                errors.append(f"desk_backtest.json M7 executed fills changed: {executed} (expected 286).")
            if settled != 175:
                errors.append(f"desk_backtest.json M7 settled fills changed: {settled} (expected 175).")
            if realized != -2242.60:
                errors.append(f"desk_backtest.json M7 realized_pnl_usd changed: {realized} (expected -2242.60).")
            if exp_all != 915.96 or exp_set != 723.42:
                errors.append(
                    f"desk_backtest.json M7 expected PnL changed: all={exp_all}, settled={exp_set} (expected 915.96 / 723.42)."
                )
        except Exception as exc:
            errors.append(f"Failed validating desk_backtest.json invariants: {exc}")

    if sweeps_path.is_file():
        try:
            sw = json.loads(sweeps_path.read_text(encoding="utf-8"))
            dur_sw = float(sw.get("duration_hours", 0.0))
            if abs(dur_sw - 124.0) > 0.1:
                errors.append(f"desk_sweeps.json duration_hours changed: {dur_sw:.2f}h (expected ~124.0h).")
            for k in ("base_edge_sweep", "capital_saturation_flat", "capital_saturation_asym"):
                if not sw.get(k):
                    errors.append(f"desk_sweeps.json missing non-empty '{k}'.")
        except Exception as exc:
            errors.append(f"Failed validating desk_sweeps.json invariants: {exc}")

    if record_manifest and manifest_path is not None and not errors:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    elif manifest_path is not None:
        if not manifest_path.is_file():
            warnings.append(f"Baseline manifest {manifest_path} does not exist yet.")
        else:
            try:
                expected_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for label in ("desk_backtest", "desk_sweeps"):
                    if label in expected_manifest and label in hashes:
                        exp_sha = expected_manifest[label].get("sha256")
                        cur_sha = hashes[label]["sha256"]
                        if exp_sha and cur_sha != exp_sha:
                            errors.append(
                                f"{label} SHA-256 mismatch: got {cur_sha}, expected {exp_sha}."
                            )
                        exp_mtime = expected_manifest[label].get("mtime_ns")
                        if exp_mtime and hashes[label]["mtime_ns"] != exp_mtime:
                            warnings.append(f"{label} mtime_ns changed (SHA-256 unchanged).")
            except Exception as exc:
                errors.append(f"Failed reading baseline manifest {manifest_path}: {exc}")

    return CheckResult(
        name="baseline_immutability",
        passed=not errors,
        errors=errors,
        warnings=warnings,
        details=hashes,
    )


def check_daemon_liveness(
    health_url: str = DEFAULT_HEALTH_URL,
    require_daemon: bool = False,
) -> CheckResult:
    errors: list[str] = []
    warnings: list[str] = []
    pids: list[int] = []
    pgrep_error: str | None = None
    my_pid = os.getpid()
    parent_pid = os.getppid()

    try:
        proc = subprocess.run(
            ["pgrep", "-af", "[r]un_paper_desk.py"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        for line in proc.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if not parts or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            cmd = parts[1] if len(parts) > 1 else ""
            if pid in (my_pid, parent_pid) or "verify_html_report" in cmd:
                continue
            pids.append(pid)
    except Exception as exc:
        pgrep_error = str(exc)

    http_ok = False
    http_status: int | None = None
    http_error: str | None = None
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            http_status = int(resp.status)
            http_ok = 200 <= http_status < 400
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        http_error = str(exc)

    alive = bool(pids) or http_ok
    if not alive:
        msg = (
            f"run_paper_desk.py daemon not detected dynamically "
            f"(pgrep_pids={pids}, http_error={http_error or 'n/a'})."
        )
        if require_daemon:
            errors.append(msg)
        else:
            warnings.append(msg)

    return CheckResult(
        name="daemon_liveness",
        passed=not errors,
        errors=errors,
        warnings=warnings,
        details={
            "alive": alive,
            "pids": pids,
            "pgrep_error": pgrep_error,
            "health_url": health_url,
            "http_ok": http_ok,
            "http_status": http_status,
            "http_error": http_error,
        },
    )


def check_structural_integrity(html_text: str) -> CheckResult:
    errors: list[str] = []
    warnings: list[str] = []

    # 1. All 7 tab panels
    present_tabs = [tid for tid in EXPECTED_TABS if _extract_tab_html(html_text, tid) is not None]
    missing_tabs = [tid for tid in EXPECTED_TABS if tid not in present_tabs]
    for tid in missing_tabs:
        errors.append(f"Missing required tab panel <section id='{tid}'>.")
    for tid in present_tabs:
        m = re.search(rf'<section\b[^>]*\bid\s*=\s*["\']{re.escape(tid)}["\'][^>]*>', html_text, re.I)
        if m and not re.search(r'\bclass\s*=\s*["\'][^"\']*\bpanel\b', m.group(0), re.I):
            errors.append(f"Section #{tid} is missing 'panel' CSS class.")

    # 2. All embedded PNG images decode cleanly
    png_count = 0
    for m in re.finditer(r"<img\b([^>]*)>", html_text, flags=re.DOTALL | re.IGNORECASE):
        attrs = m.group(1)
        m_src = re.search(r'\bsrc\s*=\s*(["\'])(.*?)\1', attrs, flags=re.DOTALL | re.IGNORECASE)
        src = m_src.group(2).strip() if m_src else ""
        if not src:
            # Allow empty modal placeholder e.g. lightboxImg
            if re.search(r'\bid\s*=\s*["\']lightboxImg["\']', attrs, re.I):
                continue
            errors.append(f"<img> tag has empty src attribute: <img {attrs[:80]}>")
            continue
        if src.startswith("data:image/png;base64,"):
            b64_payload = re.sub(r"\s+", "", src[len("data:image/png;base64,") :])
            try:
                raw = base64.b64decode(b64_payload, validate=True)
            except (binascii.Error, ValueError) as exc:
                errors.append(f"Invalid base64 PNG data URI #{png_count + 1}: {exc}")
                continue
            if not raw.startswith(PNG_MAGIC):
                errors.append(f"Decoded data:image/png #{png_count + 1} lacks PNG magic header.")
                continue
            png_count += 1
        elif src.startswith("data:image/svg+xml"):
            continue
        else:
            errors.append(f"Unexpected non-PNG/non-SVG <img> src: {src[:80]}")

    if png_count == 0:
        warnings.append("Zero base64 PNG <img> elements found.")

    # 3. EXP_DATA JSON parses cleanly
    ok_exp, exp_val, err_exp = _parse_js_assigned_json(html_text, "EXP_DATA")
    if not ok_exp:
        errors.append(err_exp or "Failed parsing EXP_DATA.")
    elif not exp_val:
        errors.append("EXP_DATA JSON is empty.")

    # 4. Mermaid sources / blocks non-empty
    mermaid_count = 0
    has_mermaid_var = bool(re.search(r"(?:const|let|var)\s+MERMAID_SRCS\s*=", html_text))
    if has_mermaid_var:
        ok_merm, merm_val, err_merm = _parse_js_assigned_json(html_text, "MERMAID_SRCS")
        if not ok_merm:
            errors.append(err_merm or "Failed parsing MERMAID_SRCS.")
        elif not isinstance(merm_val, dict) or not merm_val:
            errors.append("MERMAID_SRCS must be a non-empty JSON object.")
        else:
            for host_id, diagram_src in merm_val.items():
                if not isinstance(diagram_src, str) or not diagram_src.strip():
                    errors.append(f"MERMAID_SRCS['{host_id}'] is empty.")
                elif not re.search(rf'\bid\s*=\s*["\']{re.escape(str(host_id))}["\']', html_text):
                    errors.append(f"MERMAID_SRCS host element id='{host_id}' not found in HTML.")
                else:
                    mermaid_count += 1
    else:
        # Check inline <div class="mermaid"> blocks if MERMAID_SRCS JS object is absent
        inline_merms = re.findall(
            r'<div\b[^>]*class\s*=\s*["\'](?:[^"\']*\s)?mermaid(?:\s[^"\']*)?["\'][^>]*>(.*?)</div>',
            html_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not inline_merms:
            errors.append("No Mermaid blocks or MERMAID_SRCS found.")
        else:
            for idx, body in enumerate(inline_merms, 1):
                if not _collapse_ws(re.sub(r"<[^>]+>", " ", body)):
                    errors.append(f"Inline Mermaid block #{idx} is empty.")
                else:
                    mermaid_count += 1

    # 5. Zero NaN, undefined, or raw Python None leaks in visible table cells
    no_scripts = _strip_blocks(html_text, strip_code=False)
    leak_count = 0
    for cm in re.finditer(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", no_scripts, flags=re.DOTALL | re.IGNORECASE):
        cell_txt = _collapse_ws(html_lib.unescape(re.sub(r"<[^>]+>", " ", cm.group(1))))
        m_leak = re.search(r"\b(NaN|undefined|None)\b", cell_txt)
        if m_leak:
            leak_count += 1
            if leak_count <= 15:
                errors.append(f"Table cell leak '{m_leak.group(1)}': '{cell_txt[:100]}'")

    return CheckResult(
        name="structural_integrity",
        passed=not errors,
        errors=errors,
        warnings=warnings,
        details={
            "tabs_present": present_tabs,
            "png_count": png_count,
            "exp_data_items": len(exp_val) if ok_exp and isinstance(exp_val, (list, dict)) else 0,
            "mermaid_count": mermaid_count,
            "table_leak_count": leak_count,
        },
    )


def verify_html_report(
    html_path: Path = DEFAULT_HTML,
    backtest_path: Path = DEFAULT_BACKTEST,
    sweeps_path: Path = DEFAULT_SWEEPS,
    eda_summary_path: Path | None = DEFAULT_EDA_SUMMARY,
    manifest_path: Path | None = None,
    record_manifest: bool = False,
    baseline_check_only: bool = False,
    health_url: str = DEFAULT_HEALTH_URL,
    require_daemon: bool = False,
    skip_daemon_check: bool = False,
) -> VerificationReport:
    checks: list[CheckResult] = []

    base_res = check_baseline_immutability(
        backtest_path=backtest_path,
        sweeps_path=sweeps_path,
        manifest_path=manifest_path,
        record_manifest=record_manifest,
    )
    checks.append(base_res)

    if not skip_daemon_check:
        daemon_res = check_daemon_liveness(health_url=health_url, require_daemon=require_daemon)
        checks.append(daemon_res)
        daemon_status = daemon_res.details
    else:
        daemon_status = {"skipped": True}

    if not baseline_check_only:
        if not html_path.is_file():
            checks.append(
                CheckResult(
                    name="html_file_exists",
                    passed=False,
                    errors=[f"HTML report file not found: {html_path}"],
                )
            )
        else:
            html_text = html_path.read_text(encoding="utf-8")
            checks.append(check_pronouns(html_text))
            checks.append(check_banned_phrases(html_text))
            checks.append(check_fresh_data(html_text, eda_summary_path))
            checks.append(check_cross_tab_consistency(html_text, backtest_path, sweeps_path=sweeps_path))
            checks.append(check_structural_integrity(html_text))

    passed = all(c.passed for c in checks)
    return VerificationReport(
        passed=passed,
        checks=checks,
        baseline_hashes=base_res.details,
        daemon_status=daemon_status,
    )


def _format_human_report(report: VerificationReport) -> str:
    lines: list[str] = []
    status = "PASS" if report.passed else "FAIL"
    lines.append(f"HTML Report Verification: {status}")
    for chk in report.checks:
        tag = "PASS" if chk.passed else "FAIL"
        lines.append(f"  [{tag}] {chk.name}")
        for w in chk.warnings:
            lines.append(f"    WARN: {w}")
        for e in chk.errors:
            lines.append(f"    FAIL: {e}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify poly_rfq_report.html quality, freshness, and consistency.")
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML, help="Path to poly_rfq_report.html")
    parser.add_argument("--backtest", type=Path, default=DEFAULT_BACKTEST, help="Path to desk_backtest.json")
    parser.add_argument("--sweeps", type=Path, default=DEFAULT_SWEEPS, help="Path to desk_sweeps.json")
    parser.add_argument("--eda-summary", type=Path, default=DEFAULT_EDA_SUMMARY, help="Path to live_eda_summary.json")
    parser.add_argument("--baseline-manifest", type=Path, default=None, help="Path to baseline SHA-256 manifest JSON")
    parser.add_argument("--record-baseline", action="store_true", help="Write baseline SHA-256 manifest JSON")
    parser.add_argument("--baseline-check-only", action="store_true", help="Run only baseline & daemon checks")
    parser.add_argument("--health-url", type=str, default=DEFAULT_HEALTH_URL, help="Paper desk health endpoint URL")
    parser.add_argument("--require-daemon", action="store_true", help="Fail if run_paper_desk.py is not alive")
    parser.add_argument("--skip-daemon-check", action="store_true", help="Skip dynamic daemon liveness check")
    parser.add_argument("--json", action="store_true", help="Print JSON diagnostics")
    args = parser.parse_args(argv)

    report = verify_html_report(
        html_path=args.html,
        backtest_path=args.backtest,
        sweeps_path=args.sweeps,
        eda_summary_path=args.eda_summary,
        manifest_path=args.baseline_manifest,
        record_manifest=args.record_baseline,
        baseline_check_only=args.baseline_check_only,
        health_url=args.health_url,
        require_daemon=args.require_daemon,
        skip_daemon_check=args.skip_daemon_check,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(_format_human_report(report))

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
