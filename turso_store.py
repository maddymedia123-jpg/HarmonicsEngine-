from __future__ import annotations

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
import requests
import streamlit as st

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_CHAT_URL = f"{OPENROUTER_BASE_URL}/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"

HORIZONS: List[str] = ["24H", "3D", "7D", "All"]
PKT_TZ = ZoneInfo("Asia/Karachi")
LOCAL_STORE_DIR = Path(".local_harmonics_store")


def _get_secret(key: str, default: str = "") -> str:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None:
                return str(val).strip()
    except Exception:
        pass
    return str(os.environ.get(key, default) or default).strip()


def turso_configured() -> bool:
    url = _get_secret("TURSO_DATABASE_URL", "")
    token = _get_secret("TURSO_AUTH_TOKEN", "")
    return bool(url and token)


def _ensure_local_dir() -> None:
    LOCAL_STORE_DIR.mkdir(parents=True, exist_ok=True)


def _read_json(name: str, default: Any) -> Any:
    _ensure_local_dir()
    p = LOCAL_STORE_DIR / f"{name}.json"
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        logging.warning("Could not read local storage file %s: %s", p, exc)
        return default


def _write_json(name: str, payload: Any) -> None:
    _ensure_local_dir()
    p = LOCAL_STORE_DIR / f"{name}.json"
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, default=str)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, p)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _warn_turso_write_failure() -> None:
    try:
        if st.session_state.get("_turso_write_warning_shown", False):
            return
        st.session_state._turso_write_warning_shown = True
        st.warning("A Turso write failed; local storage remains available for this app instance.")
    except Exception:
        return


def _turso_http_url() -> str:
    raw = _get_secret("TURSO_DATABASE_URL", "")
    if raw.startswith("libsql://"):
        raw = "https://" + raw[len("libsql://") :]
    return raw.rstrip("/")


def _exec_turso(statements: List[Dict[str, Any]]) -> bool:
    if not turso_configured():
        return False
    url = f"{_turso_http_url()}/v2/pipeline"
    token = _get_secret("TURSO_AUTH_TOKEN", "")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    requests_body = [
        {"type": "execute", "stmt": {"sql": s["sql"], "args": s.get("args", [])}}
        for s in statements
    ] + [{"type": "close"}]
    try:
        resp = requests.post(url, headers=headers, json={"requests": requests_body}, timeout=10)
        resp.raise_for_status()
        response_data = resp.json()
        for result in response_data.get("results", []):
            if result.get("type") == "error" or result.get("error"):
                logging.warning("Turso statement failed: %s", result.get("error", result))
                _warn_turso_write_failure()
                return False
        return True
    except Exception as exc:
        logging.warning("Turso write failed; local storage remains available: %s", exc)
        _warn_turso_write_failure()
        return False


def _query_turso(sql: str, args: Optional[List[Dict[str, Any]]] = None) -> Optional[List[Dict[str, Any]]]:
    if not turso_configured():
        return None
    url = f"{_turso_http_url()}/v2/pipeline"
    token = _get_secret("TURSO_AUTH_TOKEN", "")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    requests_body = [
        {"type": "execute", "stmt": {"sql": sql, "args": args or []}},
        {"type": "close"},
    ]
    try:
        resp = requests.post(url, headers=headers, json={"requests": requests_body}, timeout=10)
        resp.raise_for_status()
        response_data = resp.json()
        for item in response_data.get("results", []):
            if item.get("type") == "error" or item.get("error"):
                logging.warning("Turso query failed: %s", item.get("error", item))
                return None
            query_result = ((item.get("response") or {}).get("result")) or {}
            columns = [column.get("name", "") for column in query_result.get("cols", [])]
            rows = query_result.get("rows", [])
            decoded_rows = []
            for row in rows:
                decoded = [
                    cell.get("value") if isinstance(cell, dict) else cell
                    for cell in row
                ]
                decoded_rows.append(
                    {columns[index]: value for index, value in enumerate(decoded) if index < len(columns)}
                )
            return decoded_rows
        return []
    except Exception as exc:
        logging.warning("Turso query failed; local storage remains available: %s", exc)
        return None


def init_storage() -> None:
    _ensure_local_dir()
    _exec_turso(
        [
            {"sql": "CREATE TABLE IF NOT EXISTS active_trades (id TEXT PRIMARY KEY, payload TEXT)"},
            {"sql": "CREATE TABLE IF NOT EXISTS signal_logbook (id TEXT PRIMARY KEY, ts_epoch REAL, payload TEXT)"},
            {"sql": "CREATE TABLE IF NOT EXISTS scan_heartbeats (id TEXT PRIMARY KEY, ts_epoch REAL, payload TEXT)"},
            {"sql": "CREATE TABLE IF NOT EXISTS app_settings (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"},
            {"sql": "CREATE TABLE IF NOT EXISTS ai_summaries (cache_key TEXT PRIMARY KEY, coin TEXT, timeframe TEXT, summary TEXT)"},
            {"sql": "CREATE TABLE IF NOT EXISTS audit_logs (id TEXT PRIMARY KEY, ts_epoch REAL, payload TEXT)"},
            {"sql": "CREATE TABLE IF NOT EXISTS discord_events (event_key TEXT PRIMARY KEY, ts_epoch REAL, payload TEXT)"},
        ]
    )


def load_scan_settings() -> Optional[Dict[str, Any]]:
    if turso_configured():
        rows = _query_turso(
            "SELECT payload FROM app_settings WHERE id = ?",
            [{"type": "text", "value": "global_scan_settings"}],
        )
        if rows:
            try:
                settings = json.loads(rows[0].get("payload") or "")
                if isinstance(settings, dict):
                    _write_json("scan_settings", settings)
                    return settings
            except (TypeError, ValueError) as exc:
                logging.warning("Turso scan settings were invalid; trying local settings: %s", exc)

    local_settings = _read_json("scan_settings", None)
    return local_settings if isinstance(local_settings, dict) else None


def save_scan_settings(watchlist: List[str], selected_timeframes: List[str]) -> bool:
    settings = {
        "watchlist": list(watchlist),
        "selected_timeframes": list(selected_timeframes),
    }
    _write_json("scan_settings", settings)
    if not turso_configured():
        return False
    return _exec_turso(
        [
            {
                "sql": "INSERT OR REPLACE INTO app_settings (id, payload) VALUES (?, ?)",
                "args": [
                    {"type": "text", "value": "global_scan_settings"},
                    {"type": "text", "value": json.dumps(settings)},
                ],
            }
        ]
    )


def load_active_trades() -> List[Dict[str, Any]]:
    data = _read_json("active_trades", [])
    local_trades = [trade for trade in data if isinstance(trade, dict)] if isinstance(data, list) else []
    if local_trades:
        return local_trades

    if not turso_configured():
        return []

    rows = _query_turso("SELECT payload FROM active_trades ORDER BY id")
    if rows is None:
        return []

    trades: List[Dict[str, Any]] = []
    for row in rows:
        payload = row.get("payload")
        try:
            trade = json.loads(payload) if isinstance(payload, str) else payload
        except (TypeError, ValueError) as exc:
            logging.warning("Skipping invalid active trade payload from Turso: %s", exc)
            continue
        if isinstance(trade, dict):
            trades.append(trade)

    if trades:
        _write_json("active_trades", trades)
    return trades


def save_active_trades(trades: List[Dict[str, Any]]) -> bool:
    if len(trades) > 10:
        raise ValueError("Cannot persist more than 10 active trades.")
    clean_trades = [trade for trade in trades if isinstance(trade, dict)]
    _write_json("active_trades", clean_trades)
    if not turso_configured():
        return False
    return _exec_turso(
        [
            {"sql": "DELETE FROM active_trades"},
            *[
                {
                    "sql": "INSERT OR REPLACE INTO active_trades (id, payload) VALUES (?, ?)",
                    "args": [
                        {"type": "text", "value": f"{t.get('coin','')}_{t.get('timeframe','')}_{t.get('pattern_type','')}"},
                        {"type": "text", "value": json.dumps(t, default=str)},
                    ],
                }
                for t in clean_trades
            ],
        ]
    )


def load_logbook() -> List[Dict[str, Any]]:
    data = _read_json("signal_logbook", [])
    local_records = [record for record in data if isinstance(record, dict)] if isinstance(data, list) else []
    if local_records:
        return local_records[:500]

    if not turso_configured():
        return []

    rows = _query_turso("SELECT payload FROM signal_logbook ORDER BY ts_epoch DESC LIMIT 500")
    if rows is None:
        return []
    records: List[Dict[str, Any]] = []
    for row in rows:
        payload = row.get("payload")
        try:
            record = json.loads(payload) if isinstance(payload, str) else payload
        except (TypeError, ValueError) as exc:
            logging.warning("Skipping invalid logbook payload from Turso: %s", exc)
            continue
        if isinstance(record, dict):
            records.append(record)
    if records:
        _write_json("signal_logbook", records)
    return records


def _persist_logbook(records: List[Dict[str, Any]]) -> None:
    trimmed = records[:500]
    _write_json("signal_logbook", trimmed)
    if not trimmed or not turso_configured():
        return

    now_epoch = datetime.now(PKT_TZ).timestamp()
    statements = []
    for record in trimmed:
        try:
            ts_epoch = float(record.get("ts_epoch", now_epoch))
        except (TypeError, ValueError):
            ts_epoch = now_epoch
        statements.append(
            {
                "sql": "INSERT OR REPLACE INTO signal_logbook (id, ts_epoch, payload) VALUES (?, ?, ?)",
                "args": [
                    {
                        "type": "text",
                        "value": "_".join(
                            str(record.get(key, ""))
                            for key in ("coin", "timeframe", "pattern_type", "status_label", "entry_d", "ts_epoch")
                        ),
                    },
                    {"type": "float", "value": ts_epoch},
                    {"type": "text", "value": json.dumps(record, default=str)},
                ],
            }
        )
    _exec_turso(statements)


def record_scan_heartbeat(scan_data: Dict[str, Any]) -> Dict[str, Any]:
    now_dt = datetime.now(PKT_TZ)
    heartbeat = {
        "ts_epoch": now_dt.timestamp(),
        "timestamp_pkt": now_dt.strftime("%Y-%m-%d %H:%M:%S PKT"),
        **scan_data,
    }
    heartbeats = _read_json("scan_heartbeats", [])
    if not isinstance(heartbeats, list):
        heartbeats = []
    heartbeats.insert(0, heartbeat)
    heartbeats = heartbeats[:500]
    _write_json("scan_heartbeats", heartbeats)
    _exec_turso(
        [
            {
                "sql": "INSERT OR REPLACE INTO scan_heartbeats (id, ts_epoch, payload) VALUES (?, ?, ?)",
                "args": [
                    {"type": "text", "value": f"scan_{heartbeat['ts_epoch']:.6f}"},
                    {"type": "float", "value": heartbeat["ts_epoch"]},
                    {"type": "text", "value": json.dumps(heartbeat, default=str)},
                ],
            }
        ]
    )
    return heartbeat


def record_generated_signals(existing_logbook: List[Dict[str, Any]], results: List[Any]) -> List[Dict[str, Any]]:
    records = (
        [record for record in existing_logbook if isinstance(record, dict)]
        if isinstance(existing_logbook, list)
        else []
    )
    seen_keys = {
        f"{r.get('coin')}_{r.get('timeframe')}_{r.get('pattern_type')}_{r.get('status_label')}_{r.get('entry_d')}"
        for r in records
    }
    now_dt = datetime.now(PKT_TZ)
    now_ts = now_dt.timestamp()
    pkt_str = now_dt.strftime("%Y-%m-%d %H:%M PKT")
    added = False

    for res in results:
        state = getattr(res, "state", None)
        if state is not None:
            try:
                status = {1: "READY TO BE", 2: "CONFIRMED"}.get(int(state), "IDLE")
            except (TypeError, ValueError):
                status = "IDLE"
        else:
            status = getattr(res, "status_label", "IDLE")
        if status not in ("READY TO BE", "CONFIRMED"):
            continue
        coin = getattr(res, "coin", "")
        tf = getattr(res, "timeframe", "")
        ptype = getattr(res, "pattern_type", "")
        entry_d = getattr(res, "entry_d", None)
        dedup_key = f"{coin}_{tf}_{ptype}_{status}_{entry_d}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        records.insert(
            0,
            {
                "coin": coin,
                "timeframe": tf,
                "pattern_type": ptype,
                "status_label": status,
                "total_score": getattr(res, "total_score", 0),
                "conf_pct": getattr(res, "conf_pct", 0.0),
                "entry_d": entry_d,
                "sl": getattr(res, "sl", None),
                "tp1": getattr(res, "tp1", None),
                "tp2": getattr(res, "tp2", None),
                "tp3": getattr(res, "tp3", None),
                "tp1_hit": False,
                "tp2_hit": False,
                "tp3_hit": False,
                "sl_hit": False,
                "outcome": "TRACKING",
                "closed_pkt": "",
                "ts_epoch": now_ts,
                "timestamp_pkt": pkt_str,
            },
        )
        added = True

    if added:
        _persist_logbook(records)
    return records[:500]


def _trade_identity(record: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    entry = record.get("entry_d")
    try:
        entry_key = format(float(entry), ".12g") if entry is not None else ""
    except (TypeError, ValueError):
        entry_key = str(entry or "")
    return (
        str(record.get("coin", "")),
        str(record.get("timeframe", "")),
        str(record.get("pattern_type", "")),
        entry_key,
        str(record.get("status_label") or "CONFIRMED"),
    )


def _logbook_record_matches_trade(record: Dict[str, Any], trade: Dict[str, Any]) -> bool:
    trade_id = str(trade.get("trade_id") or "")
    record_trade_id = str(record.get("trade_id") or "")
    if trade_id and record_trade_id:
        return trade_id == record_trade_id
    return _trade_identity(record) == _trade_identity(trade)


def _new_trade_logbook_record(trade: Dict[str, Any]) -> Dict[str, Any]:
    now_dt = datetime.now(PKT_TZ)
    return {
        "trade_id": str(trade.get("trade_id") or ""),
        "coin": trade.get("coin", ""),
        "timeframe": trade.get("timeframe", ""),
        "pattern_type": trade.get("pattern_type", ""),
        "status_label": trade.get("status_label", "CONFIRMED"),
        "entry_d": trade.get("entry_d"),
        "sl": trade.get("sl"),
        "tp1": trade.get("tp1"),
        "tp2": trade.get("tp2"),
        "tp3": trade.get("tp3"),
        "tp1_hit": bool(trade.get("tp1_hit", False)),
        "tp2_hit": bool(trade.get("tp2_hit", False)),
        "tp3_hit": bool(trade.get("tp3_hit", False)),
        "sl_hit": bool(trade.get("sl_hit", False)),
        "outcome": "TRACKING",
        "trade_status": "TRACKING",
        "events": [],
        "closed_pkt": "",
        "ts_epoch": now_dt.timestamp(),
        "timestamp_pkt": now_dt.strftime("%Y-%m-%d %H:%M PKT"),
    }


def _append_trade_event(record: Dict[str, Any], status: str, now_pkt: str, now_epoch: float) -> bool:
    events = record.get("events")
    if not isinstance(events, list):
        events = []
        record["events"] = events
    if any(isinstance(event, dict) and event.get("status") == status for event in events):
        return False
    events.append({"status": status, "timestamp_pkt": now_pkt, "ts_epoch": now_epoch})
    record["events"] = events[-20:]
    return True


def sync_logbook_outcomes(
    logbook: List[Dict[str, Any]],
    active_trades: List[Dict[str, Any]],
    last_price_by_coin: Dict[str, Optional[float]],
) -> List[Dict[str, Any]]:
    records = (
        [record for record in logbook if isinstance(record, dict)]
        if isinstance(logbook, list)
        else []
    )
    updated = False
    now_dt = datetime.now(PKT_TZ)
    now_pkt = now_dt.strftime("%Y-%m-%d %H:%M PKT")
    now_epoch = now_dt.timestamp()

    for trade in active_trades:
        matches = next(
            (record for record in records if _logbook_record_matches_trade(record, trade)),
            None,
        )
        if matches is None or (
            trade.get("trade_id")
            and matches.get("trade_id")
            and matches.get("trade_id") != trade.get("trade_id")
        ) or (
            matches is not None
            and trade.get("trade_id")
            and not matches.get("trade_id")
            and matches.get("outcome") not in (None, "", "TRACKING")
        ):
            matches = _new_trade_logbook_record(trade)
            records.insert(0, matches)
            updated = True
        elif trade.get("trade_id") and not matches.get("trade_id"):
            matches["trade_id"] = str(trade["trade_id"])
            updated = True

    active_by_id = {
        str(trade.get("trade_id")): trade
        for trade in active_trades
        if trade.get("trade_id")
    }
    active_by_identity = {_trade_identity(trade): trade for trade in active_trades}

    for rec in records:
        trade_id = str(rec.get("trade_id") or "")
        tr = active_by_id.get(trade_id) if trade_id else active_by_identity.get(_trade_identity(rec))

        if rec.get("outcome") in ("KILLED", "SL HIT", "ALL TPs HIT", "TP HIT"):
            continue

        coin = str(rec.get("coin", ""))
        ptype = str(rec.get("pattern_type", ""))
        live_p = tr.get("last_price") if tr and tr.get("last_price") is not None else last_price_by_coin.get(coin)
        old_tp1_hit = bool(rec.get("tp1_hit", False))
        old_tp2_hit = bool(rec.get("tp2_hit", False))
        old_tp3_hit = bool(rec.get("tp3_hit", False))
        old_sl_hit = bool(rec.get("sl_hit", False))

        tp1_hit = bool(rec.get("tp1_hit", False)) or bool(tr and tr.get("tp1_hit"))
        tp2_hit = bool(rec.get("tp2_hit", False)) or bool(tr and tr.get("tp2_hit"))
        tp3_hit = bool(rec.get("tp3_hit", False)) or bool(tr and tr.get("tp3_hit"))
        sl_hit = bool(rec.get("sl_hit", False)) or bool(tr and tr.get("sl_hit"))

        tp1 = rec.get("tp1")
        tp2 = rec.get("tp2")
        tp3 = rec.get("tp3")
        sl = rec.get("sl")

        if isinstance(live_p, (int, float)):
            if ptype == "BULLISH":
                if isinstance(tp1, (int, float)) and live_p >= tp1:
                    tp1_hit = True
                if isinstance(tp2, (int, float)) and live_p >= tp2:
                    tp2_hit = True
                if isinstance(tp3, (int, float)) and live_p >= tp3:
                    tp3_hit = True
                if isinstance(sl, (int, float)) and live_p <= sl:
                    sl_hit = True
            elif ptype == "BEARISH":
                if isinstance(tp1, (int, float)) and live_p <= tp1:
                    tp1_hit = True
                if isinstance(tp2, (int, float)) and live_p <= tp2:
                    tp2_hit = True
                if isinstance(tp3, (int, float)) and live_p <= tp3:
                    tp3_hit = True
                if isinstance(sl, (int, float)) and live_p >= sl:
                    sl_hit = True

        all_tps_hit = tp1_hit and tp2_hit and tp3_hit
        event_added = False
        if tp1_hit:
            event_added |= _append_trade_event(rec, "TP1 HIT", now_pkt, now_epoch)
        if tp2_hit:
            event_added |= _append_trade_event(rec, "TP2 HIT", now_pkt, now_epoch)
        if tp3_hit:
            event_added |= _append_trade_event(rec, "TP3 HIT", now_pkt, now_epoch)
        if sl_hit:
            event_added |= _append_trade_event(rec, "SL HIT", now_pkt, now_epoch)
        if all_tps_hit:
            event_added |= _append_trade_event(rec, "ALL TPs HIT", now_pkt, now_epoch)
        if (
            event_added
            or (tp1_hit and not old_tp1_hit)
            or (tp2_hit and not old_tp2_hit)
            or (tp3_hit and not old_tp3_hit)
            or (sl_hit and not old_sl_hit)
            or (all_tps_hit and not (old_tp1_hit and old_tp2_hit and old_tp3_hit))
        ):
            updated = True

        if sl_hit:
            new_outcome = "SL HIT"
        elif all_tps_hit:
            new_outcome = "ALL TPs HIT"
        elif tp3_hit:
            new_outcome = "TP3 HIT"
        elif tp2_hit:
            new_outcome = "TP2 HIT"
        elif tp1_hit:
            new_outcome = "TP1 HIT"
        else:
            new_outcome = "TRACKING"

        if (
            rec.get("tp1_hit") != tp1_hit
            or rec.get("tp2_hit") != tp2_hit
            or rec.get("tp3_hit") != tp3_hit
            or rec.get("sl_hit") != sl_hit
            or rec.get("outcome") != new_outcome
            or rec.get("trade_status") != new_outcome
        ):
            rec["tp1_hit"] = tp1_hit
            rec["tp2_hit"] = tp2_hit
            rec["tp3_hit"] = tp3_hit
            rec["sl_hit"] = sl_hit
            rec["outcome"] = new_outcome
            rec["trade_status"] = new_outcome
            if new_outcome in ("ALL TPs HIT", "SL HIT") and not rec.get("closed_pkt"):
                rec["closed_pkt"] = now_pkt
            updated = True

    if updated:
        _persist_logbook(records)
    return records


def record_trade_killed(
    logbook: List[Dict[str, Any]],
    trade: Dict[str, Any],
) -> List[Dict[str, Any]]:
    records = (
        [record for record in logbook if isinstance(record, dict)]
        if isinstance(logbook, list)
        else []
    )
    record = next(
        (item for item in records if _logbook_record_matches_trade(item, trade)),
        None,
    )
    if record is None or (
        trade.get("trade_id")
        and record.get("trade_id")
        and record.get("trade_id") != trade.get("trade_id")
    ):
        record = _new_trade_logbook_record(trade)
        records.insert(0, record)

    now_dt = datetime.now(PKT_TZ)
    now_pkt = now_dt.strftime("%Y-%m-%d %H:%M PKT")
    _append_trade_event(record, "KILLED", now_pkt, now_dt.timestamp())
    record["outcome"] = "KILLED"
    record["trade_status"] = "KILLED"
    record["closed_pkt"] = record.get("closed_pkt") or now_pkt
    if trade.get("trade_id"):
        record["trade_id"] = str(trade["trade_id"])
    _persist_logbook(records)
    return records[:500]


def filter_logbook_records(records: List[Dict[str, Any]], horizon: str) -> List[Dict[str, Any]]:
    if not records:
        return []
    if horizon == "All":
        return records
    hours_map = {"24H": 24.0, "3D": 72.0, "7D": 168.0}
    max_h = hours_map.get(horizon)
    if max_h is None:
        return records
    cutoff = datetime.now(PKT_TZ).timestamp() - (max_h * 3600.0)
    return [r for r in records if float(r.get("ts_epoch", 0.0)) >= cutoff]


def load_saved_summaries() -> Dict[str, str]:
    data = _read_json("ai_summaries", {})
    return data if isinstance(data, dict) else {}


def save_summary(cache_key: str, coin: str, timeframe: str, summary: str) -> None:
    store = load_saved_summaries()
    store[cache_key] = summary
    _write_json("ai_summaries", store)
    _exec_turso(
        [
            {
                "sql": "INSERT OR REPLACE INTO ai_summaries (cache_key, coin, timeframe, summary) VALUES (?, ?, ?, ?)",
                "args": [
                    {"type": "text", "value": cache_key},
                    {"type": "text", "value": coin},
                    {"type": "text", "value": timeframe},
                    {"type": "text", "value": summary},
                ],
            }
        ]
    )


def load_audit_logs() -> List[Dict[str, Any]]:
    data = _read_json("audit_logs", [])
    return data if isinstance(data, list) else []


def _save_audit_logs(audits: List[Dict[str, Any]]) -> None:
    trimmed = audits[:100]
    _write_json("audit_logs", trimmed)
    if trimmed:
        _exec_turso(
            [
                {
                    "sql": "INSERT OR REPLACE INTO audit_logs (id, ts_epoch, payload) VALUES (?, ?, ?)",
                    "args": [
                        {"type": "text", "value": f"audit_{trimmed[0].get('audited_pkt', '')}_{trimmed[0].get('coin', '')}"},
                        {"type": "float", "value": float(trimmed[0].get("ts_epoch", datetime.now(PKT_TZ).timestamp()))},
                        {"type": "text", "value": json.dumps(trimmed[0], default=str)},
                    ],
                }
            ]
        )


def audit_and_correlate_summary(
    existing_audits: List[Dict[str, Any]],
    target_coin: str,
    target_tf: str,
    setup_context: Dict[str, Any],
    previous_summary: Optional[str],
    active_trades: List[Dict[str, Any]],
    logbook: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    audits = list(existing_audits) if isinstance(existing_audits, list) else []
    now_dt = datetime.now(PKT_TZ)
    now_ts = now_dt.timestamp()

    coin_past_audits = [a for a in audits if a.get("coin") == target_coin and a.get("timeframe") == target_tf]
    prev_accuracy = float(coin_past_audits[0].get("accuracy_pct", 76.0)) if coin_past_audits else 76.0

    missed_items: List[str] = []
    tp1_hit = bool(setup_context.get("tp1_hit", False))
    tp2_hit = bool(setup_context.get("tp2_hit", False))
    tp3_hit = bool(setup_context.get("tp3_hit", False))
    sl_hit = bool(setup_context.get("sl_hit", False))
    sl_mode = str(setup_context.get("sl_mode") or "PRIMARY SL")
    bad_confs = setup_context.get("bad_confluences") or []
    wall = str(setup_context.get("tp_obstacle_note") or "Clear path")

    if previous_summary:
        prev_l = previous_summary.lower()
        if tp1_hit and "tp1" not in prev_l:
            missed_items.append("TP1 hit & Break-Even / TP2 decision")
        if tp2_hit and "tp2" not in prev_l:
            missed_items.append("TP2 hit & TP3 / Break-Even protection")
        if tp3_hit and "tp3" not in prev_l:
            missed_items.append("TP3 hit / full target completion")
        if sl_hit and "sl" not in prev_l and "stop" not in prev_l:
            missed_items.append("SL hit & exit")
        if sl_mode != "PRIMARY SL" and "break-even" not in prev_l and "secondary" not in prev_l:
            missed_items.append(f"SL posture ({sl_mode})")
        if bad_confs and "confluence" not in prev_l and "momentum" not in prev_l:
            missed_items.append("Confluence shift")
        if wall != "Clear path" and "wall" not in prev_l and "resistance" not in prev_l and "support" not in prev_l:
            missed_items.append(f"Path level ({wall})")

    new_accuracy = round(min(99.0, prev_accuracy + (4.5 if missed_items else 2.5)), 1)

    entry = {
        "ts_epoch": now_ts,
        "audited_pkt": now_dt.strftime("%Y-%m-%d %H:%M PKT"),
        "coin": target_coin,
        "timeframe": target_tf,
        "outcome_seen": f"Mode:{sl_mode} | TP1:{int(tp1_hit)} TP2:{int(tp2_hit)} TP3:{int(tp3_hit)} SL:{int(sl_hit)}",
        "missed_items": missed_items,
        "accuracy_pct": new_accuracy,
        "lesson_learned": (
            f"Correlated with prior message; updated: {', '.join(missed_items)}."
            if missed_items
            else "Consistent with prior message; live context synced."
        ),
        "rule_adjustment": "Keep partner guidance concise, actionable, and free of raw indicator dumps.",
    }
    audits.insert(0, entry)
    _save_audit_logs(audits)
    return audits[:100], entry


def _resolve_openrouter_key(api_key: Optional[str] = None) -> str:
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip()
    for secret_name in ("OPENROUTER_API_KEY", "AI_API_KEY", "OPENAI_API_KEY"):
        found = _get_secret(secret_name, "")
        if found:
            return found
    return ""


def _build_partner_layman_summary(
    target_coin: str,
    target_tf: str,
    setup_context: Dict[str, Any],
    audit_entry: Optional[Dict[str, Any]] = None,
    previous_summary: Optional[str] = None,
    api_note: str = "",
) -> str:
    direction = str(setup_context.get("pattern_type") or "SETUP")
    is_committed = bool(setup_context.get("is_committed", False))
    conf_pct = setup_context.get("conf_pct", 0.0)
    score = setup_context.get("total_score", 0)
    tp1_hit = bool(setup_context.get("tp1_hit", False))
    tp2_hit = bool(setup_context.get("tp2_hit", False))
    tp3_hit = bool(setup_context.get("tp3_hit", False))
    sl_hit = bool(setup_context.get("sl_hit", False))
    wall = str(setup_context.get("tp_obstacle_note") or "Clear path")
    eta_tp2 = str(setup_context.get("eta_tp2") or "")
    eta_tp3 = str(setup_context.get("eta_tp3") or "")
    opt_low = setup_context.get("optimal_zone_low")
    opt_high = setup_context.get("optimal_zone_high")
    rev_low = setup_context.get("reversal_zone_low", opt_low)
    rev_high = setup_context.get("reversal_zone_high", opt_high)
    confs_ok = int(setup_context.get("conf_score", 0) or 0)

    if sl_hit:
        call = "SL hit—close/step out and wait for a fresh setup."
    elif tp3_hit or (tp1_hit and tp2_hit and tp3_hit):
        call = "All TPs hit—take full profit; the trade remains in the monitor until manually killed."
    elif tp2_hit:
        call = f"TP2 hit—keep SL at Break-Even and look for TP3 ({eta_tp3 or 'next leg'}), or lock gains if momentum slows."
    elif tp1_hit:
        if confs_ok >= 2 and wall == "Clear path":
            call = (
                f"TP1 hit—close here to lock gains, or move SL to Break-Even and look for TP2 ({eta_tp2 or 'pending'}). "
                f"If closed at TP1, look for a reversal zone around {rev_low} – {rev_high} before re-entering."
            )
        else:
            call = (
                f"TP1 hit—momentum/path has friction ({wall}), so closing at TP1 is cleaner than forcing TP2; "
                f"only look to re-enter near {rev_low} – {rev_high} if price reacts cleanly."
            )
    elif is_committed:
        call = (
            f"Trade active—hold Primary SL, trail with Secondary SL on favorable push, "
            f"and shift SL to Break-Even on TP1 toward TP2 ({eta_tp2 or 'pending'})."
        )
    else:
        call = f"Wait for price inside the prime reversal/entry zone ({opt_low} – {opt_high}) before committing."

    if previous_summary:
        return (
            f"**{target_coin}USDT.P [{target_tf}] · {direction} (Prob {score}/100 · Conf {conf_pct:.0f}%)**\n"
            f"* **Update:** {call}\n"
            f"* **Path:** {wall}."
        )

    prefix = f"*(Note: {api_note})*\n\n" if api_note else ""
    return (
        f"{prefix}"
        f"**{target_coin}USDT.P [{target_tf}] · {direction} (Prob {score}/100 · Conf {conf_pct:.0f}%)**\n"
        f"* **Plan:** {call}\n"
        f"* **Confluences & Path:** {confs_ok}/3 active confluences · {wall}."
    )


def run_on_demand_trader_agent(
    target_coin: str,
    target_tf: str,
    setup_context: Dict[str, Any],
    all_committed_trades: List[Dict[str, Any]],
    audit_history: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    previous_summary: Optional[str] = None,
    audit_entry: Optional[Dict[str, Any]] = None,
) -> str:
    resolved_key = _resolve_openrouter_key(api_key)
    if not resolved_key:
        return _build_partner_layman_summary(
            target_coin,
            target_tf,
            setup_context,
            audit_entry=audit_entry,
            previous_summary=previous_summary,
            api_note="Add OPENROUTER_API_KEY in Secrets for custom AI prose",
        )

    model = _get_secret("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL) or DEFAULT_OPENROUTER_MODEL
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": _get_secret("OPENROUTER_SITE_URL", "https://harmonicsengine.streamlit.app"),
        "X-Title": _get_secret("OPENROUTER_APP_NAME", "Harmonics Engine"),
    }

    is_rerun = bool(previous_summary)
    system_prompt = (
        "You are a sharp, calm trading partner—never robotic, never lecturing, never mentioning 'audit' or 'self-audit'. "
        "Do NOT dump raw RSI or Stoch RSI numbers; treat them purely as confluences feeding the probability score. "
        "When TP1 is hit, give a concrete call: close at TP1, or shift SL to Break-Even for TP2, or give specific "
        "reversal zone price levels if re-entering for TP2. "
        + (
            "A previous summary already exists: be extra concise and focus on what changed or needs action now."
            if is_rerun
            else "Give a crisp, complete partner summary in 3 short bullets."
        )
    )
    user_payload = {
        "coin": target_coin,
        "timeframe": target_tf,
        "is_rerun": is_rerun,
        "previous_summary": previous_summary or "",
        "setup": setup_context,
        "recent_logbook_sample": all_committed_trades[:8],
    }

    try:
        resp = requests.post(
            OPENROUTER_CHAT_URL,
            headers=headers,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, default=str)},
                ],
                "temperature": 0.2,
                "max_tokens": 320 if is_rerun else 420,
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        content = (((choices[0] or {}).get("message") or {}).get("content") or "").strip()
        if content:
            return content
        return _build_partner_layman_summary(
            target_coin, target_tf, setup_context, audit_entry=audit_entry, previous_summary=previous_summary
        )
    except Exception as exc:
        return _build_partner_layman_summary(
            target_coin,
            target_tf,
            setup_context,
            audit_entry=audit_entry,
            previous_summary=previous_summary,
            api_note=str(exc),
        )


def _notify_discord_status(category: str, message: str) -> None:
    try:
        notices = st.session_state.get("_discord_status_notices", [])
        if category in notices:
            return
        st.session_state["_discord_status_notices"] = [*notices, category]
        logging.warning("%s", message)
        st.warning(message)
    except Exception:
        logging.warning("%s", message)


def send_discord_webhook_alert(
    event_key: str,
    title: str,
    description: str,
    fields: List[Dict[str, str]],
    webhook_url_override: Optional[str] = None,
    color: int = 0x00C853,
    force: bool = False,
) -> bool:
    hook_url = (webhook_url_override or "").strip() or _get_secret("DISCORD_WEBHOOK_URL", "")
    if not hook_url:
        _notify_discord_status(
            "unconfigured",
            "Discord alert not sent: configure a webhook URL in the sidebar or DISCORD_WEBHOOK_URL in Secrets.",
        )
        return False

    sent_map = _read_json("discord_events", {})
    if not isinstance(sent_map, dict):
        sent_map = {}

    if not force and sent_map.get(event_key):
        return False
    if not force and turso_configured():
        rows = _query_turso(
            "SELECT ts_epoch FROM discord_events WHERE event_key = ?",
            [{"type": "text", "value": event_key}],
        )
        if rows:
            sent_map[event_key] = rows[0].get("ts_epoch") or datetime.now(PKT_TZ).timestamp()
            try:
                _write_json("discord_events", sent_map)
            except OSError as exc:
                _notify_discord_status(
                    "dedup_storage_failed",
                    f"Discord alert was already sent, but its local dedup record could not be saved ({type(exc).__name__}).",
                )
            return False

    payload = {
        "username": "Harmonics Partner",
        "embeds": [
            {
                "title": title[:250],
                "description": description[:3900],
                "color": color,
                "fields": fields[:10],
                "footer": {"text": datetime.now(PKT_TZ).strftime("%Y-%m-%d %H:%M PKT")},
            }
        ],
    }

    try:
        resp = requests.post(hook_url, json=payload, timeout=8)
        resp.raise_for_status()
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        detail = f"HTTP {status_code}" if status_code else "network/request error"
        _notify_discord_status(
            "delivery_failed",
            f"Discord alert delivery failed ({detail}; {type(exc).__name__}). Check the webhook configuration and connection.",
        )
        return False
    except Exception as exc:
        _notify_discord_status(
            "delivery_failed",
            f"Discord alert delivery failed ({type(exc).__name__}). Check the app log and webhook configuration.",
        )
        return False

    sent_map[event_key] = datetime.now(PKT_TZ).timestamp()
    try:
        _write_json("discord_events", sent_map)
    except OSError as exc:
        _notify_discord_status(
            "dedup_storage_failed",
            f"Discord alert was sent, but its local dedup record could not be saved ({type(exc).__name__}).",
        )

    if turso_configured():
        saved = _exec_turso(
            [
                {
                    "sql": "INSERT OR REPLACE INTO discord_events (event_key, ts_epoch, payload) VALUES (?, ?, ?)",
                    "args": [
                        {"type": "text", "value": event_key},
                        {"type": "float", "value": float(sent_map[event_key])},
                        {"type": "text", "value": json.dumps(payload, default=str)},
                    ],
                }
            ]
        )
        if not saved:
            _notify_discord_status(
                "dedup_turso_failed",
                "Discord alert was sent, but Turso could not save its deduplication record; it may be repeated on another app instance.",
            )
    try:
        notices = st.session_state.get("_discord_status_notices", [])
        st.session_state["_discord_status_notices"] = [
            notice for notice in notices if notice not in ("delivery_failed", "unconfigured")
        ]
    except Exception:
        pass
    return True
