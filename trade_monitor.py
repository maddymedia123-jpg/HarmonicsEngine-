from __future__ import annotations

from math import isfinite
from typing import Dict, Mapping, Optional, Tuple


HIT_FLAGS = ("tp1_hit", "tp2_hit", "tp3_hit", "sl_hit")


def _price(value: object) -> Optional[float]:
    if not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if isfinite(result) and result > 0 else None


def reset_trade_hit_status(
    trade: Dict[str, object],
    baseline_price: Optional[float],
    locked_ts: float,
) -> None:
    for flag in HIT_FLAGS:
        trade[flag] = False
    trade["last_price"] = baseline_price
    trade["last_monitor_price"] = baseline_price
    trade["locked_ts"] = locked_ts
    trade.pop("closed_ts", None)
    trade.pop("exit_reason", None)


def create_locked_trade(
    signal: Mapping[str, object],
    baseline_price: Optional[float],
    locked_ts: float,
) -> Dict[str, object]:
    trade = dict(signal)
    reset_trade_hit_status(trade, baseline_price, locked_ts)
    return trade


def sanitize_unverified_tp_hit_flags(trades: list[Dict[str, object]]) -> bool:
    changed = False
    for trade in trades:
        direction = str(trade.get("pattern_type") or "")
        last_price = _price(trade.get("last_price"))
        for field in ("tp1", "tp2", "tp3"):
            hit_flag = f"{field}_hit"
            hit_timestamp = f"{hit_flag}_ts"
            if not trade.get(hit_flag) or trade.get(hit_timestamp) is not None:
                continue

            target = _price(trade.get(field))
            if direction == "BULLISH":
                reached = last_price is not None and target is not None and last_price >= target
            elif direction == "BEARISH":
                reached = last_price is not None and target is not None and last_price <= target
            else:
                reached = False

            if not reached:
                trade[hit_flag] = False
                changed = True
    return changed


def update_trade_hit_status(trade: Dict[str, object], live_price: Optional[float]) -> None:
    current = _price(live_price)
    if current is None:
        return

    if bool(trade.get("sl_hit", False)):
        trade["last_monitor_price"] = current
        trade["last_price"] = live_price
        return

    previous = _price(trade.get("last_monitor_price"))
    if previous is None:
        trade["last_monitor_price"] = current
        return

    direction = str(trade.get("pattern_type") or "")
    if direction == "BULLISH":
        for field in ("tp1", "tp2", "tp3"):
            target = _price(trade.get(field))
            if target is not None and previous < target <= current:
                trade[f"{field}_hit"] = True
        stop = _price(trade.get("sl"))
        if stop is not None and previous > stop >= current:
            trade["sl_hit"] = True
    elif direction == "BEARISH":
        for field in ("tp1", "tp2", "tp3"):
            target = _price(trade.get(field))
            if target is not None and previous > target >= current:
                trade[f"{field}_hit"] = True
        stop = _price(trade.get("sl"))
        if stop is not None and previous < stop <= current:
            trade["sl_hit"] = True

    trade["last_monitor_price"] = current
    trade["last_price"] = live_price


def evaluate_sl_and_tp_posture(
    trade: Dict[str, object],
) -> Tuple[str, Optional[float], str]:
    direction = str(trade.get("pattern_type") or "BULLISH")
    live_price = _price(trade.get("last_price"))
    entry = _price(trade.get("entry_d"))
    primary_sl = _price(trade.get("sl"))
    secondary_sl = _price(trade.get("secondary_sl"))
    break_even_sl = _price(trade.get("break_even_sl")) or entry

    tp1_hit = bool(trade.get("tp1_hit", False))
    tp2_hit = bool(trade.get("tp2_hit", False))
    tp3_hit = bool(trade.get("tp3_hit", False))
    sl_hit = bool(trade.get("sl_hit", False))

    if sl_hit:
        return "SL HIT", primary_sl, "SL hit—trade remains active until manually killed."
    if tp1_hit and tp2_hit and tp3_hit:
        return "TP HIT", None, "All TPs hit—trade closing after grace window."
    if tp3_hit:
        return "TP3 HIT", None, "TP3 hit—target complete; verify remaining target flags and close state."
    if tp2_hit:
        return "BREAK-EVEN SL (TP3 FOCUS)", break_even_sl, "TP2 hit—keep SL at Break-Even and target TP3."
    if tp1_hit:
        return (
            "SHIFT SL TO BREAK-EVEN -> LOOK FOR TP2",
            break_even_sl,
            "TP1 hit—close here or shift SL to Break-Even for TP2.",
        )

    fav_move = False
    if live_price is not None and entry is not None:
        fav_move = (direction == "BULLISH" and live_price > entry) or (
            direction == "BEARISH" and live_price < entry
        )

    if fav_move and secondary_sl is not None:
        return "SECONDARY SL (TRAILING)", secondary_sl, "Price in favor—trail with Secondary SL."

    return "PRIMARY SL", primary_sl, "Hold Primary SL."


def should_keep_trade_active(
    trade: Dict[str, object],
    now_ts: float,
    post_exit_grace_hrs: float,
) -> bool:
    if bool(trade.get("sl_hit", False)):
        return True
    if not (trade.get("tp1_hit") and trade.get("tp2_hit") and trade.get("tp3_hit")):
        return True
    closed_ts = _price(trade.get("closed_ts"))
    if closed_ts is None:
        return True
    return (now_ts - closed_ts) / 3600.0 <= post_exit_grace_hrs
