from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from market_data import TF_ORDER, compute_atr, compute_rsi, compute_stoch_rsi


@dataclass
class BatScanResult:
    symbol: str
    coin: str
    timeframe: str
    state: int
    status_label: str
    status_desc: str
    error_msg: str
    sig_code: str
    pattern_type: str
    overstretched: bool
    conf_score: int
    conf_pct: float
    total_score: int
    score_adjustments: List[str] = field(default_factory=list)
    bad_confluences: List[str] = field(default_factory=list)
    mtf_notes: List[str] = field(default_factory=list)
    rsi_val: float = 50.0
    stoch_k_val: float = 50.0
    stoch_d_val: float = 50.0
    momentum_note: str = ""
    entry_d: Optional[float] = None
    optimal_zone_low: Optional[float] = None
    optimal_zone_high: Optional[float] = None
    sl: Optional[float] = None
    secondary_sl: Optional[float] = None
    break_even_sl: Optional[float] = None
    bias_change_level: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    tp3: Optional[float] = None
    tp1_hit: bool = False
    tp2_hit: bool = False
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    tp_obstacle_note: str = "Clear path"
    zone_low: Optional[float] = None
    zone_high: Optional[float] = None
    zone_label: str = "-"
    beyond_optimal_entry: bool = False
    optimal_entry_status: str = "-"
    last_close: Optional[float] = None
    pivots: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    leg_statuses: Dict[str, str] = field(default_factory=dict)
    closest_source: str = "Unknown"
    verified_exchanges: List[str] = field(default_factory=list)
    spread_pct: Optional[float] = None
    binance_calibrated: bool = False
    calibration_scale: float = 1.0
    calibration_source: str = "Unavailable"


def select_closest_exchange(
    exchange_frames: Dict[str, pd.DataFrame],
    binance_ref: Optional[float],
) -> Tuple[pd.DataFrame, Optional[str], List[str], Optional[float]]:
    provider_order = ("Binance USD-M", "OKX", "Gate.io", "KuCoin")
    verified = [
        provider
        for provider in provider_order
        if provider in exchange_frames
        and exchange_frames[provider] is not None
        and not exchange_frames[provider].empty
    ]
    if not verified:
        return pd.DataFrame(), None, [], None

    if "Binance USD-M" in verified:
        binance_close = float(exchange_frames["Binance USD-M"]["close"].iloc[-1])
        spread_pct = (
            abs(binance_close - binance_ref) / binance_ref * 100.0
            if binance_ref is not None and np.isfinite(binance_ref) and binance_ref > 0
            else None
        )
        return exchange_frames["Binance USD-M"], "Binance USD-M", verified, spread_pct

    if binance_ref is None or not np.isfinite(binance_ref) or binance_ref <= 0:
        source = verified[0]
        return exchange_frames[source], source, verified, None

    candidates = []
    for provider in verified:
        close = float(exchange_frames[provider]["close"].iloc[-1])
        if np.isfinite(close) and close > 0:
            candidates.append((abs(close - binance_ref) / binance_ref * 100.0, provider))
    if not candidates:
        return pd.DataFrame(), None, verified, None
    spread_pct, source = min(candidates, key=lambda item: (item[0], provider_order.index(item[1])))
    return exchange_frames[source], source, verified, float(spread_pct)


def calibrate_bat_result(
    result: BatScanResult,
    binance_ref: Optional[float],
    exchange_close: Optional[float],
) -> bool:
    if (
        binance_ref is None
        or exchange_close is None
        or not np.isfinite(binance_ref)
        or not np.isfinite(exchange_close)
        or binance_ref <= 0
        or exchange_close <= 0
    ):
        return False
    relative_difference = abs(binance_ref - exchange_close) / exchange_close
    if not 0 < relative_difference <= 0.015:
        return False
    scale = binance_ref / exchange_close
    scale_bat_result_prices(result, scale)
    result.calibration_scale = scale
    return True


def scale_bat_result_prices(result: BatScanResult, scale: float) -> None:
    price_fields = (
        "entry_d",
        "sl",
        "secondary_sl",
        "break_even_sl",
        "tp1",
        "tp2",
        "tp3",
        "optimal_zone_low",
        "optimal_zone_high",
        "nearest_support",
        "nearest_resistance",
        "bias_change_level",
        "zone_low",
        "zone_high",
        "last_close",
    )
    for field_name in price_fields:
        value = getattr(result, field_name)
        if value is not None:
            setattr(result, field_name, float(value) * scale)
    result.pivots = {
        name: (index, float(price) * scale)
        for name, (index, price) in result.pivots.items()
    }


def apply_live_reference_calibration(
    result: BatScanResult,
    reference_price: Optional[float],
    reference_source: str,
    exchange_close: Optional[float],
) -> Optional[str]:
    if (
        reference_price is None
        or exchange_close is None
        or not np.isfinite(reference_price)
        or not np.isfinite(exchange_close)
        or reference_price <= 0
        or exchange_close <= 0
    ):
        result.calibration_source = f"Scan feed: {result.closest_source} (reference unavailable)"
        return "Live reference unavailable; the verified scan-feed Entry/SL/TP levels are being used."

    scale = reference_price / exchange_close
    if abs(scale - 1.0) <= 0.015:
        scale_bat_result_prices(result, scale / result.calibration_scale)
        result.calibration_scale = scale
        result.binance_calibrated = True
        result.spread_pct = abs(exchange_close - reference_price) / reference_price * 100.0
        result.calibration_source = reference_source
        return None

    result.calibration_source = f"{reference_source} (scan levels retained; spread exceeds 1.5%)"
    return (
        f"Live reference from {reference_source} is more than 1.5% from the selected scan feed; "
        "the verified scan-feed Entry/SL/TP levels are being used."
    )


def _data_error_result(
    symbol: str,
    coin: str,
    timeframe: str,
    message: str,
    last_close: Optional[float] = None,
) -> BatScanResult:
    return BatScanResult(
        symbol=symbol,
        coin=coin,
        timeframe=timeframe,
        state=0,
        status_label="IDLE",
        status_desc=f"DATA ERROR: {message}",
        error_msg=message,
        sig_code="-",
        pattern_type="",
        overstretched=False,
        conf_score=0,
        conf_pct=0.0,
        total_score=0,
        last_close=last_close,
    )


def _pine_pivothigh(high: np.ndarray, left: int, right: int) -> List[int]:
    idxs: List[int] = []
    n = len(high)
    for i in range(left, n - right):
        val = high[i]
        if np.all(high[i - left : i] <= val) and np.all(high[i + 1 : i + right + 1] <= val):
            if np.any(high[i - left : i] < val) or np.any(high[i + 1 : i + right + 1] < val):
                idxs.append(i)
    return idxs


def _pine_pivotlow(low: np.ndarray, left: int, right: int) -> List[int]:
    idxs: List[int] = []
    n = len(low)
    for i in range(left, n - right):
        val = low[i]
        if np.all(low[i - left : i] >= val) and np.all(low[i + 1 : i + right + 1] >= val):
            if np.any(low[i - left : i] > val) or np.any(low[i + 1 : i + right + 1] > val):
                idxs.append(i)
    return idxs


def compute_dynamic_secondary_sl(
    direction: str,
    live_price: Optional[float],
    entry_d: Optional[float],
    primary_sl: Optional[float],
    tp1: Optional[float],
    atr_val: float,
    recent_swing_low: Optional[float],
    recent_swing_high: Optional[float],
) -> Optional[float]:
    if primary_sl is None or entry_d is None or live_price is None:
        return primary_sl

    if direction == "BULLISH":
        candidate = primary_sl
        if tp1 is not None and live_price >= tp1:
            candidate = max(candidate, entry_d + (0.15 * max(0.0, (tp1 - entry_d))))
        elif live_price > entry_d:
            trail = live_price - (1.25 * atr_val)
            if recent_swing_low is not None and recent_swing_low < live_price:
                trail = max(trail, recent_swing_low - (0.25 * atr_val))
            candidate = max(candidate, trail)
        return float(candidate)

    if direction == "BEARISH":
        candidate = primary_sl
        if tp1 is not None and live_price <= tp1:
            candidate = min(candidate, entry_d - (0.15 * max(0.0, (entry_d - tp1))))
        elif live_price < entry_d:
            trail = live_price + (1.25 * atr_val)
            if recent_swing_high is not None and recent_swing_high > live_price:
                trail = min(trail, recent_swing_high + (0.25 * atr_val))
            candidate = min(candidate, trail)
        return float(candidate)

    return primary_sl


def run_bat_engine(
    df: pd.DataFrame,
    symbol: str,
    coin: str,
    timeframe: str,
    params: Dict,
) -> BatScanResult:
    if not isinstance(df, pd.DataFrame):
        return _data_error_result(symbol, coin, timeframe, "Expected a pandas DataFrame of OHLCV candles")

    required_columns = ("high", "low", "close")
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        return _data_error_result(
            symbol,
            coin,
            timeframe,
            f"Missing required candle columns: {', '.join(missing_columns)}",
        )
    if df.empty:
        return _data_error_result(symbol, coin, timeframe, "No candle rows were returned")

    numeric_columns = [*required_columns, *(["volume"] if "volume" in df.columns else [])]
    normalized = df.copy()
    try:
        for column in numeric_columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="raise")
        numeric_values = np.column_stack(
            [normalized[column].to_numpy(dtype=float, na_value=np.nan) for column in numeric_columns]
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return _data_error_result(
            symbol,
            coin,
            timeframe,
            f"Non-numeric candle values in {column}: {exc}",
        )
    if not np.isfinite(numeric_values).all():
        return _data_error_result(symbol, coin, timeframe, "Candle values contain NaN or infinity")
    df = normalized

    required_params = (
        "pivot_left",
        "pivot_right",
        "rsi_len",
        "stoch_len",
        "smooth_k",
        "smooth_d",
        "trend_len",
        "atr_len",
        "atr_mult",
        "sigma_len",
        "sigma_mult",
    )
    if not isinstance(params, dict):
        return _data_error_result(symbol, coin, timeframe, "Bat engine parameters must be a mapping")
    missing_params = [key for key in required_params if key not in params]
    if missing_params:
        return _data_error_result(
            symbol,
            coin,
            timeframe,
            f"Missing required Bat engine parameters: {', '.join(missing_params)}",
        )
    integer_params = (
        "pivot_left",
        "pivot_right",
        "rsi_len",
        "stoch_len",
        "smooth_k",
        "smooth_d",
        "trend_len",
        "atr_len",
        "sigma_len",
    )
    invalid_params = [
        key
        for key in integer_params
        if isinstance(params[key], bool) or not isinstance(params[key], (int, np.integer))
    ]
    invalid_params.extend(
        key
        for key in ("atr_mult", "sigma_mult")
        if isinstance(params[key], bool)
        or not isinstance(params[key], (int, float, np.number))
        or not np.isfinite(params[key])
    )
    if invalid_params:
        return _data_error_result(
            symbol,
            coin,
            timeframe,
            f"Invalid Bat engine parameter types or values: {', '.join(invalid_params)}",
        )
    minimum_history = max(params["trend_len"], params["pivot_left"] + params["pivot_right"] + 5)
    if len(df) < minimum_history:
        return BatScanResult(
            symbol=symbol,
            coin=coin,
            timeframe=timeframe,
            state=0,
            status_label="IDLE",
            status_desc=f"INSUFFICIENT HISTORY: {len(df)} bars; need {minimum_history}",
            error_msg=f"Insufficient candle history: {len(df)} bars; need {minimum_history}",
            sig_code="-",
            pattern_type="",
            overstretched=False,
            conf_score=0,
            conf_pct=0.0,
            total_score=0,
            last_close=float(df["close"].iloc[-1]),
        )

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    volume = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.ones(len(df))

    atr = compute_atr(df, params["atr_len"]).to_numpy(dtype=float)
    sigma_basis = df["close"].rolling(params["sigma_len"], min_periods=1).mean().to_numpy(dtype=float)
    sigma_dev = (
        df["close"].rolling(params["sigma_len"], min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=float)
        * params["sigma_mult"]
    )
    upper_sigma = sigma_basis + sigma_dev
    lower_sigma = sigma_basis - sigma_dev

    rsi_series = compute_rsi(df["close"], params["rsi_len"])
    stoch_k_s, stoch_d_s = compute_stoch_rsi(
        rsi_series, params["stoch_len"], params["smooth_k"], params["smooth_d"]
    )
    ema_trend = df["close"].ewm(span=params["trend_len"], adjust=False).mean().to_numpy(dtype=float)

    rsi = rsi_series.to_numpy(dtype=float)
    stoch_k = stoch_k_s.to_numpy(dtype=float)
    stoch_d = stoch_d_s.to_numpy(dtype=float)

    pv_l = params["pivot_left"]
    pv_r = params["pivot_right"]
    atr_m = params["atr_mult"]

    piv_h_set = set(_pine_pivothigh(high, pv_l, pv_r))
    piv_l_set = set(_pine_pivotlow(low, pv_l, pv_r))

    high_idx_arr: List[int] = []
    high_prc_arr: List[float] = []
    high_rsi_arr: List[float] = []

    low_idx_arr: List[int] = []
    low_prc_arr: List[float] = []
    low_rsi_arr: List[float] = []

    internal_state = 0
    pattern_type = ""
    error_msg = ""
    x_idx = a_idx = b_idx = c_idx = -1
    x_price = a_price = b_price = c_price = d_price = np.nan
    price_sl = price_tp1 = price_tp2 = price_tp3 = b_rsi = np.nan
    tp1_hit = False
    tp2_hit = False
    active_candidate_key: Optional[Tuple[str, int, int, int, int]] = None
    retired_candidate_keys = set()

    for bar_idx in range(len(df)):
        cand_idx = bar_idx - pv_r
        if cand_idx >= 0:
            if cand_idx in piv_h_set:
                high_idx_arr.insert(0, cand_idx)
                high_prc_arr.insert(0, float(high[cand_idx]))
                high_rsi_arr.insert(0, float(rsi[cand_idx]))
                if len(high_idx_arr) > 8:
                    high_idx_arr.pop()
                    high_prc_arr.pop()
                    high_rsi_arr.pop()
            if cand_idx in piv_l_set:
                low_idx_arr.insert(0, cand_idx)
                low_prc_arr.insert(0, float(low[cand_idx]))
                low_rsi_arr.insert(0, float(rsi[cand_idx]))
                if len(low_idx_arr) > 8:
                    low_idx_arr.pop()
                    low_prc_arr.pop()
                    low_rsi_arr.pop()

        cur_atr = float(atr[bar_idx])
        cur_high = float(high[bar_idx])
        cur_low = float(low[bar_idx])

        # Check all recent alternating pivot windows, not only the newest high/low pair.
        if internal_state in (0, 3):
            pivots = sorted(
                [(idx, "H", price, rsi_val) for idx, price, rsi_val in zip(high_idx_arr, high_prc_arr, high_rsi_arr)]
                + [(idx, "L", price, rsi_val) for idx, price, rsi_val in zip(low_idx_arr, low_prc_arr, low_rsi_arr)],
                key=lambda pivot: pivot[0],
            )
            candidates = []
            for offset in range(len(pivots) - 3):
                window = pivots[offset : offset + 4]
                if any(window[i][0] >= window[i + 1][0] for i in range(3)):
                    continue
                x_pivot, a_pivot, b_pivot, c_pivot = window
                if (x_pivot[1], a_pivot[1], b_pivot[1], c_pivot[1]) == ("L", "H", "L", "H"):
                    xa_h = a_pivot[2] - x_pivot[2]
                    b_ret = (a_pivot[2] - b_pivot[2]) / xa_h if xa_h != 0 else 0.0
                    ab_h = a_pivot[2] - b_pivot[2]
                    c_ret = (c_pivot[2] - b_pivot[2]) / ab_h if ab_h != 0 else 0.0
                    valid = 0.382 <= b_ret <= 0.618 and c_ret >= 0.382 and c_pivot[2] < a_pivot[2]
                    direction = "BULLISH"
                elif (x_pivot[1], a_pivot[1], b_pivot[1], c_pivot[1]) == ("H", "L", "H", "L"):
                    xa_h = x_pivot[2] - a_pivot[2]
                    b_ret = (b_pivot[2] - a_pivot[2]) / xa_h if xa_h != 0 else 0.0
                    ab_h = b_pivot[2] - a_pivot[2]
                    c_ret = (b_pivot[2] - c_pivot[2]) / ab_h if ab_h != 0 else 0.0
                    valid = 0.382 <= b_ret <= 0.618 and c_ret >= 0.382 and c_pivot[2] > a_pivot[2]
                    direction = "BEARISH"
                else:
                    continue
                if valid:
                    candidates.append((window, direction, xa_h))

            for candidate, direction, xa_h in reversed(candidates):
                x_pivot, a_pivot, b_pivot, c_pivot = candidate
                candidate_key = (
                    direction,
                    x_pivot[0],
                    a_pivot[0],
                    b_pivot[0],
                    c_pivot[0],
                )
                if candidate_key in retired_candidate_keys:
                    continue
                cand_d = a_pivot[2] - (0.886 * xa_h) if direction == "BULLISH" else a_pivot[2] + (0.886 * xa_h)
                cand_sl = (
                    a_pivot[2] - (1.113 * xa_h) - (cur_atr * atr_m)
                    if direction == "BULLISH"
                    else a_pivot[2] + (1.113 * xa_h) + (cur_atr * atr_m)
                )
                invalid_side = (
                    cur_high > a_pivot[2] or cur_low <= cand_sl
                    if direction == "BULLISH"
                    else cur_low < a_pivot[2] or cur_high >= cand_sl
                )
                if invalid_side:
                    retired_candidate_keys.add(candidate_key)
                    continue

                internal_state = 1
                pattern_type = direction
                error_msg = ""
                active_candidate_key = candidate_key
                x_idx, x_price = x_pivot[0], x_pivot[2]
                a_idx, a_price = a_pivot[0], a_pivot[2]
                b_idx, b_price = b_pivot[0], b_pivot[2]
                c_idx, c_price = c_pivot[0], c_pivot[2]
                b_rsi = b_pivot[3]
                tp1_hit = False
                tp2_hit = False
                d_price = cand_d
                price_sl = cand_sl
                price_tp1 = price_tp2 = price_tp3 = np.nan
                break

        if internal_state == 1:
            if pattern_type == "BULLISH":
                if cur_high > a_price:
                    internal_state = 3
                    error_msg = "C Crossed Point A High"
                    if active_candidate_key is not None:
                        retired_candidate_keys.add(active_candidate_key)
                elif cur_low <= price_sl:
                    internal_state = 3
                    error_msg = "Price Violated Stop Loss"
                    if active_candidate_key is not None:
                        retired_candidate_keys.add(active_candidate_key)
                elif cur_low <= d_price:
                    internal_state = 2
                    ad_h = abs(a_price - d_price)
                    price_tp1 = d_price + (0.382 * ad_h)
                    price_tp2 = d_price + (0.500 * ad_h)
                    price_tp3 = d_price + (0.618 * ad_h)
            elif pattern_type == "BEARISH":
                if cur_low < a_price:
                    internal_state = 3
                    error_msg = "C Crossed Point A Low"
                    if active_candidate_key is not None:
                        retired_candidate_keys.add(active_candidate_key)
                elif cur_high >= price_sl:
                    internal_state = 3
                    error_msg = "Price Violated Stop Loss"
                    if active_candidate_key is not None:
                        retired_candidate_keys.add(active_candidate_key)
                elif cur_high >= d_price:
                    internal_state = 2
                    ad_h = abs(d_price - a_price)
                    price_tp1 = d_price - (0.382 * ad_h)
                    price_tp2 = d_price - (0.500 * ad_h)
                    price_tp3 = d_price - (0.618 * ad_h)

        if internal_state == 2:
            if pattern_type == "BULLISH":
                if cur_high >= price_tp1:
                    tp1_hit = True
                if cur_high >= price_tp2:
                    tp2_hit = True
                if cur_high >= price_tp3 or cur_low <= price_sl:
                    internal_state = 0
                    if active_candidate_key is not None:
                        retired_candidate_keys.add(active_candidate_key)
                        active_candidate_key = None
            elif pattern_type == "BEARISH":
                if cur_low <= price_tp1:
                    tp1_hit = True
                if cur_low <= price_tp2:
                    tp2_hit = True
                if cur_low <= price_tp3 or cur_high >= price_sl:
                    internal_state = 0
                    if active_candidate_key is not None:
                        retired_candidate_keys.add(active_candidate_key)
                        active_candidate_key = None

    last_i = len(df) - 1
    cur_close = float(close[last_i])
    cur_rsi = round(float(rsi[last_i]), 2)
    cur_k = round(float(stoch_k[last_i]), 2)
    cur_d = round(float(stoch_d[last_i]), 2)
    cur_ema = float(ema_trend[last_i])
    cur_atr = float(atr[last_i])
    avg_atr = float(np.nanmean(atr[max(0, last_i - 30) : last_i + 1])) or cur_atr

    vol_recent = float(np.nanmean(volume[max(0, last_i - 5) : last_i + 1]))
    vol_base = float(np.nanmean(volume[max(0, last_i - 30) : last_i + 1])) or 1.0
    vol_ratio = vol_recent / vol_base

    overstretched = False
    if internal_state == 1:
        if pattern_type == "BULLISH" and cur_close < float(lower_sigma[last_i]):
            overstretched = True
        elif pattern_type == "BEARISH" and cur_close > float(upper_sigma[last_i]):
            overstretched = True

    conf_score = 0
    bad_confluences: List[str] = []
    momentum_note = f"Live RSI: {cur_rsi:.1f} | Stoch K/D: {cur_k:.1f}/{cur_d:.1f}"

    if internal_state in (1, 2):
        rsi_div = False
        stoch_ok = False
        trend_ok = False
        if pattern_type == "BULLISH":
            rsi_div = (not np.isnan(b_rsi)) and (d_price <= b_price) and (cur_rsi > b_rsi)
            stoch_ok = (cur_k < 50.0) and (cur_k >= cur_d - 4.0)
            trend_ok = cur_close > cur_ema
            momentum_note = f"Live RSI {cur_rsi:.1f} · Stoch K/D {cur_k:.1f}/{cur_d:.1f}"
            if not rsi_div:
                bad_confluences.append(f"RSI {cur_rsi:.1f} (no fresh bullish div)")
            if not stoch_ok:
                bad_confluences.append(f"Stoch K/D {cur_k:.1f}/{cur_d:.1f}")
            if not trend_ok:
                bad_confluences.append("Price below Trend EMA")
        elif pattern_type == "BEARISH":
            rsi_div = (not np.isnan(b_rsi)) and (d_price >= b_price) and (cur_rsi < b_rsi)
            stoch_ok = (cur_k > 50.0) and (cur_k <= cur_d + 4.0)
            trend_ok = cur_close < cur_ema
            momentum_note = f"Live RSI {cur_rsi:.1f} · Stoch K/D {cur_k:.1f}/{cur_d:.1f}"
            if not rsi_div:
                bad_confluences.append(f"RSI {cur_rsi:.1f} (no fresh bearish div)")
            if not stoch_ok:
                bad_confluences.append(f"Stoch K/D {cur_k:.1f}/{cur_d:.1f}")
            if not trend_ok:
                bad_confluences.append("Price above Trend EMA")
        conf_score = int(rsi_div) + int(stoch_ok) + int(trend_ok)

    conf_pct = round((conf_score / 3.0) * 100.0, 1)

    if internal_state == 1:
        status_label = "READY TO BE"
        status_desc = "WAIT (Overstretched)" if overstretched else "READY (Execute)"
        base = "W" if overstretched else "R"
        sig_code = f"{base}{conf_score}"
    elif internal_state == 2:
        status_label = "CONFIRMED"
        status_desc = f"{pattern_type} ACTIVE"
        sig_code = f"C{conf_score}"
    elif internal_state == 3:
        status_label = "IDLE"
        status_desc = f"INVALID: {error_msg}" if error_msg else "INVALID"
        sig_code = "-"
    else:
        status_label = "IDLE"
        status_desc = "Hunting Waves"
        sig_code = "-"

    piv_h_list = sorted(piv_h_set)
    piv_l_list = sorted(piv_l_set)
    supports = [float(low[i]) for i in piv_l_list if float(low[i]) < cur_close]
    resistances = [float(high[i]) for i in piv_h_list if float(high[i]) > cur_close]
    nearest_support = max(supports) if supports else None
    nearest_resistance = min(resistances) if resistances else None

    zone_low: Optional[float] = None
    zone_high: Optional[float] = None
    optimal_zone_low: Optional[float] = None
    optimal_zone_high: Optional[float] = None
    secondary_sl: Optional[float] = None
    break_even_sl: Optional[float] = None
    bias_change_level: Optional[float] = None
    tp_obstacle_note = "Clear path"
    zone_label = "-"
    beyond_optimal_entry = False
    optimal_entry_status = "-"

    score_adjustments: List[str] = []
    total_score = 45 + (conf_score * 15) if internal_state in (1, 2) else 0

    if internal_state in (1, 2) and not np.isnan(d_price) and not np.isnan(price_sl):
        d_f = float(d_price)
        sl_f = float(price_sl)
        tp1_f = None if np.isnan(price_tp1) else float(price_tp1)
        zone_low = float(min(d_f, sl_f))
        zone_high = float(max(d_f, sl_f))
        zone_label = "Demand Zone (Reversal)" if pattern_type == "BULLISH" else "Supply Zone (Reversal)"

        opt_pad = max(abs(d_f) * 0.0035, cur_atr * 0.25)
        optimal_zone_low = d_f - opt_pad
        optimal_zone_high = d_f + opt_pad

        secondary_sl = compute_dynamic_secondary_sl(
            direction=pattern_type,
            live_price=cur_close,
            entry_d=d_f,
            primary_sl=sl_f,
            tp1=tp1_f,
            atr_val=cur_atr,
            recent_swing_low=nearest_support,
            recent_swing_high=nearest_resistance,
        )

        if pattern_type == "BULLISH":
            be_buf = max(abs(d_f) * 0.0005, cur_atr * 0.05)
            break_even_sl = float(d_f + be_buf)
            bias_change_level = float(min(b_price, cur_ema)) if not np.isnan(b_price) else cur_ema
            if cur_close < d_f - opt_pad:
                beyond_optimal_entry = True
                optimal_entry_status = "Below D Zone (Deep Pullback / Active)"
            elif abs(cur_close - d_f) <= opt_pad:
                optimal_entry_status = "In Optimal Reversal Zone"
            else:
                optimal_entry_status = "Wait for Optimal Reversal Zone (Above D)"

            if nearest_resistance is not None and tp1_f is not None and nearest_resistance < tp1_f:
                tp_obstacle_note = f"Resistance wall @ {nearest_resistance:.6f} before TP1"
                total_score -= 8
                score_adjustments.append("-8 (Resistance before TP1)")

        elif pattern_type == "BEARISH":
            be_buf = max(abs(d_f) * 0.0005, cur_atr * 0.05)
            break_even_sl = float(d_f - be_buf)
            bias_change_level = float(max(b_price, cur_ema)) if not np.isnan(b_price) else cur_ema
            if cur_close > d_f + opt_pad:
                beyond_optimal_entry = True
                optimal_entry_status = "Above D Zone (Extended / Active)"
            elif abs(cur_close - d_f) <= opt_pad:
                optimal_entry_status = "In Optimal Reversal Zone"
            else:
                optimal_entry_status = "Wait for Optimal Reversal Zone (Below D)"

            if nearest_support is not None and tp1_f is not None and nearest_support > tp1_f:
                tp_obstacle_note = f"Support wall @ {nearest_support:.6f} before TP1"
                total_score -= 8
                score_adjustments.append("-8 (Support before TP1)")

        if cur_atr > avg_atr * 1.35:
            total_score -= 6
            score_adjustments.append("-6 (High ATR Volatility)")
        elif cur_atr <= avg_atr * 1.1:
            total_score += 5
            score_adjustments.append("+5 (Controlled ATR Volatility)")

        if vol_ratio >= 1.25:
            total_score += 6
            score_adjustments.append("+6 (Strong Volume)")
        elif vol_ratio < 0.7:
            total_score -= 5
            score_adjustments.append("-5 (Low Volume)")

    total_score = int(max(0, min(100, total_score)))

    pivots: Dict[str, Tuple[int, float]] = {}
    leg_statuses: Dict[str, str] = {}
    if internal_state in (1, 2) and x_idx >= 0:
        pivots = {
            "X": (x_idx, float(x_price)),
            "A": (a_idx, float(a_price)),
            "B": (b_idx, float(b_price)),
            "C": (c_idx, float(c_price)),
        }
        leg_statuses = {
            "Leg X -> A": "FORMED",
            "Leg A -> B": "FORMED",
            "Leg B -> C": "FORMED",
            "Leg C -> D": "FORMED" if internal_state == 2 else "EXPECTED",
        }

    return BatScanResult(
        symbol=symbol,
        coin=coin,
        timeframe=timeframe,
        state=internal_state,
        status_label=status_label,
        status_desc=status_desc,
        error_msg=error_msg,
        sig_code=sig_code,
        pattern_type=pattern_type,
        overstretched=overstretched,
        conf_score=conf_score,
        conf_pct=conf_pct,
        total_score=total_score,
        score_adjustments=score_adjustments,
        bad_confluences=bad_confluences,
        rsi_val=cur_rsi,
        stoch_k_val=cur_k,
        stoch_d_val=cur_d,
        momentum_note=momentum_note,
        entry_d=None if np.isnan(d_price) else float(d_price),
        optimal_zone_low=optimal_zone_low,
        optimal_zone_high=optimal_zone_high,
        sl=None if np.isnan(price_sl) else float(price_sl),
        secondary_sl=secondary_sl,
        break_even_sl=break_even_sl,
        bias_change_level=bias_change_level,
        tp1=None if np.isnan(price_tp1) else float(price_tp1),
        tp2=None if np.isnan(price_tp2) else float(price_tp2),
        tp3=None if np.isnan(price_tp3) else float(price_tp3),
        tp1_hit=tp1_hit,
        tp2_hit=tp2_hit,
        nearest_support=nearest_support,
        nearest_resistance=nearest_resistance,
        tp_obstacle_note=tp_obstacle_note,
        zone_low=zone_low,
        zone_high=zone_high,
        zone_label=zone_label,
        beyond_optimal_entry=beyond_optimal_entry,
        optimal_entry_status=optimal_entry_status,
        last_close=cur_close,
        pivots=pivots,
        leg_statuses=leg_statuses,
    )


def enrich_multi_timeframe_context(results: List[BatScanResult]) -> List[BatScanResult]:
    by_coin: Dict[str, List[BatScanResult]] = {}
    for r in results:
        by_coin.setdefault(r.coin, []).append(r)

    for r in results:
        if r.state not in (1, 2):
            continue
        cur_rank = TF_ORDER.index(r.timeframe) if r.timeframe in TF_ORDER else 0
        higher_results = [
            item
            for item in by_coin.get(r.coin, [])
            if item.timeframe in TF_ORDER and TF_ORDER.index(item.timeframe) > cur_rank
        ]

        notes: List[str] = []
        adj = r.total_score

        for hr in higher_results:
            htf = hr.timeframe
            if hr.status_label == "READY TO BE" and hr.pattern_type == r.pattern_type:
                notes.append(f"{htf} {hr.pattern_type} READY TO BE (D: {hr.entry_d})")
                if r.status_label == "CONFIRMED":
                    adj += 5
                    r.score_adjustments.append(f"+5 ({htf} Same-Dir Forming)")
            elif hr.status_label == "READY TO BE" and hr.pattern_type != r.pattern_type and hr.pattern_type:
                notes.append(f"{htf} {hr.pattern_type} READY TO BE (D: {hr.entry_d})")
                adj -= 7
                r.score_adjustments.append(f"-7 ({htf} Opposing Forming)")
            elif hr.status_label == "CONFIRMED" and hr.pattern_type == r.pattern_type:
                notes.append(f"{htf} {hr.pattern_type} CONFIRMED")
                adj += 6
                r.score_adjustments.append(f"+6 ({htf} Confirmed Alignment)")

        if not notes:
            notes.append("No conflicting higher-timeframe forming pattern")

        r.mtf_notes = notes
        r.total_score = int(max(0, min(100, adj)))

    return results
