from __future__ import annotations

from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import streamlit as st

BINANCE_BASE_URL = "https://fapi.binance.com"
OKX_BASE_URL = "https://www.okx.com"
BYBIT_BASE_URL = "https://api.bybit.com"
KUCOIN_BASE_URL = "https://api.kucoin.com"
KUCOIN_FUTURES_BASE_URL = "https://api-futures.kucoin.com"
GATE_BASE_URL = "https://api.gateio.ws"
COINGECKO_IDS = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "LTC": "litecoin",
    "BNB": "binancecoin",
    "XRP": "ripple",
    "DOGE": "dogecoin",
    "ADA": "cardano",
    "LINK": "chainlink",
    "AVAX": "avalanche-2",
    "DOT": "polkadot",
    "TAO": "bittensor",
    "ARB": "arbitrum",
    "SUI": "sui",
    "APT": "aptos",
    "NEAR": "near",
    "SEI": "sei-network",
    "HYPE": "hyperliquid",
    "FET": "fetch-ai",
    "ONDO": "ondo-finance",
    "INJ": "injective-protocol",
}
COINPAPRIKA_IDS = {
    "BTC": "btc-bitcoin",
    "ETH": "eth-ethereum",
    "SOL": "sol-solana",
    "LTC": "ltc-litecoin",
    "BNB": "bnb-binance-coin",
    "XRP": "xrp-xrp",
    "DOGE": "doge-dogecoin",
    "ADA": "ada-cardano",
    "LINK": "link-chainlink",
    "AVAX": "avax-avalanche",
    "DOT": "dot-polkadot",
    "TAO": "tao-bittensor",
    "ARB": "arb-arbitrum",
    "SUI": "sui-sui",
    "APT": "apt-aptos",
    "NEAR": "near-near-protocol",
    "SEI": "sei-sei",
    "HYPE": "hype-hyperliquid",
    "FET": "fet-fetch-ai",
    "ONDO": "ondo-ondo-finance",
    "INJ": "inj-injective",
}
PKT_TZ = ZoneInfo("Asia/Karachi")

TIMEFRAME_OPTIONS: Dict[str, str] = {
    "1H": "60",
    "2H": "120",
    "4H": "240",
    "1D": "D",
}

TF_ORDER: List[str] = ["1H", "2H", "4H", "1D"]

TF_HOURS: Dict[str, float] = {
    "1H": 1.0,
    "2H": 2.0,
    "4H": 4.0,
    "1D": 24.0,
}

TV_INTERVAL_MAP: Dict[str, str] = {
    "1H": "60",
    "2H": "120",
    "4H": "240",
    "1D": "1D",
}

BINANCE_INTERVAL_MAP: Dict[str, str] = {
    "1H": "1h",
    "2H": "2h",
    "4H": "4h",
    "1D": "1d",
}

GATE_INTERVAL_MAP: Dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1H": "1h",
    "2H": "2h",
    "4H": "4h",
    "1D": "1d",
}

DEFAULT_PERP_SYMBOLS: List[str] = [
    "BTCUSDT.P",
    "ETHUSDT.P",
    "SOLUSDT.P",
    "LTCUSDT.P",
    "BNBUSDT.P",
    "XRPUSDT.P",
    "DOGEUSDT.P",
    "ADAUSDT.P",
    "LINKUSDT.P",
    "AVAXUSDT.P",
    "DOTUSDT.P",
    "TAOUSDT.P",
    "ARBUSDT.P",
    "SUIUSDT.P",
    "APTUSDT.P",
    "NEARUSDT.P",
    "SEIUSDT.P",
    "HYPEUSDT.P",
    "FETUSDT.P",
    "ONDOUSDT.P",
    "INJUSDT.P",
]

DEFAULT_20_SYMBOLS: List[str] = list(DEFAULT_PERP_SYMBOLS)


class MarketDataError(RuntimeError):
    """Raised when a market-data request cannot return a usable result."""


def now_pkt() -> datetime:
    return datetime.now(PKT_TZ)


def format_eta_pkt(hours_ahead: float) -> str:
    target = now_pkt() + timedelta(hours=max(hours_ahead, 0.25))
    return f"~{hours_ahead:.1f}h ({target.strftime('%a %H:%M PKT')})"


def clean_coin_name(symbol: str) -> str:
    s = symbol.upper().split(":")[-1].replace(".P", "").replace("-SWAP", "").replace("-USDT", "")
    for suffix in ("USDT", "USDC", "USD"):
        if s.endswith(suffix) and len(s) > len(suffix):
            return s[: -len(suffix)]
    return s


def to_perp_symbol(symbol: str) -> str:
    s = symbol.upper().split(":")[-1].replace("-", "").strip()
    if s.endswith(".P"):
        return s
    for quote in ("USDT", "USDC", "USD"):
        if s.endswith(quote) and len(s) > len(quote):
            return f"{s}.P"
    return f"{s}USDT.P"


def to_kucoin_symbol(symbol: str) -> str:
    return f"{clean_coin_name(symbol)}-USDT"


def _to_okx_swap(symbol: str) -> str:
    return f"{clean_coin_name(symbol)}-USDT-SWAP"


def _to_bybit_linear(symbol: str) -> str:
    return to_perp_symbol(symbol).replace(".P", "")


def _binance_symbol(symbol: str) -> str:
    value = str(symbol).upper().strip().split("@", 1)[0]
    parts = value.split(":")
    exchanges = {"BINANCE", "BYBIT", "OKX", "OKEX", "KUCOIN", "GATE", "GATEIO", "PERP"}
    if parts[0] in exchanges:
        value = parts[-1]
    elif parts[-1] in exchanges:
        value = parts[0]
    elif len(parts) > 1 and parts[-1] in {"USDT", "USDC", "USD", "BUSD"}:
        value = parts[0]
    elif len(parts) > 1:
        value = parts[-1]

    value = value.replace(".P", "").replace("-SWAP", "").replace("_PERP", "").replace("-PERP", "")
    value = value.replace("/", "").replace("-", "").replace("_", "")
    for quote in ("USDT", "USDC", "BUSD", "USD"):
        if value.endswith(quote):
            return f"{value[:-len(quote)]}USDT"
    return f"{value}USDT"


def _normalize_candles(df: pd.DataFrame, limit: int, source: str) -> pd.DataFrame:
    columns = ["timestamp", "open", "high", "low", "close", "volume"]
    if df.empty:
        return pd.DataFrame(columns=columns)
    if any(column not in df.columns for column in columns):
        raise MarketDataError(f"{source} returned candles with missing OHLCV fields")

    normalized = df.loc[:, columns].copy()
    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True, errors="coerce")
    for column in columns[1:]:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    if normalized.isna().any().any():
        raise MarketDataError(f"{source} returned invalid timestamps or non-numeric OHLCV values")
    if not np.isfinite(normalized[columns[1:]].to_numpy(dtype=float)).all():
        raise MarketDataError(f"{source} returned non-finite OHLCV values")
    normalized = (
        normalized.drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .tail(limit)
        .reset_index(drop=True)
    )
    normalized.attrs["source"] = source
    return normalized


def _binance_candles(binance_sym: str, tf_label: str, limit: int) -> pd.DataFrame:
    if tf_label not in BINANCE_INTERVAL_MAP:
        raise MarketDataError(f"Unsupported Binance USD-M timeframe: {tf_label}")
    if limit < 1:
        raise MarketDataError("Candle limit must be at least one")
    interval = BINANCE_INTERVAL_MAP[tf_label]
    request_limit = min(max(int(limit), 1) + 1, 1500)
    resp = requests.get(
        f"{BINANCE_BASE_URL}/fapi/v1/klines",
        params={"symbol": binance_sym, "interval": interval, "limit": request_limit},
        timeout=10,
    )
    resp.raise_for_status()
    raw = resp.json()
    if not isinstance(raw, list):
        message = raw.get("msg", raw) if isinstance(raw, dict) else raw
        raise MarketDataError(f"Binance USD-M kline API error for {binance_sym}: {message}")
    rows = []
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    for item in raw:
        if not isinstance(item, list) or len(item) < 7:
            raise MarketDataError("Binance USD-M returned a malformed kline")
        if int(item[6]) >= now_ms:
            continue
        rows.append(
            {
                "timestamp": pd.to_datetime(int(item[0]), unit="ms", utc=True),
                "open": item[1],
                "high": item[2],
                "low": item[3],
                "close": item[4],
                "volume": item[5],
            }
        )
    return _normalize_candles(pd.DataFrame(rows), limit, "Binance USD-M")


def _okx_candles(inst_id: str, tf_label: str, limit: int) -> pd.DataFrame:
    okx_bar = {"1H": "1H", "2H": "2H", "4H": "4H", "1D": "1D"}.get(tf_label, "1H")
    resp = requests.get(
        f"{OKX_BASE_URL}/api/v5/market/candles",
        params={"instId": inst_id, "bar": okx_bar, "limit": str(min(limit, 200))},
        timeout=7,
    )
    resp.raise_for_status()
    raw = resp.json().get("data") or []
    if not raw:
        return pd.DataFrame()
    rows = [
        {
            "timestamp": pd.to_datetime(int(item[0]), unit="ms", utc=True),
            "open": float(item[1]),
            "high": float(item[2]),
            "low": float(item[3]),
            "close": float(item[4]),
            "volume": float(item[5]),
        }
        for item in raw
    ]
    return _normalize_candles(pd.DataFrame(rows), limit, "OKX")


def _bybit_candles(bybit_sym: str, tf_label: str, limit: int) -> pd.DataFrame:
    bybit_iv = TIMEFRAME_OPTIONS.get(tf_label, "60")
    resp = requests.get(
        f"{BYBIT_BASE_URL}/v5/market/kline",
        params={"category": "linear", "symbol": bybit_sym, "interval": bybit_iv, "limit": min(limit, 200)},
        timeout=7,
    )
    resp.raise_for_status()
    raw = ((resp.json().get("result") or {}).get("list")) or []
    if not raw:
        return pd.DataFrame()
    rows = [
        {
            "timestamp": pd.to_datetime(int(item[0]), unit="ms", utc=True),
            "open": float(item[1]),
            "high": float(item[2]),
            "low": float(item[3]),
            "close": float(item[4]),
            "volume": float(item[5]),
        }
        for item in raw
    ]
    return _normalize_candles(pd.DataFrame(rows), limit, "Bybit")


def _kucoin_futures_candles(symbol: str, tf_label: str, limit: int) -> pd.DataFrame:
    granularity = {"1H": 60, "2H": 120, "4H": 240, "1D": 1440}.get(tf_label)
    if granularity is None:
        raise MarketDataError(f"Unsupported KuCoin Futures timeframe: {tf_label}")
    base = clean_coin_name(symbol).upper()
    contract = f"{'XBT' if base == 'BTC' else base}USDTM"
    end_time = int(datetime.now().timestamp() * 1000)
    start_time = end_time - granularity * 60 * 1000 * (limit + 1)
    resp = requests.get(
        f"{KUCOIN_FUTURES_BASE_URL}/api/v1/kline/query",
        params={
            "symbol": contract,
            "granularity": granularity,
            "from": start_time,
            "to": end_time,
        },
        timeout=7,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != "200000":
        raise MarketDataError(f"KuCoin Futures returned an API error for {contract}: {payload.get('msg')}")
    raw = payload.get("data") or []
    rows = []
    for item in raw:
        if not isinstance(item, list) or len(item) < 6:
            raise MarketDataError(f"KuCoin Futures returned malformed candles for {contract}")
        timestamp = int(item[0])
        rows.append(
            {
                "timestamp": pd.to_datetime(timestamp, unit="ms" if timestamp > 10**12 else "s", utc=True),
                "open": item[1],
                "high": item[2],
                "low": item[3],
                "close": item[4],
                "volume": item[5],
            }
        )
    return _normalize_candles(pd.DataFrame(rows), limit, "KuCoin")


@st.cache_data(ttl=30, show_spinner=False)
def fetch_exchange_klines(
    provider: str,
    symbol: str,
    tf_label: str,
    limit: int = 500,
    refresh_generation: int = 0,
    minimum_bars: int = 1,
) -> pd.DataFrame:
    if minimum_bars < 1:
        raise MarketDataError("Minimum candle history must be at least one bar")
    fetchers = {
        "Binance USD-M": lambda: _binance_candles(_binance_symbol(symbol), tf_label, limit),
        "OKX": lambda: _okx_candles(_to_okx_swap(symbol), tf_label, limit),
        "Gate.io": lambda: fetch_gate_klines(
            symbol,
            tf_label,
            limit=limit,
            refresh_generation=refresh_generation,
            minimum_bars=minimum_bars,
        ),
        "KuCoin": lambda: _kucoin_futures_candles(symbol, tf_label, limit),
    }
    if provider not in fetchers:
        raise MarketDataError(f"Unsupported exchange feed: {provider}")
    frame = fetchers[provider]()
    if frame is None or frame.empty:
        raise MarketDataError(f"{provider} returned no candles for {symbol} {tf_label}")
    normalized = _normalize_candles(frame, limit, provider)
    if len(normalized) < minimum_bars:
        raise MarketDataError(
            f"{provider}: insufficient candle history ({len(normalized)} bars; need {minimum_bars})"
        )
    return normalized


@st.cache_data(ttl=25, show_spinner=False)
def fetch_perp_klines(
    symbol: str,
    tf_label: str,
    limit: int = 500,
    refresh_generation: int = 0,
    minimum_bars: int = 1,
) -> pd.DataFrame:
    """
    Fetches perpetual swap futures OHLCV candles.
    Primary: Binance USD-M perpetuals; fallback: Bybit, OKX, KuCoin, then Gate.io.
    """
    if minimum_bars < 1:
        raise MarketDataError("Minimum candle history must be at least one bar")
    binance_sym = _binance_symbol(symbol)
    swap_id = _to_okx_swap(symbol)
    bybit_sym = _to_bybit_linear(symbol)
    errors: List[str] = []

    for provider, fn, arg in (
        ("Binance USD-M", _binance_candles, binance_sym),
        ("Bybit", _bybit_candles, bybit_sym),
        ("OKX", _okx_candles, swap_id),
    ):
        try:
            df = fn(arg, tf_label, limit)
            if df is not None and not df.empty:
                normalized = _normalize_candles(df, limit, provider)
                if len(normalized) < minimum_bars:
                    errors.append(
                        f"{provider}: insufficient candle history "
                        f"({len(normalized)} bars; need {minimum_bars})"
                    )
                    continue
                normalized.attrs["fallback_errors"] = list(errors)
                return normalized
            errors.append(f"{provider}: no candle data")
        except Exception as exc:
            errors.append(f"{provider}: {exc}")

    kc_type = {"1H": "1hour", "2H": "2hour", "4H": "4hour", "1D": "1day"}.get(tf_label, "1hour")
    try:
        resp = requests.get(
            f"{KUCOIN_BASE_URL}/api/v1/market/candles",
            params={"symbol": to_kucoin_symbol(symbol), "type": kc_type},
            timeout=7,
        )
        resp.raise_for_status()
        raw = resp.json().get("data") or []
        if raw:
            rows = [
                {
                    "timestamp": pd.to_datetime(int(item[0]), unit="s", utc=True),
                    "open": float(item[1]),
                    "close": float(item[2]),
                    "high": float(item[3]),
                    "low": float(item[4]),
                    "volume": float(item[5]),
                }
                for item in raw[:limit]
            ]
            normalized = _normalize_candles(pd.DataFrame(rows), limit, "KuCoin")
            if len(normalized) < minimum_bars:
                errors.append(
                    f"KuCoin: insufficient candle history ({len(normalized)} bars; need {minimum_bars})"
                )
            else:
                normalized.attrs["fallback_errors"] = list(errors)
                return normalized
        else:
            errors.append("KuCoin: no candle data")
    except Exception as exc:
        errors.append(f"KuCoin: {exc}")

    try:
        gate_df = fetch_gate_klines(
            symbol,
            tf_label,
            limit=limit,
            refresh_generation=refresh_generation,
            minimum_bars=minimum_bars,
        )
        gate_df.attrs["fallback_errors"] = list(errors)
        return gate_df
    except Exception as exc:
        errors.append(f"Gate.io: {exc}")

    raise MarketDataError(
        f"No perpetual candles for {_binance_symbol(symbol)} {tf_label} from Binance USD-M or fallbacks "
        f"({'; '.join(errors)})"
    )


@st.cache_data(ttl=30, show_spinner=False)
def fetch_gate_klines(
    coin_or_sym: str,
    tf_label: str,
    limit: int = 250,
    refresh_generation: int = 0,
    minimum_bars: int = 1,
) -> pd.DataFrame:
    contract = f"{clean_coin_name(coin_or_sym).upper()}_USDT"
    interval = GATE_INTERVAL_MAP.get(tf_label, "1h")
    if minimum_bars < 1:
        raise MarketDataError("Minimum candle history must be at least one bar")
    try:
        resp = requests.get(
            f"{GATE_BASE_URL}/api/v4/futures/usdt/candlesticks",
            params={"contract": contract, "interval": interval, "limit": min(limit, 500)},
            timeout=8,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not isinstance(rows, list) or not rows:
            raise MarketDataError(f"Gate.io returned no candles for {contract} {tf_label}")
        sorted_rows = sorted(
            [row for row in rows if isinstance(row, dict)],
            key=lambda row: float(row.get("t", 0.0)),
        )
        records = [
            {
                "timestamp": pd.to_datetime(int(row.get("t", 0)), unit="s", utc=True),
                "open": float(row.get("o", 0.0)),
                "high": float(row.get("h", 0.0)),
                "low": float(row.get("l", 0.0)),
                "close": float(row.get("c", 0.0)),
                "volume": float(row.get("v", row.get("sum", 0.0)) or 0.0),
            }
            for row in sorted_rows
        ]
        frame = pd.DataFrame(records).sort_values("timestamp").tail(limit).reset_index(drop=True)
        numeric_columns = ["open", "high", "low", "close", "volume"]
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[["timestamp", *numeric_columns]].isna().any().any() or not np.isfinite(
            frame[numeric_columns].to_numpy(dtype=float)
        ).all():
            raise MarketDataError(f"Gate.io returned malformed candles for {contract} {tf_label}")
        if len(frame) < minimum_bars:
            raise MarketDataError(
                f"Gate.io returned insufficient candle history for {contract} {tf_label}: "
                f"{len(frame)} bars; need {minimum_bars}"
            )
        frame.attrs["source"] = "Gate.io"
        return frame
    except Exception as exc:
        raise MarketDataError(f"Gate.io candle request failed for {contract} {tf_label}: {exc}") from exc


def fetch_kucoin_klines(symbol: str, tf_label: str, limit: int = 500) -> pd.DataFrame:
    return fetch_perp_klines(symbol, tf_label, limit=limit)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_perp_last_price(symbol: str, refresh_generation: int = 0) -> Optional[float]:
    binance_sym = _binance_symbol(symbol)
    errors: List[str] = []
    for endpoint, label, price_key in (
        ("/fapi/v1/ticker/price", "last", "price"),
        ("/fapi/v1/premiumIndex", "mark", "markPrice"),
    ):
        try:
            resp = requests.get(
                f"{BINANCE_BASE_URL}{endpoint}",
                params={"symbol": binance_sym},
                timeout=6,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("code") is not None and data.get("msg"):
                raise MarketDataError(f"Binance USD-M {label} API error for {binance_sym}: {data['msg']}")
            price = float(data[price_key])
            if np.isfinite(price) and price > 0:
                return price
            errors.append(f"Binance USD-M {label}: invalid price")
        except Exception as exc:
            errors.append(f"Binance USD-M {label}: {exc}")

    swap_id = _to_okx_swap(symbol)
    try:
        resp = requests.get(
            f"{OKX_BASE_URL}/api/v5/market/ticker",
            params={"instId": swap_id},
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        if data and data[0].get("last") is not None:
            price = float(data[0]["last"])
            if np.isfinite(price) and price > 0:
                return price
        errors.append("OKX last: no valid price")
    except Exception as exc:
        errors.append(f"OKX last: {exc}")

    bybit_sym = _to_bybit_linear(symbol)
    try:
        resp = requests.get(
            f"{BYBIT_BASE_URL}/v5/market/tickers",
            params={"category": "linear", "symbol": bybit_sym},
            timeout=6,
        )
        resp.raise_for_status()
        items = ((resp.json().get("result") or {}).get("list")) or []
        if items and items[0].get("lastPrice") is not None:
            price = float(items[0]["lastPrice"])
            if np.isfinite(price) and price > 0:
                return price
        errors.append("Bybit last: no valid price")
    except Exception as exc:
        errors.append(f"Bybit last: {exc}")

    raise MarketDataError(f"No perpetual price for {binance_sym} ({'; '.join(errors)})")


@st.cache_data(ttl=15, show_spinner=False)
def fetch_binance_reference_price(
    symbol: str,
    refresh_generation: int = 0,
    cache_buster: int = 0,
) -> Tuple[Optional[float], str]:
    binance_sym = _binance_symbol(symbol)
    coin = clean_coin_name(symbol).upper()
    errors: List[str] = []
    for endpoint, price_key in (
        ("/fapi/v1/ticker/price", "price"),
        ("/fapi/v1/premiumIndex", "markPrice"),
    ):
        try:
            resp = requests.get(
                f"{BINANCE_BASE_URL}{endpoint}",
                params={"symbol": binance_sym},
                timeout=6,
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("code") is not None and payload.get("msg"):
                raise MarketDataError(str(payload["msg"]))
            price = float(payload[price_key])
            if np.isfinite(price) and price > 0:
                return price, "Binance USD-M"
            errors.append(f"{endpoint}: invalid price")
        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")

    aggregator_requests = []
    coingecko_id = COINGECKO_IDS.get(coin)
    if coingecko_id:
        aggregator_requests.append(
            (
                "CoinGecko USD",
                "https://api.coingecko.com/api/v3/simple/price",
                {"ids": coingecko_id, "vs_currencies": "usd"},
                lambda payload: payload.get(coingecko_id, {}).get("usd"),
            )
        )
    aggregator_requests.append(
        (
            "CryptoCompare USD",
            "https://min-api.cryptocompare.com/data/price",
            {"fsym": coin, "tsyms": "USD"},
            lambda payload: payload.get("USD"),
        )
    )
    coinpaprika_id = COINPAPRIKA_IDS.get(coin)
    if coinpaprika_id:
        aggregator_requests.append(
            (
                "CoinPaprika USD",
                f"https://api.coinpaprika.com/v1/tickers/{coinpaprika_id}",
                {"quotes": "USD"},
                lambda payload: (payload.get("quotes") or {}).get("USD", {}).get("price"),
            )
        )
    for label, url, params, get_value in aggregator_requests:
        try:
            response = requests.get(url, params=params, timeout=5)
            response.raise_for_status()
            payload = response.json()
            value = get_value(payload)
            price = float(value)
            if np.isfinite(price) and price > 0:
                return price, label
            errors.append(f"{label}: invalid price")
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    exchange_prices: List[Tuple[str, float]] = []
    try:
        response = requests.get(
            f"{OKX_BASE_URL}/api/v5/market/ticker",
            params={"instId": _to_okx_swap(symbol)},
            timeout=5,
        )
        response.raise_for_status()
        rows = response.json().get("data") or []
        if rows:
            price = float(rows[0].get("last"))
            if np.isfinite(price) and price > 0:
                exchange_prices.append(("OKX", price))
    except Exception as exc:
        errors.append(f"OKX ticker: {exc}")

    try:
        response = requests.get(
            f"{GATE_BASE_URL}/api/v4/futures/usdt/tickers",
            params={"contract": f"{coin}_USDT"},
            timeout=5,
        )
        response.raise_for_status()
        rows = response.json()
        if isinstance(rows, list) and rows:
            price = float(rows[0].get("last") or rows[0].get("mark_price"))
            if np.isfinite(price) and price > 0:
                exchange_prices.append(("Gate.io", price))
    except Exception as exc:
        errors.append(f"Gate.io ticker: {exc}")

    try:
        contract = f"{'XBT' if coin == 'BTC' else coin}USDTM"
        response = requests.get(
            f"{KUCOIN_FUTURES_BASE_URL}/api/v1/ticker",
            params={"symbol": contract},
            timeout=5,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data") or {}
        value = data.get("price") or data.get("lastTradePrice")
        if payload.get("code") == "200000" and value is not None:
            price = float(value)
            if np.isfinite(price) and price > 0:
                exchange_prices.append(("KuCoin", price))
    except Exception as exc:
        errors.append(f"KuCoin ticker: {exc}")

    if exchange_prices:
        price = float(np.median([value for _, value in exchange_prices]))
        if len(exchange_prices) == 1:
            source = f"{exchange_prices[0][0]} swap ticker"
        else:
            source = "Swap ticker consensus (" + ", ".join(name for name, _ in exchange_prices) + ")"
        return price, source
    return None, "Unavailable"


def print_perp_market_data_diagnostic(
    symbol: str,
    timeframe: str,
    limit: int = 500,
) -> Dict[str, object]:
    candles = fetch_perp_klines(symbol, timeframe, limit=limit)
    latest_price = fetch_perp_last_price(symbol)
    first_timestamp = candles["timestamp"].iloc[0].isoformat() if not candles.empty else None
    last_timestamp = candles["timestamp"].iloc[-1].isoformat() if not candles.empty else None
    diagnostic: Dict[str, object] = {
        "symbol": _binance_symbol(symbol),
        "timeframe": timeframe,
        "fetch_count": len(candles),
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "latest_price": latest_price,
        "source": candles.attrs.get("source", "unknown"),
    }
    print(
        f"{diagnostic['symbol']} {timeframe}: fetched={diagnostic['fetch_count']} "
        f"first={first_timestamp} last={last_timestamp} latest_price={latest_price} "
        f"source={diagnostic['source']}"
    )
    return diagnostic


def fetch_kucoin_last_price(symbol: str) -> Optional[float]:
    return fetch_perp_last_price(symbol)


@st.cache_data(ttl=25, show_spinner=False)
def fetch_web_reference_prices(coin: str, tf_label: str = "1H", limit: int = 80) -> Tuple[Optional[float], List[float]]:
    bybit_sym = f"{coin.upper()}USDT"
    try:
        df_alt = _bybit_candles(bybit_sym, tf_label, limit)
        if df_alt is not None and not df_alt.empty:
            closes = [float(x) for x in df_alt["close"].tolist()]
            return closes[-1], closes
    except Exception:
        pass

    try:
        resp = requests.get(
            f"{KUCOIN_BASE_URL}/api/v1/market/orderbook/level1",
            params={"symbol": f"{coin.upper()}-USDT"},
            timeout=5,
        )
        resp.raise_for_status()
        p = ((resp.json().get("data") or {}).get("price"))
        if p is not None:
            val = float(p)
            return val, [val]
    except Exception:
        pass

    return None, []


def fetch_market_data_batch(
    targets: List[Tuple[str, str]],
    refresh_generation: int = 0,
    limit: int = 500,
    minimum_bars: int = 1,
) -> Tuple[
    Dict[Tuple[str, str], Dict[str, pd.DataFrame]],
    Dict[str, Tuple[Optional[float], str]],
    List[str],
]:
    providers = ("Binance USD-M", "OKX", "Gate.io", "KuCoin")
    frames: Dict[Tuple[str, str], Dict[str, pd.DataFrame]] = {}
    references: Dict[str, Tuple[Optional[float], str]] = {}
    errors: List[str] = []
    unique_targets = list(dict.fromkeys(targets))
    coins = list(dict.fromkeys(clean_coin_name(symbol) for symbol, _ in unique_targets))
    futures = {}

    with ThreadPoolExecutor(max_workers=8) as executor:
        for symbol, timeframe in unique_targets:
            key = (clean_coin_name(symbol), timeframe)
            frames[key] = {}
            for provider in providers:
                future = executor.submit(
                    fetch_exchange_klines,
                    provider,
                    symbol,
                    timeframe,
                    limit,
                    refresh_generation,
                    minimum_bars,
                )
                futures[future] = ("candles", key, provider)
        for coin in coins:
            future = executor.submit(
                fetch_binance_reference_price,
                coin,
                refresh_generation,
            )
            futures[future] = ("reference", coin, "Binance USD-M")

        for future in as_completed(futures):
            task_type, target, provider = futures[future]
            try:
                data = future.result()
                if task_type == "candles":
                    frames[target][provider] = data
                else:
                    references[target] = data
            except Exception as exc:
                if task_type == "reference":
                    references[target] = (None, "Unavailable")
                errors.append(f"{target[0] if task_type == 'candles' else target} "
                              f"{target[1] if task_type == 'candles' else ''} "
                              f"{provider}: {exc}".strip())
    return frames, references, errors


def compute_price_correlation(df_primary: pd.DataFrame, ref_closes: List[float]) -> Dict[str, object]:
    if df_primary is None or df_primary.empty or len(ref_closes) < 5:
        return {"corr": None, "label": "N/A", "spread_pct": None}

    p_closes = df_primary["close"].tail(len(ref_closes)).to_numpy(dtype=float)
    r_closes = np.asarray(ref_closes[-len(p_closes) :], dtype=float)
    if len(p_closes) != len(r_closes) or len(p_closes) < 5:
        return {"corr": None, "label": "N/A", "spread_pct": None}

    if np.std(p_closes) == 0 or np.std(r_closes) == 0:
        corr_val = 1.0
    else:
        corr_val = float(np.corrcoef(p_closes, r_closes)[0, 1])

    spread_pct = float(((p_closes[-1] - r_closes[-1]) / r_closes[-1]) * 100.0) if r_closes[-1] else 0.0
    label = "Strong" if corr_val >= 0.90 else ("Moderate" if corr_val >= 0.65 else "Diverging")
    return {"corr": round(corr_val, 4), "label": label, "spread_pct": round(spread_pct, 4)}


def fetch_liquidation_snapshot(coin: str, last_price: Optional[float]) -> Dict[str, Optional[float] | str]:
    if last_price is None or last_price <= 0:
        return {
            "liq_bias": "Neutral",
            "nearest_liq_level": None,
            "liq_note": "Awaiting perp swap price data",
        }
    upper_liq = last_price * 1.018
    lower_liq = last_price * 0.982
    return {
        "liq_bias": "Long/Short Pockets Active",
        "upper_liq": upper_liq,
        "lower_liq": lower_liq,
        "nearest_liq_level": upper_liq if last_price >= (upper_liq + lower_liq) / 2 else lower_liq,
        "liq_note": f"Lower ~{lower_liq:.6f} / Upper ~{upper_liq:.6f}",
    }


def compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_stoch_rsi(
    rsi: pd.Series, stoch_len: int = 14, smooth_k: int = 3, smooth_d: int = 3
) -> Tuple[pd.Series, pd.Series]:
    min_rsi = rsi.rolling(stoch_len, min_periods=1).min()
    max_rsi = rsi.rolling(stoch_len, min_periods=1).max()
    denom = (max_rsi - min_rsi).replace(0.0, np.nan)
    raw_k = ((rsi - min_rsi) / denom * 100.0).fillna(50.0)
    k = raw_k.rolling(smooth_k, min_periods=1).mean()
    d = k.rolling(smooth_d, min_periods=1).mean()
    return k, d


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean().bfill()
