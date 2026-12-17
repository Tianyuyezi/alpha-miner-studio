from __future__ import annotations

import concurrent.futures
import datetime as dt
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests

from engine.hft.feature_core import (
    BASE_19_BINANCE_FEATURES,
    HFT_SYMBOLS,
    PARQUET_BASE_20_COLS,
    compute_1m_features_single_source,
)
from engine.hft.hft_engine import BANNED_LEAKY_COLS, HFT_1M_PANEL_PATH
from engine.registry.store import STUDIO_ROOT

HFT_LIVE_MASTER_PARQUET = STUDIO_ROOT / "storage" / "parquet" / "hft_1m_live_master.parquet"
HFT_RAW_RING_CACHE_PARQUET = STUDIO_ROOT / "storage" / "parquet" / "hft_1m_raw_ring_cache.parquet"

CORE_BASE_20 = PARQUET_BASE_20_COLS

MEXC_SYM_MAP = {
    "BTCUSDT": "BTC_USDT",
    "ETHUSDT": "ETH_USDT",
    "SOLUSDT": "SOL_USDT",
    "BNBUSDT": "BNB_USDT",
}


def _fetch_one_mexc_ticker(std_sym: str, msym: str, timeout: float = 8.0) -> tuple[str, dict[str, Any] | None]:
    try:
        r = requests.get(
            "https://contract.mexc.com/api/v1/contract/ticker",
            params={"symbol": msym},
            headers={"User-Agent": "AlphaMinerStudio/2.0"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return std_sym, None
        row = r.json().get("data")
        if not isinstance(row, dict):
            return std_sym, None
        last_p = float(row.get("lastPrice") or 0.0)
        if last_p <= 0:
            return std_sym, None
        bid1 = float(row.get("bid1") or last_p)
        ask1 = float(row.get("ask1") or last_p)
        spread_bps = (ask1 - bid1) / max(last_p, 1e-9) * 10000.0
        return std_sym, {
            "mexc_symbol": msym,
            "last": round(last_p, 6),
            "bid1": round(bid1, 6),
            "ask1": round(ask1, 6),
            "spread_bps": round(max(spread_bps, 0.0), 3),
            "funding_bps": round(float(row.get("fundingRate") or 0.0) * 10000.0, 3),
            "volume24_usdt": round(float(row.get("amount24") or 0.0), 1),
            "ts_ms": int(row.get("timestamp") or int(time.time() * 1000)),
        }
    except Exception:
        return std_sym, None


def fetch_mexc_live_tickers(timeout: float = 8.0) -> dict[str, dict[str, Any]]:
    """Fetch MEXC USDT-M Futures real-time bid1/ask1/last/funding across all 4 HFT coins in parallel."""
    out: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_fetch_one_mexc_ticker, std_s, msym, timeout) for std_s, msym in MEXC_SYM_MAP.items()]
        for fut in futs:
            std_s, data = fut.result()
            if data is not None:
                out[std_s] = data
    return out


def _get_json_retry(sess: requests.Session, url: str, params: dict[str, Any], timeout: float = 10.0) -> Any | None:
    for attempt in range(2):
        try:
            r = sess.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
        except Exception:
            if attempt == 0:
                time.sleep(0.35)
    return None


def fetch_binance_1m_range(sym: str, start_ms: int, end_ms: int, timeout: float = 10.0) -> dict[str, np.ndarray] | None:
    """Paginate Binance Futures 1m klines & premiumIndexKlines from start_ms to end_ms.

    Causality: timestamps are normalized to `available_time_ms = close_time_ms + 1` (exact match with v3_factors.py).
    """
    sess = requests.Session()
    all_k: list[list[Any]] = []
    cur = start_ms
    while cur < end_ms:
        chunk = _get_json_retry(
            sess,
            "https://fapi.binance.com/fapi/v1/klines",
            {"symbol": sym, "interval": "1m", "startTime": cur, "endTime": end_ms, "limit": 1500},
            timeout=timeout,
        )
        if not chunk:
            break
        all_k.extend(chunk)
        last_open = int(chunk[-1][0])
        if last_open <= cur or len(chunk) < 1500:
            break
        cur = last_open + 60_000

    if not all_k:
        return None

    # Deduplicate by available_time_ms = close_time_ms + 1
    by_ts = {int(r[6]) + 1: r for r in all_k}
    ts_sorted = sorted(by_ts.keys())
    rows = [by_ts[t] for t in ts_sorted]

    # Fetch matching premium index klines
    pmap: dict[int, float] = {}
    cur_p = start_ms
    while cur_p < end_ms:
        pch = _get_json_retry(
            sess,
            "https://fapi.binance.com/fapi/v1/premiumIndexKlines",
            {"symbol": sym, "interval": "1m", "startTime": cur_p, "endTime": end_ms, "limit": 1500},
            timeout=timeout,
        )
        if not pch:
            break
        for p in pch:
            pmap[int(p[6]) + 1] = float(p[4]) * 10000.0
        last_p = int(pch[-1][0])
        if last_p <= cur_p or len(pch) < 1500:
            break
        cur_p = last_p + 60_000

    ts = np.array(ts_sorted, dtype=np.int64)
    return {
        "ts": ts,
        "open": np.array([float(r[1]) for r in rows], dtype=np.float64),
        "high": np.array([float(r[2]) for r in rows], dtype=np.float64),
        "low": np.array([float(r[3]) for r in rows], dtype=np.float64),
        "close": np.array([float(r[4]) for r in rows], dtype=np.float64),
        "quote_vol": np.array([float(r[7]) for r in rows], dtype=np.float64),
        "taker_buy_quote_vol": np.array([float(r[10]) for r in rows], dtype=np.float64),
        "prem_bps": np.array([pmap.get(int(t), 0.0) for t in ts], dtype=np.float64),
    }


def save_raw_ring_cache(sym_raw: dict[str, dict[str, np.ndarray]], max_bars: int = 11_520) -> None:
    """Persist trailing 8 days (~11,520 bars/symbol) of raw 1m klines + premium for instant 7-day ring-buffer startup."""
    frames: list[pl.DataFrame] = []
    for sym in HFT_SYMBOLS:
        raw = sym_raw.get(sym)
        if not raw or len(raw["ts"]) == 0:
            continue
        k = min(len(raw["ts"]), max_bars)
        frames.append(
            pl.DataFrame(
                {
                    "symbol": [sym] * k,
                    "timestamp": raw["ts"][-k:].astype(np.int64),
                    "open": raw["open"][-k:].astype(np.float64),
                    "high": raw["high"][-k:].astype(np.float64),
                    "low": raw["low"][-k:].astype(np.float64),
                    "close": raw["close"][-k:].astype(np.float64),
                    "quote_vol": raw["quote_vol"][-k:].astype(np.float64),
                    "taker_buy_quote_vol": raw["taker_buy_quote_vol"][-k:].astype(np.float64),
                    "prem_bps": raw["prem_bps"][-k:].astype(np.float64),
                }
            )
        )
    if not frames:
        return
    HFT_RAW_RING_CACHE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(frames).sort(["symbol", "timestamp"]).write_parquet(
        HFT_RAW_RING_CACHE_PARQUET, compression="zstd", compression_level=12
    )


def load_raw_ring_cache() -> dict[str, dict[str, np.ndarray]] | None:
    if not HFT_RAW_RING_CACHE_PARQUET.exists():
        return None
    try:
        df = pl.read_parquet(HFT_RAW_RING_CACHE_PARQUET).sort(["symbol", "timestamp"])
        out: dict[str, dict[str, np.ndarray]] = {}
        for sym in HFT_SYMBOLS:
            sdf = df.filter(pl.col("symbol") == sym)
            if sdf.height < 300:
                return None
            out[sym] = {
                "ts": sdf["timestamp"].to_numpy().astype(np.int64),
                "open": sdf["open"].to_numpy().astype(np.float64),
                "high": sdf["high"].to_numpy().astype(np.float64),
                "low": sdf["low"].to_numpy().astype(np.float64),
                "close": sdf["close"].to_numpy().astype(np.float64),
                "quote_vol": sdf["quote_vol"].to_numpy().astype(np.float64),
                "taker_buy_quote_vol": sdf["taker_buy_quote_vol"].to_numpy().astype(np.float64),
                "prem_bps": sdf["prem_bps"].to_numpy().astype(np.float64),
            }
        return out
    except Exception:
        return None


def _build_incremental_feature_rows(
    sym_raw: dict[str, dict[str, np.ndarray]],
    min_keep_ts: int,
) -> pl.DataFrame | None:
    """Compute strictly causal 1m features via Single Source of Truth `feature_core` and return rows > min_keep_ts."""
    if len(sym_raw) < len(HFT_SYMBOLS):
        return None

    computed = compute_1m_features_single_source(sym_raw, symbols=HFT_SYMBOLS)
    if len(computed) < len(HFT_SYMBOLS):
        return None

    ts_arr = computed[HFT_SYMBOLS[0]]["ts"]
    keep_mask = ts_arr > min_keep_ts
    if not np.any(keep_mask):
        return None

    date_strs = [
        dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        for t in ts_arr[keep_mask]
    ]
    n_keep = len(date_strs)
    frames: list[pl.DataFrame] = []

    for sym in HFT_SYMBOLS:
        c = computed[sym]
        bm = c["base_map"]
        row_dict: dict[str, Any] = {
            "timestamp": ts_arr[keep_mask],
            "date_utc": date_strs,
            "symbol": [sym] * n_keep,
            "open": c["open"][keep_mask],
            "high": c["high"][keep_mask],
            "low": c["low"][keep_mask],
            "close": c["close"][keep_mask],
        }
        for f in BASE_19_BINANCE_FEATURES:
            row_dict[f] = bm[f][keep_mask]
        row_dict["cb_prem_z_24h"] = np.zeros(n_keep, dtype=np.float64)
        frames.append(pl.DataFrame(row_dict).select(["timestamp", "date_utc", "symbol", "open", "high", "low", "close"] + CORE_BASE_20))

    return pl.concat(frames).sort(["symbol", "timestamp"])


def get_active_1m_training_parquet() -> Path:
    """Return live-synced master Parquet if present, else historical base Parquet."""
    if HFT_LIVE_MASTER_PARQUET.exists():
        return HFT_LIVE_MASTER_PARQUET
    return HFT_1M_PANEL_PATH


def sync_live_1m_training_lake(rebuild_after_ts: int | None = None) -> dict[str, Any]:
    """Incrementally append real-time Binance 1m bars into `hft_1m_live_master.parquet` using Single Source of Truth `feature_core`.

    Uses an 8-day (11,520-bar) warmup before `last_ts` so even 7-day `rv_rank_7d` has ZERO cliff or discontinuity,
    and updates `hft_1m_raw_ring_cache.parquet` for fast live ring-buffer bootstrap.
    """
    cols = ["timestamp", "date_utc", "symbol", "open", "high", "low", "close"] + CORE_BASE_20
    assert BANNED_LEAKY_COLS.isdisjoint(set(cols))

    src_path = get_active_1m_training_parquet()
    base_df = pl.read_parquet(src_path, columns=cols).sort(["symbol", "timestamp"])
    if rebuild_after_ts is not None:
        base_df = base_df.filter(pl.col("timestamp") <= rebuild_after_ts)

    last_ts = int(base_df["timestamp"].max())
    now_ms = int(time.time() * 1000) - 60_000  # Up to last completed 1m candle

    if now_ms <= last_ts + 60_000 and rebuild_after_ts is None:
        return {
            "synced": True,
            "added_rows": 0,
            "total_rows": base_df.height,
            "latest_utc": dt.datetime.fromtimestamp(last_ts / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parquet_path": str(src_path),
            "note": "本地 1m 训练库已是最新实时数据",
        }

    # 8-day (192h) warmup before last_ts so 7-day rv_rank_7d (10,080 bars) is 100% seamless!
    fetch_start = last_ts - 8 * 86_400_000
    sym_raw: dict[str, dict[str, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(fetch_binance_1m_range, s, fetch_start, now_ms): s for s in HFT_SYMBOLS}
        for fut, sym in futs.items():
            res = fut.result()
            if res is not None:
                sym_raw[sym] = res

    if len(sym_raw) == len(HFT_SYMBOLS):
        save_raw_ring_cache(sym_raw, max_bars=11_520)

    inc_df = _build_incremental_feature_rows(sym_raw, min_keep_ts=last_ts)
    if inc_df is None or inc_df.height == 0:
        return {
            "synced": False,
            "added_rows": 0,
            "total_rows": base_df.height,
            "latest_utc": dt.datetime.fromtimestamp(last_ts / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parquet_path": str(src_path),
            "note": "离线或暂无新完成 K 线，保留现有本地训练库",
        }

    # Preserve compact dtypes (float64 OHLC + int64 timestamp, float32 indicators) so Parquet stays < 45MB
    cast_exprs = [pl.col(c).cast(base_df.schema[c]) for c in cols]
    inc_df = inc_df.select(cast_exprs)
    merged = pl.concat([base_df, inc_df]).unique(subset=["symbol", "timestamp"], keep="last").sort(["symbol", "timestamp"])
    HFT_LIVE_MASTER_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(HFT_LIVE_MASTER_PARQUET, compression="zstd", compression_level=15)
    new_last = int(merged["timestamp"].max())
    return {
        "synced": True,
        "added_rows": int(inc_df.height),
        "total_rows": int(merged.height),
        "latest_utc": dt.datetime.fromtimestamp(new_last / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parquet_path": str(HFT_LIVE_MASTER_PARQUET),
        "note": f"已用统一特征核(feature_core)增量写入实时 1m 行情 (+{inc_df.height:,} 条，更新至最新 UTC)",
    }
