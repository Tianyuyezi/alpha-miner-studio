from __future__ import annotations

import concurrent.futures
import datetime as dt
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests

from engine.hft.hft_engine import BANNED_LEAKY_COLS, HFT_1M_PANEL_PATH
from engine.registry.store import STUDIO_ROOT

HFT_LIVE_MASTER_PARQUET = STUDIO_ROOT / "storage" / "parquet" / "hft_1m_live_master.parquet"
HFT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
MEXC_SYM_MAP = {
    "BTCUSDT": "BTC_USDT",
    "ETHUSDT": "ETH_USDT",
    "SOLUSDT": "SOL_USDT",
    "BNBUSDT": "BNB_USDT",
}

CORE_BASE_20 = [
    "ret_5m_bps",
    "ret_15m_vol_norm",
    "ret_60m_vol_norm",
    "ret_4h_vol_norm",
    "rv_15m_bps",
    "rv_60m_bps",
    "vol_exp_15m_24h",
    "rv_rank_7d",
    "er_15m",
    "er_60m",
    "imbalance_5m",
    "imbalance_15m",
    "cvd_div_15m",
    "cvd_div_60m",
    "perp_premium_z_24h",
    "cb_prem_z_24h",
    "mkt_avg_ret_60m_bps",
    "rel_ret_60m_bps",
    "dist_hi_24h_norm",
    "dist_lo_24h_norm",
]


def _rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.zeros_like(arr, dtype=np.float64)
    if len(arr) >= w:
        out[w - 1 :] = cs[w:] - cs[:-w]
    for i in range(min(w - 1, len(arr))):
        out[i] = cs[i + 1]
    return out


def _rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    s1 = _rolling_sum(arr, w)
    s2 = _rolling_sum(arr * arr, w)
    cnt = np.minimum(np.arange(1, len(arr) + 1, dtype=np.float64), float(w))
    mean = s1 / cnt
    var = np.maximum(s2 / cnt - mean * mean, 0.0)
    return np.sqrt(var)


def _rolling_z(arr: np.ndarray, w: int) -> np.ndarray:
    s1 = _rolling_sum(arr, w)
    cnt = np.minimum(np.arange(1, len(arr) + 1, dtype=np.float64), float(w))
    mean = s1 / cnt
    std = _rolling_std(arr, w)
    return np.clip((arr - mean) / np.maximum(std, 1e-6), -6.0, 6.0)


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


def _fetch_binance_1m_range(sym: str, start_ms: int, end_ms: int, timeout: float = 8.0) -> dict[str, np.ndarray] | None:
    """Paginate Binance Futures 1m klines & premiumIndexKlines from start_ms to end_ms."""
    sess = requests.Session()
    all_k: list[list[Any]] = []
    cur = start_ms
    while cur < end_ms:
        try:
            r = sess.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": sym, "interval": "1m", "startTime": cur, "endTime": end_ms, "limit": 1500},
                timeout=timeout,
            )
            if r.status_code != 200:
                break
            chunk = r.json()
            if not chunk:
                break
            all_k.extend(chunk)
            last_open = int(chunk[-1][0])
            if last_open <= cur or len(chunk) < 1500:
                break
            cur = last_open + 60_000
        except Exception:
            break

    if not all_k:
        return None

    # Deduplicate by timestamp
    by_ts = {int(r[0]): r for r in all_k}
    ts_sorted = sorted(by_ts.keys())
    rows = [by_ts[t] for t in ts_sorted]

    # Fetch matching premium index klines
    pmap: dict[int, float] = {}
    cur_p = start_ms
    while cur_p < end_ms:
        try:
            rp = sess.get(
                "https://fapi.binance.com/fapi/v1/premiumIndexKlines",
                params={"symbol": sym, "interval": "1m", "startTime": cur_p, "endTime": end_ms, "limit": 1500},
                timeout=timeout,
            )
            if rp.status_code != 200:
                break
            pch = rp.json()
            if not pch:
                break
            for p in pch:
                pmap[int(p[0])] = float(p[4]) * 10000.0
            last_p = int(pch[-1][0])
            if last_p <= cur_p or len(pch) < 1500:
                break
            cur_p = last_p + 60_000
        except Exception:
            break

    ts = np.array([int(r[0]) for r in rows], dtype=np.int64)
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


def _build_incremental_feature_rows(
    sym_raw: dict[str, dict[str, np.ndarray]],
    min_keep_ts: int,
) -> pl.DataFrame | None:
    """Compute strictly causal 20 base 1m features on stitched recent window and return ONLY rows > min_keep_ts."""
    if len(sym_raw) < len(HFT_SYMBOLS):
        return None

    # Intersect common timestamps across all 4 symbols for exact cross-sectional mkt_avg_ret_60m_bps
    common_ts = sorted(set.intersection(*(set(v["ts"].tolist()) for v in sym_raw.values())))
    if len(common_ts) < 300:
        return None
    ts_arr = np.array(common_ts, dtype=np.int64)
    n = len(ts_arr)

    aligned: dict[str, dict[str, np.ndarray]] = {}
    ret60_map: dict[str, np.ndarray] = {}
    for sym in HFT_SYMBOLS:
        raw = sym_raw[sym]
        idx_map = {int(t): i for i, t in enumerate(raw["ts"].tolist())}
        pick = np.array([idx_map[t] for t in common_ts], dtype=np.int64)
        d = {k: raw[k][pick] for k in ("open", "high", "low", "close", "quote_vol", "taker_buy_quote_vol", "prem_bps")}
        aligned[sym] = d
        cl = d["close"]
        r60 = np.zeros(n, dtype=np.float64)
        r60[60:] = (cl[60:] / np.maximum(cl[:-60], 1e-9) - 1.0) * 10000.0
        ret60_map[sym] = r60

    mkt_avg_60m = np.mean(np.vstack([ret60_map[s] for s in HFT_SYMBOLS]), axis=0)
    keep_mask = ts_arr > min_keep_ts
    if not np.any(keep_mask):
        return None

    date_strs = [dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d") for t in ts_arr[keep_mask]]
    frames: list[pl.DataFrame] = []

    for sym in HFT_SYMBOLS:
        d = aligned[sym]
        op, hi, lo, cl = d["open"], d["high"], d["low"], d["close"]
        qvol, tb_qvol, prem_bps = d["quote_vol"], d["taker_buy_quote_vol"], d["prem_bps"]

        ret1 = np.zeros(n, dtype=np.float64)
        ret1[1:] = (cl[1:] / np.maximum(cl[:-1], 1e-9) - 1.0) * 10000.0
        ret5 = np.zeros(n, dtype=np.float64)
        ret5[5:] = (cl[5:] / np.maximum(cl[:-5], 1e-9) - 1.0) * 10000.0
        ret15 = np.zeros(n, dtype=np.float64)
        ret15[15:] = (cl[15:] / np.maximum(cl[:-15], 1e-9) - 1.0) * 10000.0
        ret60 = ret60_map[sym]
        ret240 = np.zeros(n, dtype=np.float64)
        if n > 240:
            ret240[240:] = (cl[240:] / np.maximum(cl[:-240], 1e-9) - 1.0) * 10000.0

        rv15 = _rolling_std(ret1, 15) * np.sqrt(15.0)
        rv60 = _rolling_std(ret1, 60) * np.sqrt(60.0)
        rv24h = _rolling_std(ret1, min(1440, max(120, n - 1))) * np.sqrt(60.0)
        vol_exp = np.clip((rv15 * 2.0) / np.maximum(rv24h, 5.0), 0.1, 8.0)

        rv_min = pl.Series("v", rv60).rolling_min(window_size=min(1440, n), min_samples=1).to_numpy().astype(np.float64)
        rv_max = pl.Series("v", rv60).rolling_max(window_size=min(1440, n), min_samples=1).to_numpy().astype(np.float64)
        rv_rank = np.clip((rv60 - rv_min) / np.maximum(rv_max - rv_min, 1e-6), 0.0, 1.0)

        abs_r1 = np.abs(ret1)
        er15 = np.clip(np.abs(ret15) / np.maximum(_rolling_sum(abs_r1, 15), 1e-6), 0.0, 1.0)
        er60 = np.clip(np.abs(ret60) / np.maximum(_rolling_sum(abs_r1, 60), 1e-6), 0.0, 1.0)

        net_buy = 2.0 * tb_qvol - qvol
        imb5 = np.clip(_rolling_sum(net_buy, 5) / np.maximum(_rolling_sum(qvol, 5), 1.0), -1.0, 1.0)
        imb15 = np.clip(_rolling_sum(net_buy, 15) / np.maximum(_rolling_sum(qvol, 15), 1.0), -1.0, 1.0)
        imb60 = np.clip(_rolling_sum(net_buy, 60) / np.maximum(_rolling_sum(qvol, 60), 1.0), -1.0, 1.0)

        r15_vn = np.clip(ret15 / np.maximum(rv15, 5.0), -8.0, 8.0)
        r60_vn = np.clip(ret60 / np.maximum(rv60, 10.0), -8.0, 8.0)
        r4h_vn = np.clip(ret240 / np.maximum(rv60 * 2.0, 15.0), -8.0, 8.0)

        cvd15 = np.clip(_rolling_z(imb15, 120) - r15_vn, -8.0, 8.0)
        cvd60 = np.clip(_rolling_z(imb60, 240) - r60_vn, -8.0, 8.0)
        prem_z = _rolling_z(prem_bps, min(1440, max(120, n - 1)))
        cb_z = np.zeros(n, dtype=np.float64)
        rel60 = ret60 - mkt_avg_60m

        hi24 = pl.Series("v", hi).rolling_max(window_size=min(1440, n), min_samples=1).to_numpy().astype(np.float64)
        lo24 = pl.Series("v", lo).rolling_min(window_size=min(1440, n), min_samples=1).to_numpy().astype(np.float64)
        d_hi = np.clip(((cl - hi24) / np.maximum(cl, 1e-9) * 10000.0) / np.maximum(rv60, 10.0), -10.0, 0.0)
        d_lo = np.clip(((cl - lo24) / np.maximum(cl, 1e-9) * 10000.0) / np.maximum(rv60, 10.0), 0.0, 10.0)

        frames.append(
            pl.DataFrame(
                {
                    "timestamp": ts_arr[keep_mask],
                    "date_utc": date_strs,
                    "symbol": [sym] * len(date_strs),
                    "open": op[keep_mask],
                    "high": hi[keep_mask],
                    "low": lo[keep_mask],
                    "close": cl[keep_mask],
                    "ret_5m_bps": ret5[keep_mask],
                    "ret_15m_vol_norm": r15_vn[keep_mask],
                    "ret_60m_vol_norm": r60_vn[keep_mask],
                    "ret_4h_vol_norm": r4h_vn[keep_mask],
                    "rv_15m_bps": rv15[keep_mask],
                    "rv_60m_bps": rv60[keep_mask],
                    "vol_exp_15m_24h": vol_exp[keep_mask],
                    "rv_rank_7d": rv_rank[keep_mask],
                    "er_15m": er15[keep_mask],
                    "er_60m": er60[keep_mask],
                    "imbalance_5m": imb5[keep_mask],
                    "imbalance_15m": imb15[keep_mask],
                    "cvd_div_15m": cvd15[keep_mask],
                    "cvd_div_60m": cvd60[keep_mask],
                    "perp_premium_z_24h": prem_z[keep_mask],
                    "cb_prem_z_24h": cb_z[keep_mask],
                    "mkt_avg_ret_60m_bps": mkt_avg_60m[keep_mask],
                    "rel_ret_60m_bps": rel60[keep_mask],
                    "dist_hi_24h_norm": d_hi[keep_mask],
                    "dist_lo_24h_norm": d_lo[keep_mask],
                }
            )
        )
    return pl.concat(frames).sort(["symbol", "timestamp"])


def get_active_1m_training_parquet() -> Path:
    """Return live-synced master Parquet if present, else historical base Parquet."""
    if HFT_LIVE_MASTER_PARQUET.exists():
        return HFT_LIVE_MASTER_PARQUET
    return HFT_1M_PANEL_PATH


def sync_live_1m_training_lake() -> dict[str, Any]:
    """Incrementally append real-time exchange 1m bars into `hft_1m_live_master.parquet` so local training uses LIVE data!"""
    cols = ["timestamp", "date_utc", "symbol", "open", "high", "low", "close"] + CORE_BASE_20
    assert BANNED_LEAKY_COLS.isdisjoint(set(cols))

    src_path = get_active_1m_training_parquet()
    base_df = pl.read_parquet(src_path, columns=cols).sort(["symbol", "timestamp"])
    last_ts = int(base_df["timestamp"].max())
    now_ms = int(time.time() * 1000) - 60_000  # Up to last completed 1m candle

    # Need 25h warmup before last_ts so rolling 24h features are seamless
    fetch_start = last_ts - 25 * 3_600_000
    if now_ms <= last_ts + 60_000:
        return {
            "synced": True,
            "added_rows": 0,
            "total_rows": base_df.height,
            "latest_utc": dt.datetime.fromtimestamp(last_ts / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parquet_path": str(src_path),
            "note": "本地 1m 训练库已是最新实时数据",
        }

    sym_raw: dict[str, dict[str, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_fetch_binance_1m_range, s, fetch_start, now_ms): s for s in HFT_SYMBOLS}
        for fut, sym in futs.items():
            res = fut.result()
            if res is not None:
                sym_raw[sym] = res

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

    # Cast identical dtypes and concatenate
    inc_df = inc_df.select([pl.col(c).cast(base_df.schema[c]) for c in cols])
    merged = pl.concat([base_df, inc_df]).unique(subset=["symbol", "timestamp"], keep="last").sort(["symbol", "timestamp"])
    HFT_LIVE_MASTER_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(HFT_LIVE_MASTER_PARQUET, compression="zstd")
    new_last = int(merged["timestamp"].max())
    return {
        "synced": True,
        "added_rows": int(inc_df.height),
        "total_rows": int(merged.height),
        "latest_utc": dt.datetime.fromtimestamp(new_last / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parquet_path": str(HFT_LIVE_MASTER_PARQUET),
        "note": f"已将实时交易行情增量写入本地训练库 (+{inc_df.height:,} 条 1m K 线，更新至最新 UTC)",
    }
