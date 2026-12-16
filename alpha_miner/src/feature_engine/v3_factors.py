from __future__ import annotations

import datetime as dt
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numba import njit

from src.data_engine.cleaner import detect_timestamp_unit_and_scale
from src.data_engine.multisource import (
    load_funding_rates,
    load_metrics_5m,
    load_premium_index_1m,
)
from src.utils.logging_utils import get_logger

logger = get_logger("alpha_miner.v3_factors")


def _read_kline_zips_full(zip_paths: list[Path], start_ms: int, end_ms: int) -> pl.DataFrame:
    """Read Binance monthly/daily 1m klines zips (futures or spot), normalizing us/ms timestamps strictly to ms.

    Causality: `available_time_ms = close_time_ms + 1` (bar is ONLY known after it closes).
    """
    frames: list[pl.DataFrame] = []
    for zp in sorted(zip_paths):
        if not zp or not zp.exists():
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csvs:
                continue
            with zf.open(csvs[0]) as f:
                raw = f.read()
        first_line = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
        has_header = False
        if first_line:
            try:
                float(first_line.split(",")[0])
            except ValueError:
                has_header = True
        df = pl.read_csv(raw, has_header=has_header, infer_schema_length=1000)
        if df.height == 0:
            continue
        c = df.columns
        ct_raw = df[c[6]].cast(pl.Int64, strict=False).to_numpy()
        if len(ct_raw) == 0:
            continue
        _, scale = detect_timestamp_unit_and_scale(int(ct_raw[len(ct_raw) // 2]))
        if scale == 1.0:
            ct_ms = ct_raw
            ot_ms = df[c[0]].cast(pl.Int64, strict=False).to_numpy()
        elif scale < 1.0:
            div = int(round(1.0 / scale))
            ct_ms = ct_raw // div
            ot_ms = df[c[0]].cast(pl.Int64, strict=False).to_numpy() // div
        else:
            mul = int(scale)
            ct_ms = ct_raw * mul
            ot_ms = df[c[0]].cast(pl.Int64, strict=False).to_numpy() * mul

        frames.append(
            pl.DataFrame(
                {
                    "open_time_ms": ot_ms.astype(np.int64),
                    "available_time_ms": (ct_ms + 1).astype(np.int64),
                    "open": df[c[1]].cast(pl.Float64, strict=False),
                    "high": df[c[2]].cast(pl.Float64, strict=False),
                    "low": df[c[3]].cast(pl.Float64, strict=False),
                    "close": df[c[4]].cast(pl.Float64, strict=False),
                    "volume": df[c[5]].cast(pl.Float64, strict=False),
                    "quote_vol": df[c[7]].cast(pl.Float64, strict=False),
                    "trade_count": df[c[8]].cast(pl.Float64, strict=False),
                    "taker_buy_quote_vol": df[c[10]].cast(pl.Float64, strict=False) if len(c) > 10 else df[c[7]].cast(pl.Float64) * 0.5,
                }
            )
        )

    if not frames:
        return pl.DataFrame()
    out = pl.concat(frames)
    out = out.filter(
        pl.col("available_time_ms").is_not_null()
        & (pl.col("available_time_ms") >= start_ms)
        & (pl.col("available_time_ms") <= end_ms + 60_000)
    )
    out = out.sort("available_time_ms").unique(subset=["available_time_ms"], keep="last", maintain_order=True)
    return out


def _asof(ts_query: np.ndarray, ts_src: np.ndarray, val_src: np.ndarray) -> np.ndarray:
    out = np.full(len(ts_query), np.nan, dtype=np.float64)
    if len(ts_src) == 0:
        return out
    idx = np.searchsorted(ts_src, ts_query, side="right") - 1
    valid = idx >= 0
    out[valid] = val_src[idx[valid]]
    return out


@njit(cache=True)
def _rolling_causal_zscore_and_rank_numba(vals: np.ndarray, win: int, min_obs: int = 30):
    """Strictly causal O(N) trailing Z-score + sampled percentile rank over `[i - win, i]`."""
    n = len(vals)
    z_out = np.zeros(n, dtype=np.float64)
    r_out = np.full(n, 0.5, dtype=np.float64)
    cs = 0.0
    cs2 = 0.0
    cnt = 0

    for i in range(n):
        v = vals[i]
        if np.isnan(v) or np.isinf(v):
            v = 0.0
        # Exclude current element from baseline stats so shocks register cleanly
        if cnt >= min_obs:
            mean = cs / cnt
            var = max(cs2 / cnt - mean * mean, 0.0)
            std = np.sqrt(var)
            if std > 1e-12:
                z = (v - mean) / std
                if z > 10.0:
                    z = 10.0
                elif z < -10.0:
                    z = -10.0
                z_out[i] = z
            # Causal rank over up to 64 evenly spaced trailing points (super fast & zero lookahead)
            lo = max(0, i - win)
            span = i - lo
            stride = max(span // 64, 1)
            below = 0
            tot = 0
            for k in range(lo, i, stride):
                vk = vals[k]
                if not np.isnan(vk):
                    if vk <= v:
                        below += 1
                    tot += 1
            if tot > 0:
                r_out[i] = below / float(tot)

        cs += v
        cs2 += v * v
        cnt += 1
        if i >= win:
            old = vals[i - win]
            if np.isnan(old) or np.isinf(old):
                old = 0.0
            cs -= old
            cs2 -= old * old
            cnt -= 1

    return z_out, r_out


@njit(cache=True)
def _rolling_window_core_numba(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    quote_vol: np.ndarray,
    taker_buy_q: np.ndarray,
    trade_cnt: np.ndarray,
):
    """Fast O(N) causal multi-horizon returns, volatility, Kaufman ER, imbalance, absorption, and 24h range stretch."""
    n = len(close)
    buy_q = np.maximum(taker_buy_q, 0.0)
    sell_q = np.maximum(quote_vol - buy_q, 0.0)
    net_q = buy_q - sell_q

    # 1m returns in bps
    r1 = np.zeros(n, dtype=np.float64)
    abs_r1 = np.zeros(n, dtype=np.float64)
    sq_r1 = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if close[i - 1] > 0.0:
            rr = (close[i] - close[i - 1]) / close[i - 1] * 10000.0
            r1[i] = rr
            abs_r1[i] = abs(rr)
            sq_r1[i] = rr * rr

    # Prefix sums (length n + 1)
    pf_buy = np.zeros(n + 1, dtype=np.float64)
    pf_sell = np.zeros(n + 1, dtype=np.float64)
    pf_qv = np.zeros(n + 1, dtype=np.float64)
    pf_tc = np.zeros(n + 1, dtype=np.float64)
    pf_absr = np.zeros(n + 1, dtype=np.float64)
    pf_sqr = np.zeros(n + 1, dtype=np.float64)
    for i in range(n):
        pf_buy[i + 1] = pf_buy[i] + buy_q[i]
        pf_sell[i + 1] = pf_sell[i] + sell_q[i]
        pf_qv[i + 1] = pf_qv[i] + quote_vol[i]
        pf_tc[i + 1] = pf_tc[i] + trade_cnt[i]
        pf_absr[i + 1] = pf_absr[i] + abs_r1[i]
        pf_sqr[i + 1] = pf_sqr[i] + sq_r1[i]

    # Outputs (28 arrays)
    ret_5m = np.zeros(n)
    ret_15m = np.zeros(n)
    ret_60m = np.zeros(n)
    ret_4h = np.zeros(n)
    ret_12h = np.zeros(n)
    ret_24h = np.zeros(n)

    rv_15m = np.zeros(n)
    rv_60m = np.zeros(n)
    rv_4h = np.zeros(n)
    rv_24h = np.zeros(n)

    er_15m = np.zeros(n)
    er_60m = np.zeros(n)
    er_4h = np.zeros(n)

    imb_5m = np.zeros(n)
    imb_15m = np.zeros(n)
    imb_60m = np.zeros(n)
    imb_4h = np.zeros(n)

    cvd_div_15m = np.zeros(n)
    cvd_div_60m = np.zeros(n)
    cvd_div_4h = np.zeros(n)

    buy_abs_15m = np.zeros(n)
    sell_abs_15m = np.zeros(n)
    qv_15m = np.zeros(n)
    tc_15m = np.zeros(n)
    avg_sz_15m = np.zeros(n)
    vol_exp_15m_24h = np.ones(n)
    dist_hi_24h_bps = np.zeros(n)
    dist_lo_24h_bps = np.zeros(n)

    # Monotonic deques for exact O(N) causal 24h (1440m) rolling high & low
    dq_hi = np.empty(n, dtype=np.int64)
    dq_lo = np.empty(n, dtype=np.int64)
    hh, th, hl, tl = 0, 0, 0, 0

    for i in range(n):
        p = close[i]
        while hh < th and dq_hi[hh] <= i - 1440:
            hh += 1
        while th > hh and high[dq_hi[th - 1]] <= high[i]:
            th -= 1
        dq_hi[th] = i
        th += 1

        while hl < tl and dq_lo[hl] <= i - 1440:
            hl += 1
        while tl > hl and low[dq_lo[tl - 1]] >= low[i]:
            tl -= 1
        dq_lo[tl] = i
        tl += 1

        if p > 0.0:
            hi24 = high[dq_hi[hh]]
            lo24 = low[dq_lo[hl]]
            dist_hi_24h_bps[i] = (p - hi24) / p * 10000.0
            dist_lo_24h_bps[i] = (p - lo24) / p * 10000.0

        hi_p = i + 1
        # Returns
        if i >= 5 and close[i - 5] > 0.0:
            ret_5m[i] = (p - close[i - 5]) / close[i - 5] * 10000.0
        if i >= 15 and close[i - 15] > 0.0:
            ret_15m[i] = (p - close[i - 15]) / close[i - 15] * 10000.0
        if i >= 60 and close[i - 60] > 0.0:
            ret_60m[i] = (p - close[i - 60]) / close[i - 60] * 10000.0
        if i >= 240 and close[i - 240] > 0.0:
            ret_4h[i] = (p - close[i - 240]) / close[i - 240] * 10000.0
        if i >= 720 and close[i - 720] > 0.0:
            ret_12h[i] = (p - close[i - 720]) / close[i - 720] * 10000.0
        if i >= 1440 and close[i - 1440] > 0.0:
            ret_24h[i] = (p - close[i - 1440]) / close[i - 1440] * 10000.0

        # Realized vols & ER
        if i >= 15:
            rv15 = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 15], 0.0))
            rv_15m[i] = rv15
            pa15 = pf_absr[hi_p] - pf_absr[hi_p - 15]
            er_15m[i] = abs(ret_15m[i]) / (pa15 + 1e-6)
        if i >= 60:
            rv_60m[i] = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 60], 0.0))
            pa60 = pf_absr[hi_p] - pf_absr[hi_p - 60]
            er_60m[i] = abs(ret_60m[i]) / (pa60 + 1e-6)
        if i >= 240:
            rv_4h[i] = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 240], 0.0))
            pa4h = pf_absr[hi_p] - pf_absr[hi_p - 240]
            er_4h[i] = abs(ret_4h[i]) / (pa4h + 1e-6)
        if i >= 1440:
            rv24 = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 1440], 0.0))
            rv_24h[i] = rv24
            rv24_per_15m = max(rv24 / np.sqrt(96.0), 1.0)
            vol_exp_15m_24h[i] = rv_15m[i] / rv24_per_15m

        # Order flow imbalances & CVD divergences
        if i >= 5:
            b5 = pf_buy[hi_p] - pf_buy[hi_p - 5]
            s5 = pf_sell[hi_p] - pf_sell[hi_p - 5]
            imb_5m[i] = (b5 - s5) / (b5 + s5 + 1e-9)
        if i >= 15:
            b15 = pf_buy[hi_p] - pf_buy[hi_p - 15]
            s15 = pf_sell[hi_p] - pf_sell[hi_p - 15]
            q15 = pf_qv[hi_p] - pf_qv[hi_p - 15]
            t15 = pf_tc[hi_p] - pf_tc[hi_p - 15]
            imb15 = (b15 - s15) / (b15 + s15 + 1e-9)
            imb_15m[i] = imb15
            qv_15m[i] = q15
            tc_15m[i] = t15
            avg_sz_15m[i] = q15 / (t15 + 1.0)
            n_r15 = np.tanh(ret_15m[i] / max(rv_15m[i], 2.0))
            cvd_div_15m[i] = imb15 - n_r15
            # Absorption proxies: strong aggressive flow yet price stalls/reverses
            buy_abs_15m[i] = max(imb15, 0.0) * max(0.0, 1.0 - n_r15)
            sell_abs_15m[i] = max(-imb15, 0.0) * max(0.0, 1.0 + n_r15)
        if i >= 60:
            b60 = pf_buy[hi_p] - pf_buy[hi_p - 60]
            s60 = pf_sell[hi_p] - pf_sell[hi_p - 60]
            imb60 = (b60 - s60) / (b60 + s60 + 1e-9)
            imb_60m[i] = imb60
            cvd_div_60m[i] = imb60 - np.tanh(ret_60m[i] / max(rv_60m[i], 4.0))
        if i >= 240:
            b4 = pf_buy[hi_p] - pf_buy[hi_p - 240]
            s4 = pf_sell[hi_p] - pf_sell[hi_p - 240]
            imb4 = (b4 - s4) / (b4 + s4 + 1e-9)
            imb_4h[i] = imb4
            cvd_div_4h[i] = imb4 - np.tanh(ret_4h[i] / max(rv_4h[i], 8.0))

    return (
        ret_5m, ret_15m, ret_60m, ret_4h, ret_12h, ret_24h,
        rv_15m, rv_60m, rv_4h, rv_24h,
        er_15m, er_60m, er_4h,
        imb_5m, imb_15m, imb_60m, imb_4h,
        cvd_div_15m, cvd_div_60m, cvd_div_4h,
        buy_abs_15m, sell_abs_15m, qv_15m, tc_15m, avg_sz_15m,
        vol_exp_15m_24h, dist_hi_24h_bps, dist_lo_24h_bps,
    )


def build_symbol_v3_dataframe(
    symbol: str,
    klines_df: pl.DataFrame,
    metrics_df: pl.DataFrame,
    premium_df: pl.DataFrame,
    spot_df: pl.DataFrame,
    funding_df: pl.DataFrame,
    coinbase_df: pl.DataFrame | None,
    macro_events: list[dict[str, Any]],
) -> pl.DataFrame:
    """Build strictly causal 1m multi-source dimensionless feature table for one symbol."""
    ts = klines_df["available_time_ms"].to_numpy().astype(np.int64)
    close = klines_df["close"].to_numpy().astype(np.float64)
    high = klines_df["high"].to_numpy().astype(np.float64)
    low = klines_df["low"].to_numpy().astype(np.float64)
    qv = klines_df["quote_vol"].to_numpy().astype(np.float64)
    tbq = klines_df["taker_buy_quote_vol"].to_numpy().astype(np.float64)
    tc = klines_df["trade_count"].to_numpy().astype(np.float64)
    n = len(ts)

    (
        ret_5m, ret_15m, ret_60m, ret_4h, ret_12h, ret_24h,
        rv_15m, rv_60m, rv_4h, rv_24h,
        er_15m, er_60m, er_4h,
        imb_5m, imb_15m, imb_60m, imb_4h,
        cvd_div_15m, cvd_div_60m, cvd_div_4h,
        buy_abs_15m, sell_abs_15m, qv_15m, tc_15m, avg_sz_15m,
        vol_exp_15m_24h, dist_hi_24h_bps, dist_lo_24h_bps,
    ) = _rolling_window_core_numba(close, high, low, qv, tbq, tc)

    # Strictly causal 24h (1440m) & 7d (10080m) dimensionless Z-scores & percentile ranks!
    qv_z_24h, qv_rank_24h = _rolling_causal_zscore_and_rank_numba(qv_15m, 1440)
    tc_z_24h, _ = _rolling_causal_zscore_and_rank_numba(tc_15m, 1440)
    avg_sz_z_24h, _ = _rolling_causal_zscore_and_rank_numba(avg_sz_15m, 1440)
    _, rv_rank_7d = _rolling_causal_zscore_and_rank_numba(rv_60m, 10080)

    # Vol-normalized return stretches (completely scale-invariant across coins & volatility regimes!)
    ret_15m_vol_norm = ret_15m / np.maximum(rv_60m / 2.0, 2.0)
    ret_60m_vol_norm = ret_60m / np.maximum(rv_4h / 2.0, 4.0)
    ret_4h_vol_norm = ret_4h / np.maximum(rv_24h / np.sqrt(6.0), 8.0)
    ret_24h_vol_norm = ret_24h / np.maximum(rv_24h, 15.0)
    dist_hi_24h_norm = dist_hi_24h_bps / np.maximum(rv_24h, 15.0)
    dist_lo_24h_norm = dist_lo_24h_bps / np.maximum(rv_24h, 15.0)

    # 5m Metrics (OI, Top-Trader L/S, Global L/S, Taker L/S) — strictly as-of available_time_ms <= T
    oi_chg_15m = np.zeros(n)
    oi_chg_1h = np.zeros(n)
    oi_chg_4h = np.zeros(n)
    oi_chg_24h = np.zeros(n)
    top_vs_global_div = np.zeros(n)
    top_ls_chg_1h = np.zeros(n)
    top_ls_chg_4h = np.zeros(n)
    taker_ls_5m = np.ones(n)

    if metrics_df is not None and metrics_df.height > 0:
        mts = metrics_df["available_time_ms"].to_numpy().astype(np.int64)
        oi = metrics_df["open_interest"].to_numpy().astype(np.float64)
        tls = metrics_df["top_ls_position_ratio"].to_numpy().astype(np.float64)
        gls = metrics_df["global_ls_account_ratio"].to_numpy().astype(np.float64)
        tkr = metrics_df["taker_ls_vol_ratio"].to_numpy().astype(np.float64)

        def _pct(arr: np.ndarray, lag_ms: int) -> np.ndarray:
            c_v = _asof(ts, mts, arr)
            p_v = _asof(ts - lag_ms, mts, arr)
            v = (~np.isnan(c_v)) & (~np.isnan(p_v)) & (np.abs(p_v) > 1e-12)
            o = np.zeros(n)
            o[v] = (c_v[v] - p_v[v]) / np.abs(p_v[v]) * 100.0
            return o

        oi_chg_15m = _pct(oi, 900_000)
        oi_chg_1h = _pct(oi, 3_600_000)
        oi_chg_4h = _pct(oi, 14_400_000)
        oi_chg_24h = _pct(oi, 86_400_000)
        tls_now = np.nan_to_num(_asof(ts, mts, tls), nan=1.0)
        gls_now = np.nan_to_num(_asof(ts, mts, gls), nan=1.0)
        top_vs_global_div = np.log(np.maximum(tls_now, 1e-4) / np.maximum(gls_now, 1e-4))
        top_ls_chg_1h = _pct(tls, 3_600_000)
        top_ls_chg_4h = _pct(tls, 14_400_000)
        taker_ls_5m = np.nan_to_num(_asof(ts, mts, tkr), nan=1.0)

    oi_chg_1h_z_7d, _ = _rolling_causal_zscore_and_rank_numba(oi_chg_1h, 10080)
    top_div_z_7d, _ = _rolling_causal_zscore_and_rank_numba(top_vs_global_div, 10080)
    liq_cascade = np.maximum(-oi_chg_15m, 0.0) * np.maximum(qv_z_24h, 0.0) * np.tanh(np.abs(ret_15m_vol_norm) / 2.0)

    # 1m Premium Index (Perp vs Mark/Index) + 1m Exact Binance Spot Basis
    prem_bps = np.zeros(n)
    if premium_df is not None and premium_df.height > 0:
        prem_bps = np.nan_to_num(
            _asof(ts, premium_df["available_time_ms"].to_numpy().astype(np.int64), premium_df["premium_bps"].to_numpy().astype(np.float64)),
            nan=0.0,
        )
    prem_z_24h, _ = _rolling_causal_zscore_and_rank_numba(prem_bps, 1440)
    prem_z_7d, _ = _rolling_causal_zscore_and_rank_numba(prem_bps, 10080)

    spot_basis_bps = np.zeros(n)
    if spot_df is not None and spot_df.height > 0:
        sp_c = _asof(ts, spot_df["available_time_ms"].to_numpy().astype(np.int64), spot_df["close"].to_numpy().astype(np.float64))
        valid_sp = (~np.isnan(sp_c)) & (sp_c > 0.0)
        spot_basis_bps[valid_sp] = (close[valid_sp] - sp_c[valid_sp]) / sp_c[valid_sp] * 10000.0
    spot_basis_z_24h, _ = _rolling_causal_zscore_and_rank_numba(spot_basis_bps, 1440)

    # Funding rate
    fund_bps = np.zeros(n)
    if funding_df is not None and funding_df.height > 0:
        fund_bps = np.nan_to_num(
            _asof(ts, funding_df["available_time_ms"].to_numpy().astype(np.int64), funding_df["funding_rate_bps"].to_numpy().astype(np.float64)),
            nan=0.0,
        )
    fund_z_7d, _ = _rolling_causal_zscore_and_rank_numba(fund_bps, 10080)

    # Optional Coinbase BTC-USD 5m Spot Premium (available for all symbols as global US institutional flow proxy)
    cb_prem_bps = np.zeros(n)
    if coinbase_df is not None and coinbase_df.height > 0 and symbol == "BTCUSDT":
        cb_c = _asof(ts, coinbase_df["available_time_ms"].to_numpy().astype(np.int64), coinbase_df["cb_btc_close"].to_numpy().astype(np.float64))
        vcb = (~np.isnan(cb_c)) & (cb_c > 0.0)
        # Positive = Coinbase US spot trading ABOVE Binance perp (institutional spot buying!)
        cb_prem_bps[vcb] = (cb_c[vcb] - close[vcb]) / close[vcb] * 10000.0
    cb_prem_z_24h, _ = _rolling_causal_zscore_and_rank_numba(cb_prem_bps, 1440)

    # UTC Time Rhythm & Scheduled Macro Event Windows
    sec_day = ((ts // 1000) % 86400).astype(np.float64)
    utc_h = sec_day / 3600.0
    is_us = ((utc_h >= 13.5) & (utc_h <= 17.5)).astype(np.float64)
    is_asia = ((utc_h >= 1.0) & (utc_h <= 5.0)).astype(np.float64)
    mod_8h = sec_day % 28800.0
    min_to_fund = np.minimum(mod_8h, 28800.0 - mod_8h) / 60.0
    is_fund_win = (min_to_fund <= 15.0).astype(np.float64)

    is_macro_pre = np.zeros(n)
    is_macro_post = np.zeros(n)
    for ev in macro_events:
        dt_ev = ts - int(ev["timestamp_ms"])
        is_macro_pre = np.maximum(is_macro_pre, ((dt_ev >= -900_000) & (dt_ev < 0)).astype(np.float64))
        is_macro_post = np.maximum(is_macro_post, ((dt_ev >= 0) & (dt_ev <= 3_600_000)).astype(np.float64))

    # Strictly causal 4-Regime classification (scale-free!)
    regime = np.full(n, "LOW_VOL_RANGE", dtype=object)
    for i in range(n):
        if is_macro_pre[i] > 0.5:
            regime[i] = "LOW_VOL_RANGE"
        elif (is_macro_post[i] > 0.5 and vol_exp_15m_24h[i] >= 1.6) or (vol_exp_15m_24h[i] >= 2.2 and qv_z_24h[i] >= 2.5):
            regime[i] = "EVENT_SHOCK"
        elif ret_4h_vol_norm[i] >= 0.85 and er_4h[i] >= 0.14 and (ret_60m[i] > -rv_60m[i] * 1.5):
            regime[i] = "UPTREND"
        elif ret_4h_vol_norm[i] <= -0.85 and er_4h[i] >= 0.14 and (ret_60m[i] < rv_60m[i] * 1.5):
            regime[i] = "DOWNTREND"
        else:
            regime[i] = "LOW_VOL_RANGE"

    dates_str = [dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d") for t in ts]

    return pl.DataFrame(
        {
            "timestamp": ts,
            "date_utc": dates_str,
            "symbol": [symbol] * n,
            "open": klines_df["open"].to_numpy().astype(np.float64),
            "high": high,
            "low": low,
            "close": close,
            "regime_v3": regime.tolist(),
            # Returns & Vol-normalized stretches
            "ret_5m_bps": ret_5m,
            "ret_15m_bps": ret_15m,
            "ret_60m_bps": ret_60m,
            "ret_4h_bps": ret_4h,
            "ret_12h_bps": ret_12h,
            "ret_24h_bps": ret_24h,
            "ret_15m_vol_norm": ret_15m_vol_norm,
            "ret_60m_vol_norm": ret_60m_vol_norm,
            "ret_4h_vol_norm": ret_4h_vol_norm,
            "ret_24h_vol_norm": ret_24h_vol_norm,
            "dist_hi_24h_norm": dist_hi_24h_norm,
            "dist_lo_24h_norm": dist_lo_24h_norm,
            # Volatility & path geometry
            "rv_15m_bps": rv_15m,
            "rv_60m_bps": rv_60m,
            "rv_4h_bps": rv_4h,
            "rv_24h_bps": rv_24h,
            "vol_exp_15m_24h": vol_exp_15m_24h,
            "rv_rank_7d": rv_rank_7d,
            "er_15m": er_15m,
            "er_60m": er_60m,
            "er_4h": er_4h,
            # Dimensionless order flow & microstructure
            "imbalance_5m": imb_5m,
            "imbalance_15m": imb_15m,
            "imbalance_60m": imb_60m,
            "imbalance_4h": imb_4h,
            "cvd_div_15m": cvd_div_15m,
            "cvd_div_60m": cvd_div_60m,
            "cvd_div_4h": cvd_div_4h,
            "buy_abs_15m": buy_abs_15m,
            "sell_abs_15m": sell_abs_15m,
            "qv_z_24h": qv_z_24h,
            "qv_rank_24h": qv_rank_24h,
            "tc_z_24h": tc_z_24h,
            "avg_sz_z_24h": avg_sz_z_24h,
            # Positioning, OI, Basis & Funding
            "oi_chg_15m_pct": oi_chg_15m,
            "oi_chg_1h_pct": oi_chg_1h,
            "oi_chg_4h_pct": oi_chg_4h,
            "oi_chg_24h_pct": oi_chg_24h,
            "oi_chg_1h_z_7d": oi_chg_1h_z_7d,
            "liq_cascade_score": liq_cascade,
            "top_vs_global_ls_div": top_vs_global_div,
            "top_div_z_7d": top_div_z_7d,
            "top_ls_chg_1h_pct": top_ls_chg_1h,
            "top_ls_chg_4h_pct": top_ls_chg_4h,
            "taker_ls_5m": taker_ls_5m,
            "perp_premium_bps": prem_bps,
            "perp_premium_z_24h": prem_z_24h,
            "perp_premium_z_7d": prem_z_7d,
            "spot_basis_bps": spot_basis_bps,
            "spot_basis_z_24h": spot_basis_z_24h,
            "funding_rate_bps": fund_bps,
            "funding_z_7d": fund_z_7d,
            "cb_prem_bps": cb_prem_bps,
            "cb_prem_z_24h": cb_prem_z_24h,
            # Time & macro
            "is_us_session": is_us,
            "is_asia_thin_session": is_asia,
            "is_funding_window": is_fund_win,
            "is_macro_pre_window": is_macro_pre,
            "is_macro_post_window": is_macro_post,
        }
    )


def add_cross_sectional_features(panel_df: pl.DataFrame) -> pl.DataFrame:
    """Add strictly causal cross-sectional features across the 4 symbols at each identical timestamp T.

    Because every row at timestamp T uses ONLY bar-close observations `<= T` across the 4 symbols,
    mutating any symbol strictly after T leaves all cross-sectional features at T bit-for-bit unchanged.
    """
    # Broadcast Coinbase BTC premium (if available on BTCUSDT) to all symbols at same timestamp T
    if "cb_prem_z_24h" in panel_df.columns:
        btc_cb = (
            panel_df.filter(pl.col("symbol") == "BTCUSDT")
            .select(["timestamp", pl.col("cb_prem_bps").alias("_g_cb_bps"), pl.col("cb_prem_z_24h").alias("_g_cb_z")])
        )
        if btc_cb.height > 0:
            panel_df = (
                panel_df.join(btc_cb, on="timestamp", how="left")
                .with_columns(
                    pl.col("_g_cb_bps").fill_null(0.0).alias("cb_prem_bps"),
                    pl.col("_g_cb_z").fill_null(0.0).alias("cb_prem_z_24h"),
                )
                .drop(["_g_cb_bps", "_g_cb_z"])
            )

    mkt_agg = panel_df.group_by("timestamp").agg(
        pl.col("ret_60m_bps").mean().alias("mkt_avg_ret_60m_bps"),
        pl.col("ret_4h_bps").mean().alias("mkt_avg_ret_4h_bps"),
        pl.col("ret_24h_bps").mean().alias("mkt_avg_ret_24h_bps"),
        (pl.col("ret_60m_bps") > 0).mean().alias("mkt_breadth_60m"),
        (pl.col("ret_4h_bps") > 0).mean().alias("mkt_breadth_4h"),
        pl.col("imbalance_60m").mean().alias("mkt_avg_imb_60m"),
        pl.col("perp_premium_bps").mean().alias("mkt_avg_prem_bps"),
        pl.col("oi_chg_4h_pct").mean().alias("mkt_avg_oi_chg_4h"),
    )
    out = panel_df.join(mkt_agg, on="timestamp", how="left").with_columns(
        (pl.col("ret_60m_bps") - pl.col("mkt_avg_ret_60m_bps")).alias("rel_ret_60m_bps"),
        (pl.col("ret_4h_bps") - pl.col("mkt_avg_ret_4h_bps")).alias("rel_ret_4h_bps"),
        (pl.col("ret_24h_bps") - pl.col("mkt_avg_ret_24h_bps")).alias("rel_ret_24h_bps"),
        (pl.col("imbalance_60m") - pl.col("mkt_avg_imb_60m")).alias("rel_imb_60m"),
        (pl.col("perp_premium_bps") - pl.col("mkt_avg_prem_bps")).alias("rel_prem_bps"),
        (pl.col("oi_chg_4h_pct") - pl.col("mkt_avg_oi_chg_4h")).alias("rel_oi_chg_4h"),
    )
    return out.sort(["symbol", "timestamp"])


def build_v3_master_panel(
    manifest: dict[str, Any],
    macro_events: list[dict[str, Any]],
) -> pl.DataFrame:
    """Load all 90-day x 4-symbol real sources and construct the unified strictly causal v3 master panel."""
    dates = sorted(manifest["dates"])
    start_ms = int(dt.datetime.strptime(dates[0], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_ms = int((dt.datetime.strptime(dates[-1], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1000)

    cb_df = None
    cb_info = manifest.get("coinbase_btc_5m", {})
    if cb_info.get("available") and cb_info.get("path") and Path(cb_info["path"]).exists():
        cb_df = pl.read_parquet(cb_info["path"])

    sym_frames: list[pl.DataFrame] = []
    for sym in manifest["symbols"]:
        k_zips = [Path(x["zip_path"]) for x in manifest["klines_1m"].get(sym, [])]
        p_zips = [Path(x["zip_path"]) for x in manifest["premium_1m"].get(sym, [])]
        s_zips = [Path(x["zip_path"]) for x in manifest["spot_1m"].get(sym, [])]
        m_zips = [Path(x["zip_path"]) for x in manifest["metrics_5m"].get(sym, [])]
        f_list = manifest["funding"].get(sym, [])

        k_df = _read_kline_zips_full(k_zips, start_ms, end_ms)
        if k_df.height == 0:
            logger.warning("Skipping %s: no 1m klines available.", sym)
            continue
        p_df = load_premium_index_1m(p_zips)
        s_df = _read_kline_zips_full(s_zips, start_ms, end_ms)
        m_df = load_metrics_5m(m_zips)
        f_df = load_funding_rates(f_list)

        df_sym = build_symbol_v3_dataframe(sym, k_df, m_df, p_df, s_df, f_df, cb_df, macro_events)
        sym_frames.append(df_sym)
        logger.info("Built v3 causal factor table for %s: %d 1m bars", sym, df_sym.height)

    if not sym_frames:
        raise RuntimeError("No symbols loaded for v3 master panel.")

    panel = pl.concat(sym_frames, how="vertical_relaxed")
    return add_cross_sectional_features(panel)
