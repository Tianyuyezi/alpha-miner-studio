from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numba import njit

from engine.news_intel.intel import compute_causal_event_decay_series


def _asof(
    ts_q: np.ndarray,
    ts_s: np.ndarray,
    val_s: np.ndarray,
    max_stale_ms: int | None = None,
) -> np.ndarray:
    out = np.full(len(ts_q), np.nan, dtype=np.float64)
    if len(ts_s) == 0:
        return out
    idx = np.searchsorted(ts_s, ts_q, side="right") - 1
    v = idx >= 0
    if max_stale_ms is not None and np.any(v):
        age = ts_q[v] - ts_s[idx[v]]
        fresh = age <= max_stale_ms
        v_idx = np.flatnonzero(v)[fresh]
        out[v_idx] = val_s[idx[v_idx]]
    else:
        out[v] = val_s[idx[v]]
    return out


@njit(cache=True)
def _rolling_z_and_rank_15m_numba(vals: np.ndarray, win: int, min_obs: int = 24):
    """Strictly causal trailing Z-score and percentile rank on 15m bar series."""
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
        if cnt >= min_obs:
            mean = cs / cnt
            var = max(cs2 / cnt - mean * mean, 0.0)
            std = np.sqrt(var)
            if std > 1e-12:
                z = (v - mean) / std
                if z > 8.0:
                    z = 8.0
                elif z < -8.0:
                    z = -8.0
                z_out[i] = z
            lo = max(0, i - win)
            span = i - lo
            stride = max(span // 48, 1)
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
def _core_15m_factors_numba(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    qv: np.ndarray,
    tbq: np.ndarray,
):
    """O(N) strictly causal multi-horizon (15m -> 7d) returns, vol, ER, and order-flow imbalance."""
    n = len(close)
    buy_q = np.maximum(tbq, 0.0)
    sell_q = np.maximum(qv - buy_q, 0.0)

    r1 = np.zeros(n, dtype=np.float64)
    ar1 = np.zeros(n, dtype=np.float64)
    sr1 = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if close[i - 1] > 0.0:
            rr = (close[i] - close[i - 1]) / close[i - 1] * 10000.0
            r1[i] = rr
            ar1[i] = abs(rr)
            sr1[i] = rr * rr

    pf_b = np.zeros(n + 1)
    pf_s = np.zeros(n + 1)
    pf_ar = np.zeros(n + 1)
    pf_sr = np.zeros(n + 1)
    for i in range(n):
        pf_b[i + 1] = pf_b[i] + buy_q[i]
        pf_s[i + 1] = pf_s[i] + sell_q[i]
        pf_ar[i + 1] = pf_ar[i] + ar1[i]
        pf_sr[i + 1] = pf_sr[i] + sr1[i]

    # 15m bar counts: 1h=4, 4h=16, 12h=48, 24h=96, 72h=288, 7d=672
    ret_15m = r1.copy()
    ret_1h = np.zeros(n)
    ret_4h = np.zeros(n)
    ret_12h = np.zeros(n)
    ret_24h = np.zeros(n)
    ret_72h = np.zeros(n)
    ret_7d = np.zeros(n)

    rv_1h = np.zeros(n)
    rv_4h = np.zeros(n)
    rv_24h = np.zeros(n)
    rv_72h = np.zeros(n)

    er_4h = np.zeros(n)
    er_24h = np.zeros(n)
    er_72h = np.zeros(n)

    imb_1h = np.zeros(n)
    imb_4h = np.zeros(n)
    imb_24h = np.zeros(n)
    cvd_div_4h = np.zeros(n)
    cvd_div_24h = np.zeros(n)
    vol_exp_1h_24h = np.ones(n)

    for i in range(n):
        p = close[i]
        hp = i + 1
        if i >= 4 and close[i - 4] > 0.0:
            ret_1h[i] = (p - close[i - 4]) / close[i - 4] * 10000.0
            rv_1h[i] = np.sqrt(max(pf_sr[hp] - pf_sr[hp - 4], 0.0))
            b, s = pf_b[hp] - pf_b[hp - 4], pf_s[hp] - pf_s[hp - 4]
            imb_1h[i] = (b - s) / (b + s + 1e-9)
        if i >= 16 and close[i - 16] > 0.0:
            ret_4h[i] = (p - close[i - 16]) / close[i - 16] * 10000.0
            rv_4h[i] = np.sqrt(max(pf_sr[hp] - pf_sr[hp - 16], 0.0))
            er_4h[i] = abs(ret_4h[i]) / (pf_ar[hp] - pf_ar[hp - 16] + 1e-6)
            b, s = pf_b[hp] - pf_b[hp - 16], pf_s[hp] - pf_s[hp - 16]
            imb_4h[i] = (b - s) / (b + s + 1e-9)
            cvd_div_4h[i] = imb_4h[i] - np.tanh(ret_4h[i] / max(rv_4h[i], 8.0))
        if i >= 48 and close[i - 48] > 0.0:
            ret_12h[i] = (p - close[i - 48]) / close[i - 48] * 10000.0
        if i >= 96 and close[i - 96] > 0.0:
            ret_24h[i] = (p - close[i - 96]) / close[i - 96] * 10000.0
            rv_24h[i] = np.sqrt(max(pf_sr[hp] - pf_sr[hp - 96], 0.0))
            er_24h[i] = abs(ret_24h[i]) / (pf_ar[hp] - pf_ar[hp - 96] + 1e-6)
            b, s = pf_b[hp] - pf_b[hp - 96], pf_s[hp] - pf_s[hp - 96]
            imb_24h[i] = (b - s) / (b + s + 1e-9)
            cvd_div_24h[i] = imb_24h[i] - np.tanh(ret_24h[i] / max(rv_24h[i], 15.0))
            vol_exp_1h_24h[i] = rv_1h[i] / max(rv_24h[i] / np.sqrt(24.0), 1.5)
        if i >= 288 and close[i - 288] > 0.0:
            ret_72h[i] = (p - close[i - 288]) / close[i - 288] * 10000.0
            rv_72h[i] = np.sqrt(max(pf_sr[hp] - pf_sr[hp - 288], 0.0))
            er_72h[i] = abs(ret_72h[i]) / (pf_ar[hp] - pf_ar[hp - 288] + 1e-6)
        if i >= 672 and close[i - 672] > 0.0:
            ret_7d[i] = (p - close[i - 672]) / close[i - 672] * 10000.0

    return (
        ret_15m, ret_1h, ret_4h, ret_12h, ret_24h, ret_72h, ret_7d,
        rv_1h, rv_4h, rv_24h, rv_72h,
        er_4h, er_24h, er_72h,
        imb_1h, imb_4h, imb_24h, cvd_div_4h, cvd_div_24h, vol_exp_1h_24h,
    )


def build_symbol_15m_factors(
    symbol: str,
    fut_df: pl.DataFrame,
    spot_df: pl.DataFrame | None,
    prem_df: pl.DataFrame | None,
    fund_df: pl.DataFrame | None,
    met_df: pl.DataFrame | None,
    coinbase_df: pl.DataFrame | None,
) -> pl.DataFrame:
    """Strictly causal 15m dimensionless factor table for a single perpetual symbol."""
    ts = fut_df["available_time_ms"].to_numpy().astype(np.int64)
    open_p = fut_df["open"].to_numpy().astype(np.float64)
    high_p = fut_df["high"].to_numpy().astype(np.float64)
    low_p = fut_df["low"].to_numpy().astype(np.float64)
    close_p = fut_df["close"].to_numpy().astype(np.float64)
    qv = fut_df["quote_vol"].to_numpy().astype(np.float64)
    tbq = fut_df["taker_buy_quote_vol"].to_numpy().astype(np.float64)
    n = len(ts)

    (
        ret_15m, ret_1h, ret_4h, ret_12h, ret_24h, ret_72h, ret_7d,
        rv_1h, rv_4h, rv_24h, rv_72h,
        er_4h, er_24h, er_72h,
        imb_1h, imb_4h, imb_24h, cvd_div_4h, cvd_div_24h, vol_exp_1h_24h,
    ) = _core_15m_factors_numba(close_p, high_p, low_p, qv, tbq)

    # Dimensionless 24h (96 bars) & 7d (672 bars) trailing Z-scores
    qv_z_24h, qv_rank_7d = _rolling_z_and_rank_15m_numba(qv, 96)
    ret_1h_vn = ret_1h / np.maximum(rv_4h / 2.0, 5.0)
    ret_4h_vn = ret_4h / np.maximum(rv_24h / np.sqrt(6.0), 10.0)
    ret_24h_vn = ret_24h / np.maximum(rv_72h / np.sqrt(3.0), 20.0)
    vol_adj_mom_72h = ret_72h / np.maximum(rv_72h, 30.0)

    # Perp Premium (15m) & Exact Binance Spot Basis (15m) — bounded staleness (2h) to prevent phantom carry
    prem_bps = np.zeros(n)
    if prem_df is not None and prem_df.height > 0:
        prem_bps = np.nan_to_num(
            _asof(
                ts,
                prem_df["available_time_ms"].to_numpy().astype(np.int64),
                prem_df["close"].to_numpy().astype(np.float64) * 10000.0,
                max_stale_ms=2 * 3_600_000,
            ),
            nan=0.0,
        )
    prem_z_7d, _ = _rolling_z_and_rank_15m_numba(prem_bps, 672)

    spot_basis_bps = np.zeros(n)
    if spot_df is not None and spot_df.height > 0:
        sp = _asof(
            ts,
            spot_df["available_time_ms"].to_numpy().astype(np.int64),
            spot_df["close"].to_numpy().astype(np.float64),
            max_stale_ms=2 * 3_600_000,
        )
        vsp = (~np.isnan(sp)) & (sp > 0.0)
        spot_basis_bps[vsp] = (close_p[vsp] - sp[vsp]) / sp[vsp] * 10000.0
    spot_basis_z_7d, _ = _rolling_z_and_rank_15m_numba(spot_basis_bps, 672)

    # Funding Rate (8h) — strict 12h staleness guard so missing/paused feeds never carry stale funding
    fund_bps = np.zeros(n)
    if fund_df is not None and fund_df.height > 0:
        fund_bps = np.nan_to_num(
            _asof(
                ts,
                fund_df["available_time_ms"].to_numpy().astype(np.int64),
                fund_df["funding_rate_bps"].to_numpy().astype(np.float64),
                max_stale_ms=12 * 3_600_000,
            ),
            nan=0.0,
        )
    fund_z_14d, _ = _rolling_z_and_rank_15m_numba(fund_bps, 1344)

    # 5m OI & Top/Global L/S metrics
    oi_chg_4h = np.zeros(n)
    oi_chg_24h = np.zeros(n)
    top_vs_global = np.zeros(n)
    if met_df is not None and met_df.height > 0:
        mts = met_df["available_time_ms"].to_numpy().astype(np.int64)
        oi = met_df["open_interest"].to_numpy().astype(np.float64)
        tls = met_df["top_ls_position_ratio"].to_numpy().astype(np.float64)
        gls = met_df["global_ls_account_ratio"].to_numpy().astype(np.float64)

        def _pct(arr: np.ndarray, lag_ms: int) -> np.ndarray:
            c_v = _asof(ts, mts, arr)
            p_v = _asof(ts - lag_ms, mts, arr)
            v = (~np.isnan(c_v)) & (~np.isnan(p_v)) & (np.abs(p_v) > 1e-12)
            o = np.zeros(n)
            o[v] = (c_v[v] - p_v[v]) / np.abs(p_v[v]) * 100.0
            return o

        oi_chg_4h = _pct(oi, 14_400_000)
        oi_chg_24h = _pct(oi, 86_400_000)
        t_now = np.nan_to_num(_asof(ts, mts, tls), nan=1.0)
        g_now = np.nan_to_num(_asof(ts, mts, gls), nan=1.0)
        top_vs_global = np.log(np.maximum(t_now, 1e-4) / np.maximum(g_now, 1e-4))

    # Coinbase BTC-USD Spot Premium (computed on BTCUSDT, later broadcast to all 15 coins at exact T)
    cb_prem_bps = np.zeros(n)
    if coinbase_df is not None and coinbase_df.height > 0 and symbol == "BTCUSDT":
        cb_c = _asof(ts, coinbase_df["available_time_ms"].to_numpy().astype(np.int64), coinbase_df["cb_btc_close"].to_numpy().astype(np.float64))
        vcb = (~np.isnan(cb_c)) & (cb_c > 0.0)
        cb_prem_bps[vcb] = (cb_c[vcb] - close_p[vcb]) / close_p[vcb] * 10000.0
    cb_prem_z_24h, _ = _rolling_z_and_rank_15m_numba(cb_prem_bps, 96)

    dates_utc = [dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d") for t in ts]

    return pl.DataFrame(
        {
            "timestamp": ts,
            "date_utc": dates_utc,
            "symbol": [symbol] * n,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "quote_vol": qv,
            "ret_15m_bps": ret_15m,
            "ret_1h_bps": ret_1h,
            "ret_4h_bps": ret_4h,
            "ret_12h_bps": ret_12h,
            "ret_24h_bps": ret_24h,
            "ret_72h_bps": ret_72h,
            "ret_7d_bps": ret_7d,
            "ret_1h_vn": ret_1h_vn,
            "ret_4h_vn": ret_4h_vn,
            "ret_24h_vn": ret_24h_vn,
            "vol_adj_mom_72h": vol_adj_mom_72h,
            "rv_1h_bps": rv_1h,
            "rv_4h_bps": rv_4h,
            "rv_24h_bps": rv_24h,
            "rv_72h_bps": rv_72h,
            "vol_exp_1h_24h": vol_exp_1h_24h,
            "er_4h": er_4h,
            "er_24h": er_24h,
            "er_72h": er_72h,
            "imb_1h": imb_1h,
            "imb_4h": imb_4h,
            "imb_24h": imb_24h,
            "cvd_div_4h": cvd_div_4h,
            "cvd_div_24h": cvd_div_24h,
            "qv_z_24h": qv_z_24h,
            "qv_rank_7d": qv_rank_7d,
            "perp_prem_bps": prem_bps,
            "perp_prem_z_7d": prem_z_7d,
            "spot_basis_bps": spot_basis_bps,
            "spot_basis_z_7d": spot_basis_z_7d,
            "funding_rate_bps": fund_bps,
            "funding_z_14d": fund_z_14d,
            "oi_chg_4h_pct": oi_chg_4h,
            "oi_chg_24h_pct": oi_chg_24h,
            "top_vs_global_ls_div": top_vs_global,
            "cb_prem_bps": cb_prem_bps,
            "cb_prem_z_24h": cb_prem_z_24h,
        }
    )


def fuse_cross_sectional_and_news_events(
    panel_df: pl.DataFrame,
    events: list[dict[str, Any]],
) -> pl.DataFrame:
    """Fuse strictly causal 15-coin cross-sectional features + 3-layer News Time-Decay + 4-Regime classifier."""
    # Broadcast Coinbase BTC spot premium & BTC macro trend across all symbols strictly at exact T
    btc_cb = (
        panel_df.filter(pl.col("symbol") == "BTCUSDT")
        .select(
            [
                "timestamp",
                pl.col("cb_prem_bps").alias("_cb"),
                pl.col("cb_prem_z_24h").alias("_cbz"),
                pl.col("ret_72h_bps").alias("btc_ret_72h_bps"),
                pl.col("ret_7d_bps").alias("btc_ret_7d_bps"),
            ]
        )
    )
    if btc_cb.height > 0:
        panel_df = (
            panel_df.join(btc_cb, on="timestamp", how="left")
            .with_columns(
                pl.col("_cb").fill_null(0.0).alias("cb_prem_bps"),
                pl.col("_cbz").fill_null(0.0).alias("cb_prem_z_24h"),
                pl.col("btc_ret_72h_bps").fill_null(0.0),
                pl.col("btc_ret_7d_bps").fill_null(0.0),
            )
            .drop(["_cb", "_cbz"])
        )
    else:
        panel_df = panel_df.with_columns(
            pl.lit(0.0).alias("btc_ret_72h_bps"),
            pl.lit(0.0).alias("btc_ret_7d_bps"),
        )

    # 15-coin cross-sectional aggregates strictly at timestamp T
    mkt = panel_df.group_by("timestamp").agg(
        pl.col("ret_4h_bps").mean().alias("mkt_ret_4h_bps"),
        pl.col("ret_24h_bps").mean().alias("mkt_ret_24h_bps"),
        pl.col("ret_72h_bps").mean().alias("mkt_ret_72h_bps"),
        (pl.col("ret_24h_bps") > 0).mean().alias("mkt_breadth_24h"),
        pl.col("imb_24h").mean().alias("mkt_imb_24h"),
        pl.col("funding_rate_bps").mean().alias("mkt_funding_bps"),
        pl.col("perp_prem_bps").mean().alias("mkt_prem_bps"),
        pl.col("vol_adj_mom_72h").mean().alias("mkt_vol_adj_mom_72h"),
        pl.col("rv_72h_bps").mean().alias("mkt_rv_72h_bps"),
    )
    panel_df = panel_df.join(mkt, on="timestamp", how="left").with_columns(
        (pl.col("ret_4h_bps") - pl.col("mkt_ret_4h_bps")).alias("rel_ret_4h_bps"),
        (pl.col("ret_24h_bps") - pl.col("mkt_ret_24h_bps")).alias("rel_ret_24h_bps"),
        (pl.col("ret_72h_bps") - pl.col("mkt_ret_72h_bps")).alias("rel_ret_72h_bps"),
        (pl.col("imb_24h") - pl.col("mkt_imb_24h")).alias("rel_imb_24h"),
        (pl.col("funding_rate_bps") - pl.col("mkt_funding_bps")).alias("rel_funding_bps"),
        (pl.col("perp_prem_bps") - pl.col("mkt_prem_bps")).alias("rel_prem_bps"),
        (pl.col("vol_adj_mom_72h") - pl.col("mkt_vol_adj_mom_72h")).alias("rel_vol_adj_mom_72h"),
        (pl.col("rv_72h_bps") - pl.col("mkt_rv_72h_bps")).alias("rel_rv_72h_bps"),
    )

    # Strictly causal 3-layer News & Event Time-Decay Series aligned to unique sorted timestamps
    uniq_ts = np.sort(panel_df["timestamp"].unique().to_numpy().astype(np.int64))
    ev_decay, is_mpre, is_eact = compute_causal_event_decay_series(uniq_ts, events)
    ev_df = pl.DataFrame(
        {
            "timestamp": uniq_ts,
            "event_decay_score": ev_decay,
            "is_macro_pre": is_mpre,
            "is_event_active": is_eact,
        }
    )
    panel_df = panel_df.join(ev_df, on="timestamp", how="left")

    # Strictly causal 4-Regime classification (scale-free across all 15 coins!)
    panel_df = panel_df.with_columns(
        pl.when(pl.col("is_macro_pre") > 0.5)
        .then(pl.lit("LOW_VOL_RANGE"))
        .when((pl.col("is_event_active") > 0.5) & (pl.col("vol_exp_1h_24h") >= 1.5))
        .then(pl.lit("EVENT_SHOCK"))
        .when((pl.col("vol_exp_1h_24h") >= 2.2) & (pl.col("qv_z_24h") >= 2.5))
        .then(pl.lit("EVENT_SHOCK"))
        .when((pl.col("ret_24h_vn") >= 0.75) & (pl.col("er_24h") >= 0.16))
        .then(pl.lit("UPTREND"))
        .when((pl.col("ret_24h_vn") <= -0.75) & (pl.col("er_24h") >= 0.16))
        .then(pl.lit("DOWNTREND"))
        .otherwise(pl.lit("LOW_VOL_RANGE"))
        .alias("regime")
    )

    return panel_df.sort(["symbol", "timestamp"])
