from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

HFT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

# 17 pure Binance-native, strictly causal, stationary 1m core features
# (ZERO Coinbase API dependency -> 100% Training-Serving Parity in 24/7 live serving!)
CORE_17_BINANCE_FEATURES = [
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
    "mkt_avg_ret_60m_bps",
    "rel_ret_60m_bps",
]

BASE_19_BINANCE_FEATURES = CORE_17_BINANCE_FEATURES + [
    "dist_hi_24h_norm",
    "dist_lo_24h_norm",
]

# Legacy Parquet storage schema keeps cb_prem_z_24h (0.0 for Binance-only synced rows) for backward compatibility
PARQUET_BASE_20_COLS = [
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

ENGINEERED_10_FEATURES = [
    "mom_accel_15m_60m",
    "orderflow_pressure",
    "cvd_absorption_60m",
    "basis_flow_spread",
    "squeeze_breakout_score",
    "rel_strength_div",
    "dist_range_bias",
    "vol_regime_ratio",
    "flow_persistence_5m_15m",
    "prem_mom_interact",
]

ALL_29_FEATURES = BASE_19_BINANCE_FEATURES + ENGINEERED_10_FEATURES
FEAT_IDX_29 = {f: i for i, f in enumerate(ALL_29_FEATURES)}


@njit(cache=True)
def _rolling_causal_zscore_and_rank_numba(vals: np.ndarray, win: int, min_obs: int = 30):
    """Exact bit-for-bit match of v3_factors._rolling_causal_zscore_and_rank_numba.

    Strictly causal O(N) trailing Z-score + sampled 64-point percentile rank over `[i - win, i)`.
    """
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
                if z > 10.0:
                    z = 10.0
                elif z < -10.0:
                    z = -10.0
                z_out[i] = z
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
def _rolling_1m_core_numba(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    quote_vol: np.ndarray,
    taker_buy_q: np.ndarray,
):
    """Exact bit-for-bit match of v3_factors._rolling_window_core_numba for all 1m price/vol/orderflow features."""
    n = len(close)
    buy_q = np.maximum(taker_buy_q, 0.0)
    sell_q = np.maximum(quote_vol - buy_q, 0.0)

    r1 = np.zeros(n, dtype=np.float64)
    abs_r1 = np.zeros(n, dtype=np.float64)
    sq_r1 = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if close[i - 1] > 0.0:
            rr = (close[i] - close[i - 1]) / close[i - 1] * 10000.0
            r1[i] = rr
            abs_r1[i] = abs(rr)
            sq_r1[i] = rr * rr

    pf_buy = np.zeros(n + 1, dtype=np.float64)
    pf_sell = np.zeros(n + 1, dtype=np.float64)
    pf_absr = np.zeros(n + 1, dtype=np.float64)
    pf_sqr = np.zeros(n + 1, dtype=np.float64)
    for i in range(n):
        pf_buy[i + 1] = pf_buy[i] + buy_q[i]
        pf_sell[i + 1] = pf_sell[i] + sell_q[i]
        pf_absr[i + 1] = pf_absr[i] + abs_r1[i]
        pf_sqr[i + 1] = pf_sqr[i] + sq_r1[i]

    ret_5m = np.zeros(n)
    ret_15m = np.zeros(n)
    ret_60m = np.zeros(n)
    ret_4h = np.zeros(n)

    rv_15m = np.zeros(n)
    rv_60m = np.zeros(n)
    rv_4h = np.zeros(n)
    rv_24h = np.zeros(n)

    er_15m = np.zeros(n)
    er_60m = np.zeros(n)

    imb_5m = np.zeros(n)
    imb_15m = np.zeros(n)
    imb_60m = np.zeros(n)

    cvd_div_15m = np.zeros(n)
    cvd_div_60m = np.zeros(n)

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
        if i >= 5 and close[i - 5] > 0.0:
            ret_5m[i] = (p - close[i - 5]) / close[i - 5] * 10000.0
        if i >= 15 and close[i - 15] > 0.0:
            ret_15m[i] = (p - close[i - 15]) / close[i - 15] * 10000.0
        if i >= 60 and close[i - 60] > 0.0:
            ret_60m[i] = (p - close[i - 60]) / close[i - 60] * 10000.0
        if i >= 240 and close[i - 240] > 0.0:
            ret_4h[i] = (p - close[i - 240]) / close[i - 240] * 10000.0

        if i >= 15:
            rv_15m[i] = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 15], 0.0))
            pa15 = pf_absr[hi_p] - pf_absr[hi_p - 15]
            er_15m[i] = abs(ret_15m[i]) / (pa15 + 1e-6)
        if i >= 60:
            rv_60m[i] = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 60], 0.0))
            pa60 = pf_absr[hi_p] - pf_absr[hi_p - 60]
            er_60m[i] = abs(ret_60m[i]) / (pa60 + 1e-6)
        if i >= 240:
            rv_4h[i] = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 240], 0.0))
        if i >= 1440:
            rv24 = np.sqrt(max(pf_sqr[hi_p] - pf_sqr[hi_p - 1440], 0.0))
            rv_24h[i] = rv24
            rv24_per_15m = max(rv24 / np.sqrt(96.0), 1.0)
            vol_exp_15m_24h[i] = rv_15m[i] / rv24_per_15m

        if i >= 5:
            b5 = pf_buy[hi_p] - pf_buy[hi_p - 5]
            s5 = pf_sell[hi_p] - pf_sell[hi_p - 5]
            imb_5m[i] = (b5 - s5) / (b5 + s5 + 1e-9)
        if i >= 15:
            b15 = pf_buy[hi_p] - pf_buy[hi_p - 15]
            s15 = pf_sell[hi_p] - pf_sell[hi_p - 15]
            imb15 = (b15 - s15) / (b15 + s15 + 1e-9)
            imb_15m[i] = imb15
            cvd_div_15m[i] = imb15 - np.tanh(ret_15m[i] / max(rv_15m[i], 2.0))
        if i >= 60:
            b60 = pf_buy[hi_p] - pf_buy[hi_p - 60]
            s60 = pf_sell[hi_p] - pf_sell[hi_p - 60]
            imb60 = (b60 - s60) / (b60 + s60 + 1e-9)
            imb_60m[i] = imb60
            cvd_div_60m[i] = imb60 - np.tanh(ret_60m[i] / max(rv_60m[i], 4.0))

    return (
        ret_5m,
        ret_15m,
        ret_60m,
        ret_4h,
        rv_15m,
        rv_60m,
        rv_4h,
        rv_24h,
        er_15m,
        er_60m,
        imb_5m,
        imb_15m,
        imb_60m,
        cvd_div_15m,
        cvd_div_60m,
        vol_exp_15m_24h,
        dist_hi_24h_bps,
        dist_lo_24h_bps,
    )


def build_feature_matrix_from_base(b_map: dict[str, np.ndarray]) -> np.ndarray:
    """Single Source of Truth: expand 19 Binance-native base features -> 29-column ML feature matrix."""
    clean = {
        f: np.clip(np.nan_to_num(np.asarray(b_map[f], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0)
        for f in BASE_19_BINANCE_FEATURES
    }
    eng = [
        clean["ret_15m_vol_norm"] - 0.5 * clean["ret_60m_vol_norm"],
        clean["imbalance_5m"] * clean["vol_exp_15m_24h"],
        clean["cvd_div_60m"] * (1.0 - np.clip(clean["er_60m"], 0.0, 1.0)),
        clean["perp_premium_z_24h"] - clean["cvd_div_60m"],
        clean["vol_exp_15m_24h"] * clean["er_15m"] * np.sign(clean["ret_5m_bps"]),
        clean["rel_ret_60m_bps"] - 0.5 * clean["mkt_avg_ret_60m_bps"],
        clean["dist_hi_24h_norm"] + clean["dist_lo_24h_norm"],
        clean["rv_15m_bps"] / np.maximum(clean["rv_60m_bps"] * 0.5, 5.0),
        clean["imbalance_5m"] * clean["imbalance_15m"],
        clean["perp_premium_z_24h"] * clean["ret_60m_vol_norm"],
    ]
    return np.column_stack(
        [clean[f] for f in BASE_19_BINANCE_FEATURES]
        + [np.clip(np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0) for c in eng]
    )


def compute_1m_features_single_source(
    sym_bars: dict[str, dict[str, np.ndarray]],
    symbols: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Single Source of Truth 1m feature computation used identically by live_data_sync & live_monitor.

    Expects each symbol in `sym_bars` to have aligned/overlapping 1m arrays:
      ts (int64 ms), open, high, low, close, quote_vol, taker_buy_quote_vol, prem_bps.
    Intersects common timestamps across all symbols so cross-sectional `mkt_avg_ret_60m_bps` is 100% causal.
    """
    use_syms = symbols or [s for s in HFT_SYMBOLS if s in sym_bars]
    if not use_syms:
        return {}

    common_ts = sorted(set.intersection(*(set(sym_bars[s]["ts"].tolist()) for s in use_syms)))
    if len(common_ts) == 0:
        return {}
    ts_arr = np.array(common_ts, dtype=np.int64)
    n = len(ts_arr)

    aligned: dict[str, dict[str, np.ndarray]] = {}
    core_map: dict[str, tuple[np.ndarray, ...]] = {}
    ret60_map: dict[str, np.ndarray] = {}

    for sym in use_syms:
        raw = sym_bars[sym]
        idx_map = {int(t): i for i, t in enumerate(raw["ts"].tolist())}
        pick = np.array([idx_map[t] for t in common_ts], dtype=np.int64)
        d = {
            k: np.asarray(raw[k][pick], dtype=np.float64)
            for k in ("open", "high", "low", "close", "quote_vol", "taker_buy_quote_vol", "prem_bps")
        }
        aligned[sym] = d
        core = _rolling_1m_core_numba(
            d["close"],
            d["high"],
            d["low"],
            d["quote_vol"],
            d["taker_buy_quote_vol"],
        )
        core_map[sym] = core
        ret60_map[sym] = core[2]

    mkt_avg_60m = np.mean(np.vstack([ret60_map[s] for s in use_syms]), axis=0)

    out: dict[str, dict[str, Any]] = {}
    for sym in use_syms:
        d = aligned[sym]
        op, hi, lo, cl, prem_bps = d["open"], d["high"], d["low"], d["close"], d["prem_bps"]
        (
            ret_5m,
            ret_15m,
            ret_60m,
            ret_4h,
            rv_15m,
            rv_60m,
            rv_4h,
            rv_24h,
            er_15m,
            er_60m,
            imb_5m,
            imb_15m,
            _imb_60m,
            cvd_div_15m,
            cvd_div_60m,
            vol_exp_15m_24h,
            dist_hi_24h_bps,
            dist_lo_24h_bps,
        ) = core_map[sym]

        # Exact v3_factors.py vol-normalized stretches & 7-day causal rank / 24h causal premium Z
        _, rv_rank_7d = _rolling_causal_zscore_and_rank_numba(rv_60m, 10080)
        perp_prem_z, _ = _rolling_causal_zscore_and_rank_numba(prem_bps, 1440)

        ret_15m_vol_norm = ret_15m / np.maximum(rv_60m / 2.0, 2.0)
        ret_60m_vol_norm = ret_60m / np.maximum(rv_4h / 2.0, 4.0)
        ret_4h_vol_norm = ret_4h / np.maximum(rv_24h / np.sqrt(6.0), 8.0)
        dist_hi_24h_norm = dist_hi_24h_bps / np.maximum(rv_24h, 15.0)
        dist_lo_24h_norm = dist_lo_24h_bps / np.maximum(rv_24h, 15.0)
        rel_ret_60m = ret_60m - mkt_avg_60m

        b_map = {
            "ret_5m_bps": ret_5m,
            "ret_15m_vol_norm": ret_15m_vol_norm,
            "ret_60m_vol_norm": ret_60m_vol_norm,
            "ret_4h_vol_norm": ret_4h_vol_norm,
            "rv_15m_bps": rv_15m,
            "rv_60m_bps": rv_60m,
            "vol_exp_15m_24h": vol_exp_15m_24h,
            "rv_rank_7d": rv_rank_7d,
            "er_15m": er_15m,
            "er_60m": er_60m,
            "imbalance_5m": imb_5m,
            "imbalance_15m": imb_15m,
            "cvd_div_15m": cvd_div_15m,
            "cvd_div_60m": cvd_div_60m,
            "perp_premium_z_24h": perp_prem_z,
            "mkt_avg_ret_60m_bps": mkt_avg_60m,
            "rel_ret_60m_bps": rel_ret_60m,
            "dist_hi_24h_norm": dist_hi_24h_norm,
            "dist_lo_24h_norm": dist_lo_24h_norm,
        }
        X = build_feature_matrix_from_base(b_map)
        wick_asym = ((np.minimum(op, cl) - lo) - (hi - np.maximum(op, cl))) / np.maximum(cl, 1e-9) * 10000.0

        out[sym] = {
            "ts": ts_arr,
            "open": op,
            "high": hi,
            "low": lo,
            "close": cl,
            "ret_5m_bps": ret_5m,
            "ret_15m_bps": ret_15m,
            "rv_15m_bps": rv_15m,
            "rv_60m_bps": rv_60m,
            "er_60m": er_60m,
            "wick_asym": wick_asym,
            "imbalance_5m": imb_5m,
            "cvd_div_60m": cvd_div_60m,
            "perp_premium_z_24h": perp_prem_z,
            "cb_prem_z_24h": np.zeros(n, dtype=np.float64),
            "base_map": b_map,
            "X": X,
        }
    return out
