from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import polars as pl

from src.feature_engine.features import CausalGridState

REGIME_V2_LABELS = [
    "EVENT_SHOCK",
    "UPTREND",
    "DOWNTREND",
    "LOW_VOL_RANGE",
]


def _asof_lookup(
    eval_ts: np.ndarray,
    src_ts: np.ndarray,
    src_vals: np.ndarray,
    max_staleness_ms: int | None = None,
) -> np.ndarray:
    """Strictly causal as-of lookup: returns latest value with `src_ts <= eval_ts`."""
    m = len(eval_ts)
    out = np.full(m, np.nan, dtype=np.float64)
    if len(src_ts) == 0:
        return out
    idx = np.searchsorted(src_ts, eval_ts, side="right") - 1
    valid = idx >= 0
    if max_staleness_ms is not None:
        safe = np.maximum(idx, 0)
        valid &= (eval_ts - src_ts[safe]) <= max_staleness_ms
    out[valid] = src_vals[idx[valid]]
    return out


def _asof_pct_change(
    eval_ts: np.ndarray,
    src_ts: np.ndarray,
    src_vals: np.ndarray,
    lag_ms: int,
    in_bps: bool = False,
) -> np.ndarray:
    cur = _asof_lookup(eval_ts, src_ts, src_vals)
    prev = _asof_lookup(eval_ts - int(lag_ms), src_ts, src_vals)
    valid = (~np.isnan(cur)) & (~np.isnan(prev)) & (np.abs(prev) > 1e-12)
    scale = 10000.0 if in_bps else 100.0
    out = np.full(len(eval_ts), np.nan, dtype=np.float64)
    out[valid] = (cur[valid] - prev[valid]) / np.abs(prev[valid]) * scale
    return out


def _trailing_causal_zscore(vals: np.ndarray, window_steps: int) -> np.ndarray:
    """Strictly causal trailing Z-score using ONLY `[i - window_steps, i]` (zero lookahead)."""
    n = len(vals)
    out = np.full(n, 0.0, dtype=np.float64)
    if n < 5:
        return out
    clean = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    cs = np.concatenate([[0.0], np.cumsum(clean)])
    cs2 = np.concatenate([[0.0], np.cumsum(clean * clean)])
    for i in range(n):
        lo = max(0, i - window_steps)
        cnt = i - lo
        if cnt < 10:
            out[i] = 0.0
            continue
        # Strictly exclude current point i from baseline mean/std so shock spikes stand out cleanly
        mean = (cs[i] - cs[lo]) / cnt
        var = max((cs2[i] - cs2[lo]) / cnt - mean * mean, 0.0)
        std = np.sqrt(var)
        if std > 1e-12:
            out[i] = (clean[i] - mean) / std
    return out


def _compute_efficiency_and_vol(
    eval_ts: np.ndarray,
    grid: CausalGridState,
    window_ms: int,
    step_ms: int = 10_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal price return (bps), Kaufman Efficiency Ratio ER in [0,1], and realized vol (bps)."""
    m = len(eval_ts)
    ret_bps = np.full(m, np.nan, dtype=np.float64)
    er = np.full(m, np.nan, dtype=np.float64)
    rvol = np.full(m, np.nan, dtype=np.float64)

    n_steps = max(int(window_ms // step_ms), 2)
    step_bins = max(int(step_ms // grid.grid_ms), 1)
    w_bins = n_steps * step_bins

    eval_bins = ((eval_ts - grid.t_origin) // grid.grid_ms).astype(np.int64)
    cp = grid.close_price
    n_grid = grid.n_bins

    for idx in range(m):
        b = int(eval_bins[idx])
        b0 = b - w_bins
        if b < 0 or b >= n_grid or b0 < 0:
            continue
        p_now = cp[b]
        p_start = cp[b0]
        if np.isnan(p_now) or np.isnan(p_start) or p_start <= 0.0:
            continue
        net_bps = (p_now - p_start) / p_start * 10000.0
        ret_bps[idx] = net_bps

        # Sum absolute step returns & squared step returns over strictly causal path (b0 -> b)
        path_abs = 0.0
        path_sq = 0.0
        prev_p = p_start
        for k in range(1, n_steps + 1):
            pk = cp[b0 + k * step_bins]
            if not np.isnan(pk) and prev_p > 0.0:
                r = (pk - prev_p) / prev_p * 10000.0
                path_abs += abs(r)
                path_sq += r * r
                prev_p = pk
        er[idx] = abs(net_bps) / (path_abs + 1e-6) if path_abs > 1e-6 else 0.0
        rvol[idx] = np.sqrt(max(path_sq, 0.0))

    return ret_bps, er, rvol


def attach_v2_multisource_and_regimes(
    features_df: pl.DataFrame,
    grid: CausalGridState,
    metrics_df: pl.DataFrame | None = None,
    premium_df: pl.DataFrame | None = None,
    funding_df: pl.DataFrame | None = None,
    eth_df: pl.DataFrame | None = None,
    sol_df: pl.DataFrame | None = None,
    macro_events: list[dict[str, Any]] | None = None,
    regime_cfg: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Attach strictly causal v2 orthogonal multi-factors & 4-Regime classifications.

    Causality guarantee:
    - Every external source (5m metrics, 1m premium index, 1m ETH/SOL klines, funding rate)
      is aligned strictly by `available_time_ms <= T` (completed bar close time).
    - All trailing Z-scores, returns, efficiency ratios, and volatility ratios use strictly `<= T`.
    - Macro calendar windows are scheduled ex-ante UTC timestamps.
    """
    cfg = regime_cfg or {}
    eval_ts = features_df["timestamp"].to_numpy().astype(np.int64)
    m = len(eval_ts)
    if m == 0:
        return features_df

    step_sec = float(np.median(np.diff(eval_ts))) / 1000.0 if m > 1 else 30.0
    steps_4h = max(int(round(4 * 3600 / max(step_sec, 1.0))), 20)
    new_cols: dict[str, np.ndarray | list[str]] = {}

    # ------------------------------------------------------------------
    # 1. Multi-Scale Geometric & Volatility Regime Factors (Pure Tick-Causal)
    # ------------------------------------------------------------------
    ret_5m, er_5m, rv_5m = _compute_efficiency_and_vol(eval_ts, grid, 300_000, step_ms=10_000)
    ret_15m, er_15m, rv_15m = _compute_efficiency_and_vol(eval_ts, grid, 900_000, step_ms=30_000)
    ret_60m, er_60m, rv_60m = _compute_efficiency_and_vol(eval_ts, grid, 3_600_000, step_ms=60_000)

    rv_1m = (
        np.nan_to_num(features_df["realized_vol_bps_60s"].to_numpy().astype(np.float64), nan=0.0)
        if "realized_vol_bps_60s" in features_df.columns
        else rv_5m / np.sqrt(5.0)
    )
    # Normalize 60m vol to 1m scale (`rv_60m / sqrt(60)`) so ratio > 2.5 means genuine shock expansion!
    rv_60m_per_1m = np.maximum(np.nan_to_num(rv_60m, nan=1.0) / np.sqrt(60.0), 0.5)
    vol_exp_1m_60m = rv_1m / rv_60m_per_1m

    tps_10s = (
        np.nan_to_num(features_df["trades_per_sec_10s"].to_numpy().astype(np.float64), nan=0.0)
        if "trades_per_sec_10s" in features_df.columns
        else np.zeros(m)
    )
    not_60s = (
        np.nan_to_num(features_df["buy_notional_60s"].to_numpy().astype(np.float64), nan=0.0)
        + np.nan_to_num(features_df["sell_notional_60s"].to_numpy().astype(np.float64), nan=0.0)
        if "buy_notional_60s" in features_df.columns
        else np.zeros(m)
    )
    tps_z_4h = _trailing_causal_zscore(tps_10s, steps_4h)
    not_z_4h = _trailing_causal_zscore(not_60s, steps_4h)

    new_cols["ret_5m_bps"] = ret_5m
    new_cols["ret_15m_bps"] = ret_15m
    new_cols["ret_60m_bps"] = ret_60m
    new_cols["efficiency_ratio_5m"] = er_5m
    new_cols["efficiency_ratio_15m"] = er_15m
    new_cols["efficiency_ratio_60m"] = er_60m
    new_cols["realized_vol_15m_bps"] = rv_15m
    new_cols["realized_vol_60m_bps"] = rv_60m
    new_cols["vol_expansion_1m_60m"] = vol_exp_1m_60m
    new_cols["tps_zscore_4h"] = tps_z_4h
    new_cols["notional_zscore_4h"] = not_z_4h

    # ------------------------------------------------------------------
    # 2. 5m OI & Top-Trader vs Global Long/Short Ratio Factors
    # ------------------------------------------------------------------
    oi_chg_15m = np.full(m, 0.0, dtype=np.float64)
    oi_chg_60m = np.full(m, 0.0, dtype=np.float64)
    top_ls_pos = np.full(m, 1.0, dtype=np.float64)
    global_ls = np.full(m, 1.0, dtype=np.float64)
    top_vs_global_div = np.full(m, 0.0, dtype=np.float64)
    top_ls_chg_30m = np.full(m, 0.0, dtype=np.float64)
    taker_ls_5m = np.full(m, 1.0, dtype=np.float64)

    if metrics_df is not None and metrics_df.height > 0:
        mts = metrics_df["available_time_ms"].to_numpy().astype(np.int64)
        oi_v = metrics_df["open_interest"].to_numpy().astype(np.float64)
        tls_v = metrics_df["top_ls_position_ratio"].to_numpy().astype(np.float64)
        gls_v = metrics_df["global_ls_account_ratio"].to_numpy().astype(np.float64)
        tk_v = metrics_df["taker_ls_vol_ratio"].to_numpy().astype(np.float64)

        oi_chg_15m = np.nan_to_num(_asof_pct_change(eval_ts, mts, oi_v, 900_000, in_bps=False), nan=0.0)
        oi_chg_60m = np.nan_to_num(_asof_pct_change(eval_ts, mts, oi_v, 3_600_000, in_bps=False), nan=0.0)
        top_ls_pos = np.nan_to_num(_asof_lookup(eval_ts, mts, tls_v), nan=1.0)
        global_ls = np.nan_to_num(_asof_lookup(eval_ts, mts, gls_v), nan=1.0)
        # Positive = top traders more long than retail; Negative = retail crowded long while top traders reduce/short
        top_vs_global_div = np.log(np.maximum(top_ls_pos, 1e-4) / np.maximum(global_ls, 1e-4))
        top_ls_chg_30m = np.nan_to_num(_asof_pct_change(eval_ts, mts, tls_v, 1_800_000, in_bps=False), nan=0.0)
        taker_ls_5m = np.nan_to_num(_asof_lookup(eval_ts, mts, tk_v), nan=1.0)

    # OI x Price 4-quadrant numeric encoding:
    # +2 = Price UP + OI UP (genuine new longs), +1 = Price UP + OI DOWN (short covering)
    # -2 = Price DN + OI UP (genuine new shorts), -1 = Price DN + OI DOWN (long liquidation cascade)
    r15_clean = np.nan_to_num(ret_15m, nan=0.0)
    oi_quad = np.where(
        r15_clean >= 0,
        np.where(oi_chg_15m >= 0, 2.0, 1.0),
        np.where(oi_chg_15m >= 0, -2.0, -1.0),
    )
    # Liquidation cascade proxy (strictly causal): sharp OI drop + surging TPS + sharp price move
    liq_cascade_proxy = np.maximum(-oi_chg_15m, 0.0) * np.maximum(tps_z_4h, 0.0) * np.tanh(np.abs(r15_clean) / 30.0)

    new_cols["oi_chg_15m_pct"] = oi_chg_15m
    new_cols["oi_chg_60m_pct"] = oi_chg_60m
    new_cols["top_ls_position_ratio"] = top_ls_pos
    new_cols["global_ls_account_ratio"] = global_ls
    new_cols["top_vs_global_ls_div"] = top_vs_global_div
    new_cols["top_ls_chg_30m_pct"] = top_ls_chg_30m
    new_cols["taker_ls_vol_ratio_5m"] = taker_ls_5m
    new_cols["oi_price_quadrant"] = oi_quad
    new_cols["liquidation_cascade_proxy"] = liq_cascade_proxy

    # ------------------------------------------------------------------
    # 3. Perp-Spot Basis (1m Premium Index) & Funding Rate
    # ------------------------------------------------------------------
    prem_bps = np.full(m, 0.0, dtype=np.float64)
    prem_chg_15m = np.full(m, 0.0, dtype=np.float64)
    prem_z_4h = np.full(m, 0.0, dtype=np.float64)
    if premium_df is not None and premium_df.height > 0:
        pts = premium_df["available_time_ms"].to_numpy().astype(np.int64)
        pv = premium_df["premium_bps"].to_numpy().astype(np.float64)
        prem_bps = np.nan_to_num(_asof_lookup(eval_ts, pts, pv), nan=0.0)
        prem_prev = np.nan_to_num(_asof_lookup(eval_ts - 900_000, pts, pv), nan=0.0)
        prem_chg_15m = prem_bps - prem_prev
        prem_z_4h = _trailing_causal_zscore(prem_bps, steps_4h)

    fund_bps = np.full(m, 0.0, dtype=np.float64)
    if funding_df is not None and funding_df.height > 0:
        fts = funding_df["available_time_ms"].to_numpy().astype(np.int64)
        fv = funding_df["funding_rate_bps"].to_numpy().astype(np.float64)
        fund_bps = np.nan_to_num(_asof_lookup(eval_ts, fts, fv), nan=0.0)

    new_cols["perp_premium_bps"] = prem_bps
    new_cols["perp_premium_chg_15m_bps"] = prem_chg_15m
    new_cols["perp_premium_zscore_4h"] = prem_z_4h
    new_cols["funding_rate_bps"] = fund_bps
    new_cols["perp_overheat_score"] = prem_z_4h * np.sign(prem_bps) + np.where(np.abs(fund_bps) > 1.5, np.sign(fund_bps), 0.0)

    # ------------------------------------------------------------------
    # 4. Cross-Asset Breadth & Lead-Lag (ETHUSDT & SOLUSDT 1m Klines)
    # ------------------------------------------------------------------
    eth_ret_5m = np.zeros(m, dtype=np.float64)
    sol_ret_5m = np.zeros(m, dtype=np.float64)
    eth_ret_15m = np.zeros(m, dtype=np.float64)
    sol_ret_15m = np.zeros(m, dtype=np.float64)
    alt_buy_imb_5m = np.zeros(m, dtype=np.float64)

    def _alt_features(alt_df: pl.DataFrame | None, pfx: str):
        if alt_df is None or alt_df.height == 0:
            return np.zeros(m), np.zeros(m), np.zeros(m)
        ats = alt_df["available_time_ms"].to_numpy().astype(np.int64)
        ac = alt_df[f"{pfx}_close"].to_numpy().astype(np.float64)
        aq = alt_df[f"{pfx}_quote_vol"].to_numpy().astype(np.float64)
        ab = alt_df[f"{pfx}_taker_buy_quote_vol"].to_numpy().astype(np.float64)
        r5 = np.nan_to_num(_asof_pct_change(eval_ts, ats, ac, 300_000, in_bps=True), nan=0.0)
        r15 = np.nan_to_num(_asof_pct_change(eval_ts, ats, ac, 900_000, in_bps=True), nan=0.0)
        # 5-bar causal taker buy imbalance
        cs_q = np.concatenate([[0.0], np.cumsum(np.nan_to_num(aq, nan=0.0))])
        cs_b = np.concatenate([[0.0], np.cumsum(np.nan_to_num(ab, nan=0.0))])
        idx_hi = np.searchsorted(ats, eval_ts, side="right")
        idx_lo = np.maximum(idx_hi - 5, 0)
        q5 = cs_q[idx_hi] - cs_q[idx_lo]
        b5 = cs_b[idx_hi] - cs_b[idx_lo]
        imb5 = np.where(q5 > 1.0, (2.0 * b5 - q5) / (q5 + 1e-9), 0.0)
        return r5, r15, imb5

    eth_ret_5m, eth_ret_15m, eth_imb5 = _alt_features(eth_df, "eth")
    sol_ret_5m, sol_ret_15m, sol_imb5 = _alt_features(sol_df, "sol")
    alt_avg_ret_5m = 0.5 * (eth_ret_5m + sol_ret_5m)
    alt_avg_ret_15m = 0.5 * (eth_ret_15m + sol_ret_15m)
    alt_buy_imb_5m = 0.5 * (eth_imb5 + sol_imb5)
    btc_r5 = np.nan_to_num(ret_5m, nan=0.0)
    btc_vs_alt_div_5m = btc_r5 - alt_avg_ret_5m
    # +1 when BTC, ETH, SOL all move in the same direction, -1 when diverging
    cross_alignment = (np.sign(btc_r5) * np.sign(eth_ret_5m) + np.sign(btc_r5) * np.sign(sol_ret_5m)) * 0.5

    new_cols["eth_ret_5m_bps"] = eth_ret_5m
    new_cols["sol_ret_5m_bps"] = sol_ret_5m
    new_cols["alt_avg_ret_5m_bps"] = alt_avg_ret_5m
    new_cols["alt_avg_ret_15m_bps"] = alt_avg_ret_15m
    new_cols["btc_vs_alt_div_5m_bps"] = btc_vs_alt_div_5m
    new_cols["alt_taker_buy_imbalance_5m"] = alt_buy_imb_5m
    new_cols["cross_asset_alignment"] = cross_alignment

    # ------------------------------------------------------------------
    # 5. UTC Time Rhythm & Funding Settlement Windows
    # ------------------------------------------------------------------
    sec_of_day = ((eval_ts // 1000) % 86400).astype(np.float64)
    utc_hour = sec_of_day / 3600.0
    is_us_session = ((utc_hour >= 13.5) & (utc_hour <= 17.5)).astype(np.float64)
    is_asia_thin = ((utc_hour >= 1.0) & (utc_hour <= 5.0)).astype(np.float64)
    # Distance to nearest 8h funding settlement (00:00, 08:00, 16:00 UTC)
    mod_8h = sec_of_day % 28800.0
    min_to_fund = np.minimum(mod_8h, 28800.0 - mod_8h) / 60.0
    is_funding_win = (min_to_fund <= 15.0).astype(np.float64)

    new_cols["utc_hour"] = utc_hour
    new_cols["is_us_session"] = is_us_session
    new_cols["is_asia_thin_session"] = is_asia_thin
    new_cols["minutes_to_funding_settlement"] = min_to_fund
    new_cols["is_funding_window"] = is_funding_win

    # ------------------------------------------------------------------
    # 6. Scheduled Ex-Ante Macro Calendar Windows
    # ------------------------------------------------------------------
    is_macro_pre = np.zeros(m, dtype=np.float64)
    is_macro_shock = np.zeros(m, dtype=np.float64)
    is_macro_digest = np.zeros(m, dtype=np.float64)
    if macro_events:
        for ev in macro_events:
            t_ev = int(ev["timestamp_ms"])
            dt_ev = eval_ts - t_ev
            is_macro_pre = np.maximum(is_macro_pre, ((dt_ev >= -900_000) & (dt_ev < 0)).astype(np.float64))
            is_macro_shock = np.maximum(is_macro_shock, ((dt_ev >= 0) & (dt_ev <= 300_000)).astype(np.float64))
            is_macro_digest = np.maximum(is_macro_digest, ((dt_ev > 300_000) & (dt_ev <= 1_800_000)).astype(np.float64))

    new_cols["is_macro_pre_window"] = is_macro_pre
    new_cols["is_macro_shock_window"] = is_macro_shock
    new_cols["is_macro_digest_window"] = is_macro_digest

    # ------------------------------------------------------------------
    # 7. Strictly Causal Layer-1 4-Regime Classifier
    # ------------------------------------------------------------------
    ev_tps_z = float(cfg.get("event_tps_zscore", 3.5))
    ev_vol_exp = float(cfg.get("event_vol_expansion", 2.5))
    ev_min_v1 = float(cfg.get("event_min_vol_1m_bps", 8.0))
    tr_min_er = float(cfg.get("trend_min_er_15m", 0.28))
    tr_min_ret = float(cfg.get("trend_min_ret_15m_bps", 12.0))
    lv_max_v5 = float(cfg.get("low_vol_max_vol_5m_bps", 10.0))

    cvd_300 = (
        np.nan_to_num(features_df["cvd_change_300s"].to_numpy().astype(np.float64), nan=0.0)
        if "cvd_change_300s" in features_df.columns
        else np.zeros(m)
    )
    b_abs = (
        np.nan_to_num(features_df["buy_absorption_proxy"].to_numpy().astype(np.float64), nan=0.0)
        if "buy_absorption_proxy" in features_df.columns
        else np.zeros(m)
    )
    s_abs = (
        np.nan_to_num(features_df["sell_absorption_proxy"].to_numpy().astype(np.float64), nan=0.0)
        if "sell_absorption_proxy" in features_df.columns
        else np.zeros(m)
    )
    mom_rev = (
        np.nan_to_num(features_df["momentum_reversal_score"].to_numpy().astype(np.float64), nan=0.0)
        if "momentum_reversal_score" in features_df.columns
        else np.zeros(m)
    )

    regimes = np.full(m, "LOW_VOL_RANGE", dtype=object)
    substates = np.full(m, "LOW_VOL_SLEEP", dtype=object)

    for i in range(m):
        # Priority 0: Pre-macro defensive blackout (liquidity pulled before release)
        if is_macro_pre[i] > 0.5:
            regimes[i] = "LOW_VOL_RANGE"
            substates[i] = "MACRO_PRE_BLACKOUT"
            continue

        # Priority 1: Event-Driven Shock (scheduled macro release OR endogenous microstructure shock)
        endog_shock = (
            ((tps_z_4h[i] >= ev_tps_z) or (vol_exp_1m_60m[i] >= ev_vol_exp))
            and (rv_1m[i] >= ev_min_v1)
        )
        macro_active = (is_macro_shock[i] > 0.5) or ((is_macro_digest[i] > 0.5) and (rv_1m[i] >= ev_min_v1 * 0.7))
        if endog_shock or macro_active:
            regimes[i] = "EVENT_SHOCK"
            if (b_abs[i] > 0.25) or (s_abs[i] > 0.25) or (mom_rev[i] > 0.45):
                substates[i] = "EVENT_CLIMAX"
            else:
                substates[i] = "EVENT_IMPULSE"
            continue

        # Priority 2: Low-Vol Chop Filter (NO_TRADE in Taker mode)
        v5 = rv_5m[i] if not np.isnan(rv_5m[i]) else 0.0
        e15 = er_15m[i] if not np.isnan(er_15m[i]) else 0.0
        r15 = ret_15m[i] if not np.isnan(ret_15m[i]) else 0.0
        r60 = ret_60m[i] if not np.isnan(ret_60m[i]) else 0.0

        if v5 < lv_max_v5 and e15 < tr_min_er:
            regimes[i] = "LOW_VOL_RANGE"
            substates[i] = "LOW_VOL_SLEEP"
            continue

        # Priority 3 & 4: Medium-Frequency Uptrend / Downtrend (Price Path Efficiency + Flow Resonance)
        if r15 >= tr_min_ret and e15 >= tr_min_er and (cvd_300[i] > 0.0 or r60 > 0.0):
            regimes[i] = "UPTREND"
            substates[i] = "UPTREND_OI_CONFIRM" if oi_chg_15m[i] >= 0.0 else "UPTREND_SHORT_COVER"
        elif r15 <= -tr_min_ret and e15 >= tr_min_er and (cvd_300[i] < 0.0 or r60 < 0.0):
            regimes[i] = "DOWNTREND"
            substates[i] = "DOWNTREND_LIQ_CASCADE" if liq_cascade_proxy[i] > 0.5 else "DOWNTREND_OI_CONFIRM"
        else:
            regimes[i] = "LOW_VOL_RANGE"
            substates[i] = "MIXED_CHOP"

    new_cols["regime_v2"] = regimes.tolist()
    new_cols["regime_substate"] = substates.tolist()

    return features_df.with_columns([pl.Series(k, v) for k, v in new_cols.items()])
