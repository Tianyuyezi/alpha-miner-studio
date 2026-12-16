from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numba import njit

from src.oracle_engine.oracle import ExecutionCostModel
from src.trade_engine.timeline import TradeArrays


@njit(cache=True)
def _adaptive_triple_barrier_numba(
    trade_ts: np.ndarray,
    trade_price: np.ndarray,
    decision_ts: np.ndarray,
    tp_bps_arr: np.ndarray,
    sl_bps_arr: np.ndarray,
    max_hold_ms_arr: np.ndarray,
    latency_ms: int,
    rt_fee_bps: float,
    rt_slip_bps: float,
    funding_8h_bps: float,
):
    """Per-sample volatility-adaptive, regime-specific exact tick-level Triple Barrier labeling."""
    m = len(decision_ts)
    n = len(trade_ts)

    entry_ts_out = np.full(m, -1, dtype=np.int64)
    entry_price_out = np.full(m, np.nan, dtype=np.float64)

    long_bar = np.zeros(m, dtype=np.int8)
    long_exit_ts = np.full(m, -1, dtype=np.int64)
    long_gross_bps = np.full(m, np.nan, dtype=np.float64)
    long_net_bps = np.full(m, np.nan, dtype=np.float64)
    long_mfe_bps = np.full(m, np.nan, dtype=np.float64)
    long_mae_bps = np.full(m, np.nan, dtype=np.float64)

    short_bar = np.zeros(m, dtype=np.int8)
    short_exit_ts = np.full(m, -1, dtype=np.int64)
    short_gross_bps = np.full(m, np.nan, dtype=np.float64)
    short_net_bps = np.full(m, np.nan, dtype=np.float64)
    short_mfe_bps = np.full(m, np.nan, dtype=np.float64)
    short_mae_bps = np.full(m, np.nan, dtype=np.float64)

    for k in range(m):
        target_in = decision_ts[k] + latency_ms
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            if trade_ts[mid] < target_in:
                lo = mid + 1
            else:
                hi = mid
        e_idx = lo
        if e_idx >= n:
            continue

        t_in = trade_ts[e_idx]
        p_in = trade_price[e_idx]
        if p_in <= 0.0:
            continue
        entry_ts_out[k] = t_in
        entry_price_out[k] = p_in

        t_vert = t_in + max_hold_ms_arr[k]
        if t_vert > trade_ts[n - 1]:
            continue

        tp_bps = tp_bps_arr[k]
        sl_bps = sl_bps_arr[k]
        l_tp_p = p_in * (1.0 + tp_bps / 10000.0)
        l_sl_p = p_in * (1.0 - sl_bps / 10000.0)
        s_tp_p = p_in * (1.0 - tp_bps / 10000.0)
        s_sl_p = p_in * (1.0 + sl_bps / 10000.0)

        l_done = False
        s_done = False
        l_mfe = 0.0
        l_mae = 0.0
        s_mfe = 0.0
        s_mae = 0.0

        j = e_idx + 1
        while j < n and trade_ts[j] <= t_vert:
            pj = trade_price[j]
            tj = trade_ts[j]
            ret_l = (pj - p_in) / p_in * 10000.0
            ret_s = -ret_l

            if not l_done:
                if ret_l > l_mfe:
                    l_mfe = ret_l
                if ret_l < l_mae:
                    l_mae = ret_l
                if pj <= l_sl_p or pj >= l_tp_p:
                    # Conservative tie-break: check same-ms ticks for SL
                    hit_sl = pj <= l_sl_p
                    if not hit_sl:
                        u = j + 1
                        while u < n and trade_ts[u] == tj:
                            if trade_price[u] <= l_sl_p:
                                hit_sl = True
                                break
                            u += 1
                    hold_ms = float(tj - t_in)
                    cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
                    gr = min(ret_l, -sl_bps) if hit_sl else ret_l
                    long_bar[k] = np.int8(-1 if hit_sl else 1)
                    long_exit_ts[k] = tj
                    long_gross_bps[k] = gr
                    long_net_bps[k] = gr - cost
                    l_done = True

            if not s_done:
                if ret_s > s_mfe:
                    s_mfe = ret_s
                if ret_s < s_mae:
                    s_mae = ret_s
                if pj >= s_sl_p or pj <= s_tp_p:
                    hit_sl = pj >= s_sl_p
                    if not hit_sl:
                        u = j + 1
                        while u < n and trade_ts[u] == tj:
                            if trade_price[u] >= s_sl_p:
                                hit_sl = True
                                break
                            u += 1
                    hold_ms = float(tj - t_in)
                    cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
                    gr = min(ret_s, -sl_bps) if hit_sl else ret_s
                    short_bar[k] = np.int8(-1 if hit_sl else 1)
                    short_exit_ts[k] = tj
                    short_gross_bps[k] = gr
                    short_net_bps[k] = gr - cost
                    s_done = True

            if l_done and s_done:
                break
            j += 1

        if not l_done:
            t_req = t_vert + latency_ms
            lo2, hi2 = j, n
            while lo2 < hi2:
                mid = (lo2 + hi2) // 2
                if trade_ts[mid] < t_req:
                    lo2 = mid + 1
                else:
                    hi2 = mid
            x_idx = lo2 if lo2 < n else n - 1
            px = trade_price[x_idx]
            tx = trade_ts[x_idx]
            hold_ms = float(tx - t_in)
            cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
            gr = (px - p_in) / p_in * 10000.0
            long_bar[k] = np.int8(0)
            long_exit_ts[k] = tx
            long_gross_bps[k] = gr
            long_net_bps[k] = gr - cost

        if not s_done:
            t_req = t_vert + latency_ms
            lo2, hi2 = j, n
            while lo2 < hi2:
                mid = (lo2 + hi2) // 2
                if trade_ts[mid] < t_req:
                    lo2 = mid + 1
                else:
                    hi2 = mid
            x_idx = lo2 if lo2 < n else n - 1
            px = trade_price[x_idx]
            tx = trade_ts[x_idx]
            hold_ms = float(tx - t_in)
            cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
            gr = (p_in - px) / p_in * 10000.0
            short_bar[k] = np.int8(0)
            short_exit_ts[k] = tx
            short_gross_bps[k] = gr
            short_net_bps[k] = gr - cost

        long_mfe_bps[k] = l_mfe
        long_mae_bps[k] = l_mae
        short_mfe_bps[k] = s_mfe
        short_mae_bps[k] = s_mae

    return (
        entry_ts_out, entry_price_out,
        long_bar, long_exit_ts, long_gross_bps, long_net_bps, long_mfe_bps, long_mae_bps,
        short_bar, short_exit_ts, short_gross_bps, short_net_bps, short_mfe_bps, short_mae_bps,
    )


def compute_regime_adaptive_barriers(
    df: pl.DataFrame,
    horizons_cfg: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal per-row (tp_bps, sl_bps, max_hold_ms) based on `regime_v2` and causal vol."""
    n = df.height
    regimes = df["regime_v2"].to_list()
    tp_arr = np.full(n, 35.0, dtype=np.float64)
    sl_arr = np.full(n, 25.0, dtype=np.float64)
    hold_ms_arr = np.full(n, 900_000, dtype=np.int64)

    vol_cache: dict[str, np.ndarray] = {}
    for reg_name, hc in horizons_cfg.items():
        vcol = hc.get("vol_col", "realized_vol_bps_300s")
        if vcol not in vol_cache:
            if vcol in df.columns:
                vol_cache[vcol] = np.nan_to_num(df[vcol].to_numpy().astype(np.float64), nan=0.0)
            else:
                vol_cache[vcol] = np.zeros(n, dtype=np.float64)

    for i, reg in enumerate(regimes):
        hc = horizons_cfg.get(reg) or horizons_cfg.get("UPTREND") or {}
        vcol = hc.get("vol_col", "realized_vol_bps_300s")
        vol = vol_cache.get(vcol, np.zeros(n))[i]
        tp = max(float(hc.get("min_tp_bps", 35.0)), float(hc.get("tp_vol_mult", 2.2)) * vol)
        sl = max(float(hc.get("min_sl_bps", 25.0)), float(hc.get("sl_vol_mult", 1.5)) * vol)
        # Cap extreme spikes at 300 bps so labels remain well-behaved
        tp_arr[i] = min(tp, 300.0)
        sl_arr[i] = min(sl, 180.0)
        hold_ms_arr[i] = int(hc.get("max_holding_seconds", 900)) * 1000

    return tp_arr, sl_arr, hold_ms_arr


def generate_dual_cost_adaptive_labels(
    trades: TradeArrays,
    features_df: pl.DataFrame,
    horizons_cfg: dict[str, dict[str, Any]],
    cost_baseline: ExecutionCostModel,
    cost_vip: ExecutionCostModel,
) -> pl.DataFrame:
    """Attach regime-adaptive Triple Barrier labels for BOTH baseline (12bps) and VIP (4bps) cost profiles."""
    dec_ts = np.ascontiguousarray(features_df["timestamp"].to_numpy(), dtype=np.int64)
    tp_arr, sl_arr, hold_ms_arr = compute_regime_adaptive_barriers(features_df, horizons_cfg)

    (
        entry_ts, entry_p,
        lb, lx, lgr, lnet_12, lmfe, lmae,
        sb, sx, sgr, snet_12, smfe, smae,
    ) = _adaptive_triple_barrier_numba(
        trades.timestamp,
        trades.price,
        dec_ts,
        tp_arr,
        sl_arr,
        hold_ms_arr,
        int(cost_baseline.latency_ms),
        float(cost_baseline.round_trip_fee_bps),
        float(cost_baseline.round_trip_slippage_bps),
        float(cost_baseline.funding_rate_8h_bps),
    )

    # Also compute exact VIP (4bps, 50ms latency) labels on the exact same decision points
    (
        _, _,
        _, _, _, lnet_4, _, _,
        _, _, _, snet_4, _, _,
    ) = _adaptive_triple_barrier_numba(
        trades.timestamp,
        trades.price,
        dec_ts,
        tp_arr,
        sl_arr,
        hold_ms_arr,
        int(cost_vip.latency_ms),
        float(cost_vip.round_trip_fee_bps),
        float(cost_vip.round_trip_slippage_bps),
        float(cost_vip.funding_rate_8h_bps),
    )

    label_end_ts = np.maximum(lx, sx)

    # Fixed-horizon forward gross returns (10s, 60s, 180s, 300s, 900s, 1800s) for Page 3 Regime x Horizon Heatmap
    fwd_cols: dict[str, np.ndarray] = {}
    for h_s in (10, 60, 180, 300, 900, 1800):
        t_tgt = dec_ts + int(cost_baseline.latency_ms) + h_s * 1000
        x_idx = trades.first_trade_idx_at_or_after(t_tgt)
        valid = (x_idx < trades.n_trades) & (~np.isnan(entry_p)) & (entry_p > 0)
        safe_x = np.clip(x_idx, 0, max(trades.n_trades - 1, 0))
        px = np.where(valid, trades.price[safe_x], np.nan)
        fwd_cols[f"fwd_gross_ret_{h_s}s_bps"] = np.where(valid, (px - entry_p) / entry_p * 10000.0, np.nan)

    out_cols: dict[str, Any] = {
        "timestamp": dec_ts,
        "entry_time": entry_ts,
        "entry_price": entry_p,
        "adaptive_tp_bps": tp_arr,
        "adaptive_sl_bps": sl_arr,
        "adaptive_max_hold_s": (hold_ms_arr // 1000).astype(np.int64),
        "long_barrier": lb.astype(np.int64),
        "long_exit_time": lx,
        "long_gross_return_bps": lgr,
        "long_net_return_bps": lnet_12,
        "long_net_return_vip_bps": lnet_4,
        "long_mfe_bps": lmfe,
        "long_mae_bps": lmae,
        "short_barrier": sb.astype(np.int64),
        "short_exit_time": sx,
        "short_gross_return_bps": sgr,
        "short_net_return_bps": snet_12,
        "short_net_return_vip_bps": snet_4,
        "short_mfe_bps": smfe,
        "short_mae_bps": smae,
        "label_end_time": label_end_ts,
    }
    out_cols.update(fwd_cols)
    return pl.DataFrame(out_cols)


def build_regime_horizon_heatmap(
    dataset_df: pl.DataFrame,
    cost_baseline_bps: float = 12.0,
    cost_vip_bps: float = 4.0,
) -> list[dict[str, Any]]:
    """Build Regime x Holding Horizon x Cost Profile opportunity matrix for Page 3 Heatmap."""
    horizons = [10, 60, 180, 300, 900, 1800]
    regimes = ["EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE"]
    rows: list[dict[str, Any]] = []
    for reg in regimes:
        sub = dataset_df.filter(pl.col("regime_v2") == reg)
        n_reg = sub.height
        for h_s in horizons:
            col = f"fwd_gross_ret_{h_s}s_bps"
            if col not in sub.columns or n_reg == 0:
                continue
            gr = sub[col].drop_nulls().drop_nans().to_numpy()
            if len(gr) == 0:
                continue
            abs_gr = np.abs(gr)
            rows.append(
                {
                    "regime": reg,
                    "holding_seconds": h_s,
                    "sample_count": int(len(gr)),
                    "median_abs_move_bps": round(float(np.median(abs_gr)), 2),
                    "p90_abs_move_bps": round(float(np.percentile(abs_gr, 90)), 2),
                    "pct_clear_0bps": round(float(np.mean(abs_gr > 0.0) * 100.0), 2),
                    "pct_clear_4bps": round(float(np.mean(abs_gr > cost_vip_bps) * 100.0), 2),
                    "pct_clear_12bps": round(float(np.mean(abs_gr > cost_baseline_bps) * 100.0), 2),
                    "pct_clear_16bps": round(float(np.mean(abs_gr > 16.0) * 100.0), 2),
                    "mean_signed_gross_bps": round(float(np.mean(gr)), 3),
                }
            )
    return rows
