from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numba import njit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

from src.oracle_engine.oracle import ExecutionCostModel
from src.trade_engine.timeline import TradeArrays


@njit(cache=True)
def _triple_barrier_numba(
    trade_ts: np.ndarray,
    trade_price: np.ndarray,
    decision_ts: np.ndarray,
    latency_ms: int,
    tp_bps: float,
    sl_bps: float,
    max_hold_ms: int,
    rt_fee_bps: float,
    rt_slip_bps: float,
    funding_8h_bps: float,
):
    """Exact tick-level Triple Barrier labeling for BOTH LONG and SHORT independently.

    Rules:
    - Entry fill is the first trade at or after `decision_ts + latency_ms`.
    - Barriers are checked strictly on subsequent ticks `j > entry_idx` within `max_hold_ms`.
    - Costs (fee + slippage + prorated funding) are deducted from realized gross return.
    - If both TP and SL are somehow breached within the exact same millisecond (ambiguous order),
      mark as conservative SL (-1) and flag `ambiguous = True`.
    """
    m = len(decision_ts)
    n = len(trade_ts)

    entry_ts_out = np.full(m, -1, dtype=np.int64)
    entry_price_out = np.full(m, np.nan, dtype=np.float64)

    # Outcomes: +1 = TP profit, -1 = SL loss, 0 = vertical time barrier (check net_return_bps)
    long_barrier = np.zeros(m, dtype=np.int8)
    long_exit_ts = np.full(m, -1, dtype=np.int64)
    long_net_bps = np.full(m, np.nan, dtype=np.float64)
    long_mfe_bps = np.full(m, np.nan, dtype=np.float64)
    long_mae_bps = np.full(m, np.nan, dtype=np.float64)
    long_ambig = np.zeros(m, dtype=np.bool_)

    short_barrier = np.zeros(m, dtype=np.int8)
    short_exit_ts = np.full(m, -1, dtype=np.int64)
    short_net_bps = np.full(m, np.nan, dtype=np.float64)
    short_mfe_bps = np.full(m, np.nan, dtype=np.float64)
    short_mae_bps = np.full(m, np.nan, dtype=np.float64)
    short_ambig = np.zeros(m, dtype=np.bool_)

    # Gross barriers adjusted so that hitting TP achieves >= tp_bps gross and SL <= -sl_bps gross
    for k in range(m):
        target_in = decision_ts[k] + latency_ms
        # Binary search for first trade >= target_in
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

        t_vert = t_in + max_hold_ms
        if t_vert > trade_ts[n - 1]:
            # Incomplete horizon near end of file -> leave NaN (do not truncate silently)
            continue

        # Gross thresholds in price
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
        last_p = p_in
        last_t = t_in

        j = e_idx + 1
        while j < n and trade_ts[j] <= t_vert:
            pj = trade_price[j]
            tj = trade_ts[j]
            last_p = pj
            last_t = tj
            ret_l = (pj - p_in) / p_in * 10000.0
            ret_s = -ret_l

            if not l_done:
                if ret_l > l_mfe:
                    l_mfe = ret_l
                if ret_l < l_mae:
                    l_mae = ret_l
                hit_tp = pj >= l_tp_p
                hit_sl = pj <= l_sl_p
                if hit_tp or hit_sl:
                    # Check same-ms ticks for conservative ambiguity detection
                    if hit_tp and not hit_sl:
                        u = j + 1
                        while u < n and trade_ts[u] == tj:
                            if trade_price[u] <= l_sl_p:
                                hit_sl = True
                                break
                            u += 1
                    hold_ms = float(tj - t_in)
                    cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
                    if hit_sl:
                        long_barrier[k] = np.int8(-1)
                        long_ambig[k] = hit_tp
                        long_exit_ts[k] = tj
                        long_net_bps[k] = (min(ret_l, -sl_bps) if hit_tp else ret_l) - cost
                    else:
                        long_barrier[k] = np.int8(1)
                        long_exit_ts[k] = tj
                        long_net_bps[k] = ret_l - cost
                    l_done = True

            if not s_done:
                if ret_s > s_mfe:
                    s_mfe = ret_s
                if ret_s < s_mae:
                    s_mae = ret_s
                hit_tp = pj <= s_tp_p
                hit_sl = pj >= s_sl_p
                if hit_tp or hit_sl:
                    if hit_tp and not hit_sl:
                        u = j + 1
                        while u < n and trade_ts[u] == tj:
                            if trade_price[u] >= s_sl_p:
                                hit_sl = True
                                break
                            u += 1
                    hold_ms = float(tj - t_in)
                    cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
                    if hit_sl:
                        short_barrier[k] = np.int8(-1)
                        short_ambig[k] = hit_tp
                        short_exit_ts[k] = tj
                        short_net_bps[k] = (min(ret_s, -sl_bps) if hit_tp else ret_s) - cost
                    else:
                        short_barrier[k] = np.int8(1)
                        short_exit_ts[k] = tj
                        short_net_bps[k] = ret_s - cost
                    s_done = True

            if l_done and s_done:
                break
            j += 1

        # Vertical time barrier for whichever side did not trigger TP/SL
        if not l_done:
            # Apply exit latency on vertical exit decision
            t_exit_req = t_vert + latency_ms
            lo2 = j
            hi2 = n
            while lo2 < hi2:
                mid = (lo2 + hi2) // 2
                if trade_ts[mid] < t_exit_req:
                    lo2 = mid + 1
                else:
                    hi2 = mid
            x_idx = lo2 if lo2 < n else n - 1
            px = trade_price[x_idx]
            tx = trade_ts[x_idx]
            hold_ms = float(tx - t_in)
            cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
            long_barrier[k] = np.int8(0)
            long_exit_ts[k] = tx
            long_net_bps[k] = (px - p_in) / p_in * 10000.0 - cost

        if not s_done:
            t_exit_req = t_vert + latency_ms
            lo2 = j
            hi2 = n
            while lo2 < hi2:
                mid = (lo2 + hi2) // 2
                if trade_ts[mid] < t_exit_req:
                    lo2 = mid + 1
                else:
                    hi2 = mid
            x_idx = lo2 if lo2 < n else n - 1
            px = trade_price[x_idx]
            tx = trade_ts[x_idx]
            hold_ms = float(tx - t_in)
            cost = rt_fee_bps + rt_slip_bps + funding_8h_bps * (hold_ms / 28_800_000.0)
            short_barrier[k] = np.int8(0)
            short_exit_ts[k] = tx
            short_net_bps[k] = (p_in - px) / p_in * 10000.0 - cost

        long_mfe_bps[k] = l_mfe
        long_mae_bps[k] = l_mae
        short_mfe_bps[k] = s_mfe
        short_mae_bps[k] = s_mae

    return (
        entry_ts_out, entry_price_out,
        long_barrier, long_exit_ts, long_net_bps, long_mfe_bps, long_mae_bps, long_ambig,
        short_barrier, short_exit_ts, short_net_bps, short_mfe_bps, short_mae_bps, short_ambig,
    )


def compute_overlap_uniqueness_weights(entry_ts: np.ndarray, exit_ts: np.ndarray) -> np.ndarray:
    """Compute López de Prado style average uniqueness weights for overlapping label intervals.

    If `c` labels overlap at a given moment, each gets weight ~ `1/c`, preventing overlapping
    windows from being over-counted as independent observations.
    """
    n = len(entry_ts)
    if n == 0:
        return np.array([], dtype=np.float64)
    # Sweep-line concurrency count at each interval's entry/exit span
    weights = np.ones(n, dtype=np.float64)
    valid = (entry_ts > 0) & (exit_ts >= entry_ts)
    idx_valid = np.where(valid)[0]
    if len(idx_valid) == 0:
        return weights

    starts = entry_ts[idx_valid]
    ends = exit_ts[idx_valid]
    # Because starts are sorted, number of overlapping intervals with i can be found via searchsorted!
    # An interval j overlaps i iff starts[j] <= ends[i] and ends[j] >= starts[i].
    # Fast exact approximation: count concurrent intervals at midpoint and endpoints
    # Using prefix concurrency via sorted start/end events
    events_t = np.concatenate([starts, ends + 1])
    events_d = np.concatenate([np.ones(len(starts), dtype=np.int64), -np.ones(len(ends), dtype=np.int64)])
    order = np.argsort(events_t, kind="mergesort")
    ev_t = events_t[order]
    ev_c = np.cumsum(events_d[order])

    mid_t = (starts + ends) // 2
    pos = np.clip(np.searchsorted(ev_t, mid_t, side="right") - 1, 0, len(ev_c) - 1)
    conc = np.maximum(ev_c[pos], 1)
    weights[idx_valid] = 1.0 / conc.astype(np.float64)
    # Normalize mean weight to 1.0 over valid samples
    mean_w = float(np.mean(weights[idx_valid]))
    if mean_w > 0:
        weights[idx_valid] /= mean_w
    return weights


def generate_triple_barrier_labels(
    trades: TradeArrays,
    decision_ts_ms: np.ndarray,
    cost_model: ExecutionCostModel,
    take_profit_bps: float = 20.0,
    stop_loss_bps: float = 15.0,
    max_holding_seconds: int = 60,
) -> pl.DataFrame:
    """Generate full-timeline Triple Barrier labels for LONG and SHORT independently."""
    dec_ts = np.ascontiguousarray(decision_ts_ms, dtype=np.int64)
    (
        entry_ts, entry_price,
        l_bar, l_exit, l_net, l_mfe, l_mae, l_ambig,
        s_bar, s_exit, s_net, s_mfe, s_mae, s_ambig,
    ) = _triple_barrier_numba(
        trades.timestamp,
        trades.price,
        dec_ts,
        int(cost_model.latency_ms),
        float(take_profit_bps),
        float(stop_loss_bps),
        int(max_holding_seconds * 1000),
        float(cost_model.round_trip_fee_bps),
        float(cost_model.round_trip_slippage_bps),
        float(cost_model.funding_rate_8h_bps),
    )

    # Independent binary labels (NOT mutually exclusive!)
    long_label = np.where(np.isnan(l_net), "INVALID", np.where(l_net > 0.0, "LONG_PROFIT", "LONG_LOSS"))
    short_label = np.where(np.isnan(s_net), "INVALID", np.where(s_net > 0.0, "SHORT_PROFIT", "SHORT_LOSS"))

    # Summary sample_class (preserving NO_TRADE when neither side clears costs)
    sample_class = np.full(len(dec_ts), "NO_TRADE", dtype=object)
    for i in range(len(dec_ts)):
        if np.isnan(l_net[i]) or np.isnan(s_net[i]):
            sample_class[i] = "INVALID"
        elif l_net[i] > 0.0 and l_net[i] >= s_net[i]:
            sample_class[i] = "LONG_PROFIT"
        elif s_net[i] > 0.0 and s_net[i] > l_net[i]:
            sample_class[i] = "SHORT_PROFIT"
        elif l_bar[i] == -1 and s_bar[i] != -1:
            sample_class[i] = "LONG_LOSS"
        elif s_bar[i] == -1 and l_bar[i] != -1:
            sample_class[i] = "SHORT_LOSS"
        else:
            sample_class[i] = "NO_TRADE"

    # Max label exit time across both sides (used for Purged Split to prevent any boundary leak!)
    max_exit_ts = np.maximum(l_exit, s_exit)
    sample_weight = compute_overlap_uniqueness_weights(entry_ts, max_exit_ts)

    return pl.DataFrame(
        {
            "timestamp": dec_ts,
            "entry_time": entry_ts,
            "entry_price": entry_price,
            "long_barrier": l_bar.astype(np.int64),
            "long_exit_time": l_exit,
            "long_net_return_bps": l_net,
            "long_mfe_bps": l_mfe,
            "long_mae_bps": l_mae,
            "long_ambiguous": l_ambig,
            "long_label": long_label,
            "short_barrier": s_bar.astype(np.int64),
            "short_exit_time": s_exit,
            "short_net_return_bps": s_net,
            "short_mfe_bps": s_mfe,
            "short_mae_bps": s_mae,
            "short_ambiguous": s_ambig,
            "short_label": short_label,
            "label_end_time": max_exit_ts,
            "sample_class": sample_class,
            "sample_weight": sample_weight,
        }
    )


def mine_hard_negatives(
    dataset_df: pl.DataFrame,
    feature_cols: list[str],
    side: str = "LONG",
    k_neighbors: int = 5,
    max_fit_rows: int = 5000,
) -> dict[str, Any]:
    """Find loss samples that look nearly identical to winning samples in pre-entry feature space,
    and identify which features most sharply separate winners from their nearest hard negatives.

    IMPORTANT: Run strictly on training-split data during modeling to prevent test-set leakage.
    """
    ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
    df_valid = dataset_df.filter(pl.col(ret_col).is_not_nan() & pl.col(ret_col).is_not_null())
    if df_valid.height < 20 or not feature_cols:
        return {"side": side, "hard_negative_indices": [], "feature_separators": []}

    # Keep only finite-variance numeric columns
    use_cols = []
    X_list = []
    for c in feature_cols:
        arr = np.nan_to_num(df_valid[c].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(arr) > 1e-12:
            use_cols.append(c)
            X_list.append(arr)
    if not use_cols:
        return {"side": side, "hard_negative_indices": [], "feature_separators": []}

    X = np.column_stack(X_list)
    rets = df_valid[ret_col].to_numpy()
    ts_arr = df_valid["timestamp"].to_numpy()

    win_idx = np.where(rets > 0.0)[0]
    loss_idx = np.where(rets <= 0.0)[0]
    if len(win_idx) < 5 or len(loss_idx) < k_neighbors + 1:
        return {"side": side, "hard_negative_indices": [], "feature_separators": []}

    scaler = RobustScaler()
    X_scaled = np.clip(scaler.fit_transform(X), -10.0, 10.0)

    # Fit kNN on loss samples, query with winning samples
    loss_sub = loss_idx[:max_fit_rows] if len(loss_idx) > max_fit_rows else loss_idx
    win_sub = win_idx[:max_fit_rows] if len(win_idx) > max_fit_rows else win_idx

    nn = NearestNeighbors(n_neighbors=min(k_neighbors, len(loss_sub)), metric="euclidean")
    nn.fit(X_scaled[loss_sub])
    dists, neigh_local = nn.kneighbors(X_scaled[win_sub])

    hard_neg_global = np.unique(loss_sub[neigh_local.ravel()])
    hard_neg_ts = ts_arr[hard_neg_global]

    # Compare standardized mean difference (Cohen's d) between winners and hard negatives
    X_win = X[win_sub]
    X_hn = X[hard_neg_global]
    separators: list[dict[str, Any]] = []
    for j, col in enumerate(use_cols):
        mw = float(np.mean(X_win[:, j]))
        mh = float(np.mean(X_hn[:, j]))
        sw = float(np.std(X_win[:, j]))
        sh = float(np.std(X_hn[:, j]))
        pooled = np.sqrt(0.5 * (sw * sw + sh * sh)) + 1e-12
        cohen_d = (mw - mh) / pooled
        separators.append(
            {
                "feature": col,
                "win_mean": round(mw, 6),
                "hard_neg_mean": round(mh, 6),
                "cohen_d": round(float(cohen_d), 4),
                "abs_cohen_d": round(abs(float(cohen_d)), 4),
            }
        )
    separators.sort(key=lambda r: -r["abs_cohen_d"])

    # Also build example pairs (winner vs closest hard negative)
    example_pairs: list[dict[str, Any]] = []
    for i in range(min(10, len(win_sub))):
        wi = int(win_sub[i])
        hi = int(loss_sub[neigh_local[i, 0]])
        example_pairs.append(
            {
                "win_timestamp": int(ts_arr[wi]),
                "win_net_return_bps": round(float(rets[wi]), 3),
                "hard_neg_timestamp": int(ts_arr[hi]),
                "hard_neg_net_return_bps": round(float(rets[hi]), 3),
                "feature_distance": round(float(dists[i, 0]), 4),
            }
        )

    return {
        "side": side,
        "win_count": int(len(win_idx)),
        "loss_count": int(len(loss_idx)),
        "hard_negative_count": int(len(hard_neg_global)),
        "hard_negative_timestamps": hard_neg_ts.tolist(),
        "top_feature_separators": separators[:20],
        "example_pairs": example_pairs,
    }
