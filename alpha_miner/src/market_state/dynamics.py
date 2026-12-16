from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numba import njit
from sklearn.cluster import KMeans

from src.feature_engine.features import CausalGridState

MARKET_STATES = [
    "BALANCED_QUIET",
    "BUY_INITIATION",
    "BUY_ACCELERATION",
    "BUY_ABSORPTION_PROXY",
    "BUY_EXHAUSTION_PROXY",
    "BREAKOUT_UP",
    "SELL_INITIATION",
    "SELL_ACCELERATION",
    "SELL_ABSORPTION_PROXY",
    "SELL_EXHAUSTION_PROXY",
    "BREAKOUT_DOWN",
    "FLOW_REVERSAL",
]


@njit(cache=True)
def dtw_distance_numba(seq_a: np.ndarray, seq_b: np.ndarray, band: int = 8) -> float:
    """Sakoe-Chiba banded Dynamic Time Warping distance between two 1D or 2D trajectories."""
    n = seq_a.shape[0]
    m = seq_b.shape[0]
    d = seq_a.shape[1]
    inf = 1e30
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    dp[0, 0] = 0.0
    w = max(band, abs(n - m))

    for i in range(1, n + 1):
        j_start = max(1, i - w)
        j_end = min(m, i + w)
        for j in range(j_start, j_end + 1):
            dist_sq = 0.0
            for k in range(d):
                diff = seq_a[i - 1, k] - seq_b[j - 1, k]
                dist_sq += diff * diff
            cost = np.sqrt(dist_sq)
            best_prev = dp[i - 1, j]
            if dp[i, j - 1] < best_prev:
                best_prev = dp[i, j - 1]
            if dp[i - 1, j - 1] < best_prev:
                best_prev = dp[i - 1, j - 1]
            dp[i, j] = cost + best_prev
    return dp[n, m] / float(max(n, m, 1))


def extract_pre_entry_dynamics(
    grid: CausalGridState,
    entry_ts_ms: int,
    lookback_seconds: int = 600,
    bucket_seconds: int = 10,
) -> pl.DataFrame:
    """Extract strictly causal pre-entry market dynamics over `(T - 600s, T]`
    partitioned into `lookback_seconds // bucket_seconds` equal sub-windows (60x10s, 20x30s, or 10x60s).
    """
    n_buckets = lookback_seconds // bucket_seconds
    bins_per_bucket = int((bucket_seconds * 1000) // grid.grid_ms)
    end_bin = int((entry_ts_ms - grid.t_origin) // grid.grid_ms)
    end_bin = min(max(end_bin, 0), grid.n_bins - 1)

    rows: list[dict[str, Any]] = []
    prev_b_vel = 0.0
    prev_s_vel = 0.0

    for k in range(n_buckets):
        # Bucket k=0 is oldest, k=n_buckets-1 ends at entry_ts_ms
        b_hi = end_bin - (n_buckets - 1 - k) * bins_per_bucket
        b_lo = b_hi - bins_per_bucket
        rel_sec_end = -(n_buckets - 1 - k) * bucket_seconds
        rel_sec_start = rel_sec_end - bucket_seconds

        if b_lo < 0 or b_hi <= 0:
            rows.append(
                {
                    "bucket_idx": k,
                    "rel_sec_start": rel_sec_start,
                    "rel_sec_end": rel_sec_end,
                    "end_timestamp": int(entry_ts_ms + rel_sec_end * 1000),
                    "price": float("nan"),
                    "price_return_bps": 0.0,
                    "buy_notional": 0.0,
                    "sell_notional": 0.0,
                    "net_flow": 0.0,
                    "buy_velocity": 0.0,
                    "sell_velocity": 0.0,
                    "buy_accel": 0.0,
                    "sell_accel": 0.0,
                    "imbalance": 0.0,
                    "cvd_delta": 0.0,
                    "price_impact_per_100k": 0.0,
                    "buy_persistence": 0.0,
                    "trades_per_sec": 0.0,
                    "large_trade_ratio": 0.0,
                    "state": "BALANCED_QUIET",
                }
            )
            continue

        sl = slice(b_lo + 1, b_hi + 1)
        b_arr = grid.buy_notional[sl]
        s_arr = grid.sell_notional[sl]
        b_not = float(np.sum(b_arr))
        s_not = float(np.sum(s_arr))
        tot = b_not + s_not
        net = b_not - s_not
        b_vel = b_not / bucket_seconds
        s_vel = s_not / bucket_seconds
        b_acc = (b_vel - prev_b_vel) / (abs(prev_b_vel) + 1.0) if k > 0 else 0.0
        s_acc = (s_vel - prev_s_vel) / (abs(prev_s_vel) + 1.0) if k > 0 else 0.0
        prev_b_vel = b_vel
        prev_s_vel = s_vel

        imb = net / (tot + 1e-9)
        cvd_d = float(grid.cvd[b_hi] - grid.cvd[b_lo])
        p0 = float(grid.close_price[b_lo])
        p1 = float(grid.close_price[b_hi])
        ret_bps = (p1 - p0) / p0 * 10000.0 if (not np.isnan(p0) and not np.isnan(p1) and p0 > 0) else 0.0
        impact = ret_bps / (abs(net) / 100000.0 + 0.5) * np.sign(net) if abs(net) > 1.0 else 0.0
        persist = float(np.mean((b_arr - s_arr) > 0)) if len(b_arr) > 0 else 0.0
        tps = float(np.sum(grid.trade_count[sl])) / bucket_seconds
        lrg_ratio = float(np.sum(grid.large_notional[sl])) / (tot + 1e-9)

        state = _classify_single_bucket_state(imb, ret_bps, b_acc, s_acc, impact)

        rows.append(
            {
                "bucket_idx": k,
                "rel_sec_start": rel_sec_start,
                "rel_sec_end": rel_sec_end,
                "end_timestamp": int(grid.bin_ts[b_hi]),
                "price": p1,
                "price_return_bps": round(ret_bps, 4),
                "buy_notional": round(b_not, 2),
                "sell_notional": round(s_not, 2),
                "net_flow": round(net, 2),
                "buy_velocity": round(b_vel, 2),
                "sell_velocity": round(s_vel, 2),
                "buy_accel": round(b_acc, 4),
                "sell_accel": round(s_acc, 4),
                "imbalance": round(imb, 4),
                "cvd_delta": round(cvd_d, 2),
                "price_impact_per_100k": round(impact, 4),
                "buy_persistence": round(persist, 4),
                "trades_per_sec": round(tps, 2),
                "large_trade_ratio": round(lrg_ratio, 4),
                "state": state,
            }
        )
    return pl.DataFrame(rows)


def _classify_single_bucket_state(
    imbalance: float,
    ret_bps: float,
    buy_accel: float,
    sell_accel: float,
    impact: float,
) -> str:
    if imbalance > 0.25:
        if ret_bps < 0.8 and abs(impact) < 0.5:
            return "BUY_ABSORPTION_PROXY"
        if buy_accel > 0.5 and ret_bps >= 2.0:
            return "BREAKOUT_UP"
        if buy_accel > 0.3:
            return "BUY_ACCELERATION"
        if sell_accel > 0.4 and buy_accel < -0.2:
            return "BUY_EXHAUSTION_PROXY"
        return "BUY_INITIATION"
    if imbalance < -0.25:
        if ret_bps > -0.8 and abs(impact) < 0.5:
            return "SELL_ABSORPTION_PROXY"
        if sell_accel > 0.5 and ret_bps <= -2.0:
            return "BREAKOUT_DOWN"
        if sell_accel > 0.3:
            return "SELL_ACCELERATION"
        if buy_accel > 0.4 and sell_accel < -0.2:
            return "SELL_EXHAUSTION_PROXY"
        return "SELL_INITIATION"
    if abs(buy_accel - sell_accel) > 0.8:
        return "FLOW_REVERSAL"
    return "BALANCED_QUIET"


def classify_market_regimes_series(features_df: pl.DataFrame) -> np.ndarray:
    """Assign an interpretable causal market regime label to every row of a feature DataFrame."""
    n = features_df.height
    imb60 = np.nan_to_num(features_df["imbalance_60s"].to_numpy(), nan=0.0)
    ret60 = np.nan_to_num(features_df["price_return_bps_60s"].to_numpy(), nan=0.0)
    b_acc = np.nan_to_num(features_df["buy_acceleration_30s"].to_numpy(), nan=0.0) if "buy_acceleration_30s" in features_df.columns else np.zeros(n)
    s_acc = np.nan_to_num(features_df["sell_acceleration_30s"].to_numpy(), nan=0.0) if "sell_acceleration_30s" in features_df.columns else np.zeros(n)
    b_abs = np.nan_to_num(features_df["buy_absorption_proxy"].to_numpy(), nan=0.0) if "buy_absorption_proxy" in features_df.columns else np.zeros(n)
    s_abs = np.nan_to_num(features_df["sell_absorption_proxy"].to_numpy(), nan=0.0) if "sell_absorption_proxy" in features_df.columns else np.zeros(n)
    b_exh = np.nan_to_num(features_df["buy_exhaustion_score"].to_numpy(), nan=0.0) if "buy_exhaustion_score" in features_df.columns else np.zeros(n)
    s_exh = np.nan_to_num(features_df["sell_exhaustion_score"].to_numpy(), nan=0.0) if "sell_exhaustion_score" in features_df.columns else np.zeros(n)
    rev = np.nan_to_num(features_df["momentum_reversal_score"].to_numpy(), nan=0.0) if "momentum_reversal_score" in features_df.columns else np.zeros(n)

    regimes = np.full(n, "BALANCED_QUIET", dtype=object)
    for i in range(n):
        if b_abs[i] > 0.35:
            regimes[i] = "BUY_ABSORPTION_PROXY"
        elif s_abs[i] > 0.35:
            regimes[i] = "SELL_ABSORPTION_PROXY"
        elif b_exh[i] > 0.15:
            regimes[i] = "BUY_EXHAUSTION_PROXY"
        elif s_exh[i] > 0.15:
            regimes[i] = "SELL_EXHAUSTION_PROXY"
        elif rev[i] > 0.35:
            regimes[i] = "FLOW_REVERSAL"
        elif imb60[i] > 0.25 and ret60[i] > 3.0:
            regimes[i] = "BREAKOUT_UP"
        elif imb60[i] < -0.25 and ret60[i] < -3.0:
            regimes[i] = "BREAKOUT_DOWN"
        elif imb60[i] > 0.2 and b_acc[i] > 0.25:
            regimes[i] = "BUY_ACCELERATION"
        elif imb60[i] < -0.2 and s_acc[i] > 0.25:
            regimes[i] = "SELL_ACCELERATION"
        elif imb60[i] > 0.15:
            regimes[i] = "BUY_INITIATION"
        elif imb60[i] < -0.15:
            regimes[i] = "SELL_INITIATION"
    return regimes


def compute_state_transition_matrix(regimes: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute empirical first-order Markov transition probabilities P(S_{t+1} | S_t)."""
    counts: dict[str, dict[str, int]] = {}
    for a, b in zip(regimes[:-1], regimes[1:]):
        sa, sb = str(a), str(b)
        if sa not in counts:
            counts[sa] = {}
        counts[sa][sb] = counts[sa].get(sb, 0) + 1

    probs: dict[str, dict[str, float]] = {}
    for sa, nxt in counts.items():
        tot = sum(nxt.values())
        probs[sa] = {sb: round(c / tot, 4) for sb, c in sorted(nxt.items(), key=lambda x: -x[1])}
    return probs


def cluster_pre_entry_trajectories(
    grid: CausalGridState,
    entry_timestamps_ms: np.ndarray,
    net_returns_bps: np.ndarray,
    lookback_seconds: int = 600,
    bucket_seconds: int = 30,
    n_clusters: int = 5,
    max_samples: int = 200,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Cluster pre-entry 10-minute market dynamics trajectories and evaluate DTW intra-cluster similarity."""
    m = len(entry_timestamps_ms)
    if m < max(n_clusters * 2, 6):
        return {"n_samples": m, "clusters": [], "dtw_mean_win_vs_loss": None}

    if m > max_samples:
        idx = np.linspace(0, m - 1, max_samples, dtype=np.int64)
    else:
        idx = np.arange(m, dtype=np.int64)

    trajs = []
    rets = []
    valid_ts = []
    for i in idx:
        df_dyn = extract_pre_entry_dynamics(
            grid, int(entry_timestamps_ms[i]), lookback_seconds=lookback_seconds, bucket_seconds=bucket_seconds
        )
        # 4 standardized dynamic channels: imbalance, price_return_bps, buy_accel, large_trade_ratio
        mat = np.column_stack(
            [
                np.nan_to_num(df_dyn["imbalance"].to_numpy(), nan=0.0),
                np.tanh(np.nan_to_num(df_dyn["price_return_bps"].to_numpy(), nan=0.0) / 10.0),
                np.tanh(np.nan_to_num(df_dyn["buy_accel"].to_numpy(), nan=0.0)),
                np.nan_to_num(df_dyn["large_trade_ratio"].to_numpy(), nan=0.0),
            ]
        )
        trajs.append(mat)
        rets.append(float(net_returns_bps[i]))
        valid_ts.append(int(entry_timestamps_ms[i]))

    traj_arr = np.asarray(trajs, dtype=np.float64)  # (S, T, 4)
    flat = traj_arr.reshape(len(traj_arr), -1)
    rets_arr = np.asarray(rets, dtype=np.float64)

    k_eff = min(n_clusters, max(2, len(traj_arr) // 4))
    km = KMeans(n_clusters=k_eff, random_state=random_seed, n_init=10)
    labels = km.fit_predict(flat)

    clusters_summary: list[dict[str, Any]] = []
    for c in range(k_eff):
        mask = labels == c
        c_rets = rets_arr[mask]
        c_trajs = traj_arr[mask]
        # Compute mean DTW distance to cluster medoid/centroid
        centroid_seq = km.cluster_centers_[c].reshape(traj_arr.shape[1], traj_arr.shape[2])
        dtw_dists = [float(dtw_distance_numba(c_trajs[j], centroid_seq, 4)) for j in range(len(c_trajs))]
        # Dominant final-bucket behavior
        mean_imb_early = float(np.mean(c_trajs[:, : len(centroid_seq) // 2, 0]))
        mean_imb_late = float(np.mean(c_trajs[:, len(centroid_seq) // 2 :, 0]))
        mean_ret_late = float(np.mean(c_trajs[:, -3:, 1]))
        clusters_summary.append(
            {
                "cluster_id": int(c),
                "sample_count": int(np.sum(mask)),
                "win_rate": round(float(np.mean(c_rets > 0)), 4),
                "mean_net_return_bps": round(float(np.mean(c_rets)), 4),
                "mean_dtw_to_centroid": round(float(np.mean(dtw_dists)), 4),
                "early_imbalance_mean": round(mean_imb_early, 4),
                "late_imbalance_mean": round(mean_imb_late, 4),
                "late_price_trend_tanh": round(mean_ret_late, 4),
            }
        )

    # Pairwise DTW comparison: win-win vs win-loss similarity (capped to first 30 of each)
    win_idx = np.where(rets_arr > 0)[0][:30]
    loss_idx = np.where(rets_arr <= 0)[0][:30]
    dtw_ww = []
    dtw_wl = []
    if len(win_idx) >= 3 and len(loss_idx) >= 3:
        for i_pos in range(len(win_idx)):
            for j_pos in range(i_pos + 1, len(win_idx)):
                dtw_ww.append(float(dtw_distance_numba(traj_arr[win_idx[i_pos]], traj_arr[win_idx[j_pos]], 4)))
            for l_pos in range(len(loss_idx)):
                dtw_wl.append(float(dtw_distance_numba(traj_arr[win_idx[i_pos]], traj_arr[loss_idx[l_pos]], 4)))

    return {
        "n_samples": len(traj_arr),
        "bucket_seconds": bucket_seconds,
        "clusters": clusters_summary,
        "dtw_win_win_mean": round(float(np.mean(dtw_ww)), 4) if dtw_ww else None,
        "dtw_win_loss_mean": round(float(np.mean(dtw_wl)), 4) if dtw_wl else None,
    }
