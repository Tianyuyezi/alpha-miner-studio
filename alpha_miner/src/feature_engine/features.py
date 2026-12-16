from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numba import njit

from src.trade_engine.timeline import TradeArrays


@dataclass
class CausalGridState:
    """Strictly causal 100ms binned market state.

    Bin `b` covers `(t_origin + (b - 1)*grid_ms, t_origin + b*grid_ms]`.
    Thus at grid timestamp `T = t_origin + b*grid_ms`, EVERY trade in bins `0..b`
    satisfies `trade.timestamp <= T`. Mutating any trade with `ts > T` leaves
    bins `0..b` bit-for-bit unchanged.
    """

    t_origin: int
    grid_ms: int
    n_bins: int
    bin_ts: np.ndarray              # int64, timestamp of bin end T_b
    buy_notional: np.ndarray        # float64 per bin
    sell_notional: np.ndarray       # float64 per bin
    buy_count: np.ndarray           # int64 per bin
    sell_count: np.ndarray          # int64 per bin
    trade_count: np.ndarray         # int64 per bin
    notional_sq: np.ndarray         # float64 sum(q^2) per bin for HHI
    large_notional: np.ndarray      # float64 causal >= P95 notional per bin
    xlarge_notional: np.ndarray     # float64 causal >= P99 notional per bin
    side_switches: np.ndarray       # int64 within-stream side flips ending in bin
    close_price: np.ndarray         # float64 forward-filled last trade price <= T_b
    log_ret_sq: np.ndarray          # float64 squared bin return for realized vol
    cvd: np.ndarray                 # float64 cumulative net buy notional up to bin b


@njit(cache=True)
def _compute_causal_large_thresholds_numba(
    trade_ts: np.ndarray,
    trade_quote: np.ndarray,
    t_origin: int,
    step_ms: int,
    lookback_ms: int,
    q_large: float,
    q_xlarge: float,
    n_steps: int,
):
    """Compute strictly past-only P95/P99 notional thresholds at coarse checkpoints (e.g. every 60s).

    At checkpoint time T_c, ONLY trades with `T_c - lookback_ms < ts <= T_c` are used.
    """
    thr_large = np.full(n_steps, np.inf, dtype=np.float64)
    thr_xlarge = np.full(n_steps, np.inf, dtype=np.float64)
    n = len(trade_ts)
    if n == 0:
        return thr_large, thr_xlarge

    lo = 0
    hi = 0
    for s in range(n_steps):
        t_c = t_origin + s * step_ms
        t_min = t_c - lookback_ms
        while hi < n and trade_ts[hi] <= t_c:
            hi += 1
        while lo < hi and trade_ts[lo] <= t_min:
            lo += 1
        cnt = hi - lo
        if cnt >= 20:
            # Subsample at most 4096 evenly-spaced past trades for fast causal quantile
            if cnt <= 4096:
                buf = trade_quote[lo:hi].copy()
            else:
                buf = np.empty(4096, dtype=np.float64)
                stride = cnt / 4096.0
                for k in range(4096):
                    buf[k] = trade_quote[lo + int(k * stride)]
            buf.sort()
            m = len(buf)
            idx_l = int(q_large * (m - 1))
            idx_x = int(q_xlarge * (m - 1))
            thr_large[s] = buf[idx_l]
            thr_xlarge[s] = buf[idx_x]
        elif s > 0:
            thr_large[s] = thr_large[s - 1]
            thr_xlarge[s] = thr_xlarge[s - 1]
    return thr_large, thr_xlarge


@njit(cache=True)
def _build_causal_grid_numba(
    trade_ts: np.ndarray,
    trade_price: np.ndarray,
    trade_quote: np.ndarray,
    trade_is_buy: np.ndarray,
    t_origin: int,
    grid_ms: int,
    n_bins: int,
    thr_step_ms: int,
    thr_large: np.ndarray,
    thr_xlarge: np.ndarray,
):
    buy_notional = np.zeros(n_bins, dtype=np.float64)
    sell_notional = np.zeros(n_bins, dtype=np.float64)
    buy_count = np.zeros(n_bins, dtype=np.int64)
    sell_count = np.zeros(n_bins, dtype=np.int64)
    trade_count = np.zeros(n_bins, dtype=np.int64)
    notional_sq = np.zeros(n_bins, dtype=np.float64)
    large_notional = np.zeros(n_bins, dtype=np.float64)
    xlarge_notional = np.zeros(n_bins, dtype=np.float64)
    side_switches = np.zeros(n_bins, dtype=np.int64)
    close_price = np.full(n_bins, np.nan, dtype=np.float64)

    n = len(trade_ts)
    n_thr = len(thr_large)
    for i in range(n):
        ts = trade_ts[i]
        diff = ts - t_origin
        if diff < 0:
            continue
        # Ceiling division so every trade in bin b has ts <= t_origin + b * grid_ms
        b = (diff + grid_ms - 1) // grid_ms if diff > 0 else 0
        if b >= n_bins:
            continue

        q = trade_quote[i]
        p = trade_price[i]
        is_b = trade_is_buy[i]

        trade_count[b] += 1
        notional_sq[b] += q * q
        close_price[b] = p

        if is_b:
            buy_notional[b] += q
            buy_count[b] += 1
        else:
            sell_notional[b] += q
            sell_count[b] += 1

        if i > 0 and trade_is_buy[i] != trade_is_buy[i - 1]:
            side_switches[b] += 1

        # Strictly causal prior checkpoint index (floor(diff / thr_step_ms))
        # Checkpoint s uses ONLY trades <= t_origin + s * thr_step_ms <= ts!
        s_idx = diff // thr_step_ms
        if s_idx >= n_thr:
            s_idx = n_thr - 1
        if q >= thr_large[s_idx]:
            large_notional[b] += q
        if q >= thr_xlarge[s_idx]:
            xlarge_notional[b] += q

    # Strictly causal forward fill of close_price and compute squared returns & CVD
    last_p = np.nan
    log_ret_sq = np.zeros(n_bins, dtype=np.float64)
    cvd = np.zeros(n_bins, dtype=np.float64)
    cum_cvd = 0.0
    for b in range(n_bins):
        if np.isnan(close_price[b]):
            close_price[b] = last_p
        else:
            if not np.isnan(last_p) and last_p > 0.0:
                r_bps = (close_price[b] - last_p) / last_p * 10000.0
                log_ret_sq[b] = r_bps * r_bps
            last_p = close_price[b]
        cum_cvd += buy_notional[b] - sell_notional[b]
        cvd[b] = cum_cvd

    return (
        buy_notional, sell_notional, buy_count, sell_count, trade_count,
        notional_sq, large_notional, xlarge_notional, side_switches,
        close_price, log_ret_sq, cvd,
    )


def build_causal_grid(
    trades: TradeArrays,
    grid_ms: int = 100,
    large_lookback_seconds: int = 3600,
    large_quantile: float = 0.95,
    xlarge_quantile: float = 0.99,
) -> CausalGridState:
    """Build the strictly causal 100ms base grid once per dataset."""
    t_origin = (trades.start_ts // grid_ms) * grid_ms
    n_bins = int((trades.end_ts - t_origin + grid_ms - 1) // grid_ms) + 2
    thr_step_ms = 60_000
    n_steps = int((trades.end_ts - t_origin) // thr_step_ms) + 2

    thr_large, thr_xlarge = _compute_causal_large_thresholds_numba(
        trades.timestamp,
        trades.quote_quantity,
        t_origin,
        thr_step_ms,
        int(large_lookback_seconds * 1000),
        float(large_quantile),
        float(xlarge_quantile),
        n_steps,
    )

    (
        buy_notional, sell_notional, buy_count, sell_count, trade_count,
        notional_sq, large_notional, xlarge_notional, side_switches,
        close_price, log_ret_sq, cvd,
    ) = _build_causal_grid_numba(
        trades.timestamp,
        trades.price,
        trades.quote_quantity,
        trades.is_buy,
        t_origin,
        grid_ms,
        n_bins,
        thr_step_ms,
        thr_large,
        thr_xlarge,
    )

    bin_ts = t_origin + np.arange(n_bins, dtype=np.int64) * grid_ms
    return CausalGridState(
        t_origin=t_origin,
        grid_ms=grid_ms,
        n_bins=n_bins,
        bin_ts=bin_ts,
        buy_notional=buy_notional,
        sell_notional=sell_notional,
        buy_count=buy_count,
        sell_count=sell_count,
        trade_count=trade_count,
        notional_sq=notional_sq,
        large_notional=large_notional,
        xlarge_notional=xlarge_notional,
        side_switches=side_switches,
        close_price=close_price,
        log_ret_sq=log_ret_sq,
        cvd=cvd,
    )


@njit(cache=True)
def _compute_window_features_numba(
    eval_bins: np.ndarray,
    w_bins: int,
    grid_ms: int,
    pf_buy_not: np.ndarray,
    pf_sell_not: np.ndarray,
    pf_trade_cnt: np.ndarray,
    pf_not_sq: np.ndarray,
    pf_large_not: np.ndarray,
    pf_xlarge_not: np.ndarray,
    pf_switches: np.ndarray,
    pf_ret_sq: np.ndarray,
    close_price: np.ndarray,
    cvd: np.ndarray,
    buy_not_raw: np.ndarray,
    sell_not_raw: np.ndarray,
    eps: float,
):
    """Compute all strictly causal features for one window W at every eval bin."""
    m = len(eval_bins)
    win_sec = (w_bins * grid_ms) / 1000.0
    sub_bins = max(w_bins // 10, 1)  # 10 equal causal sub-blocks inside window W
    sub_sec = (sub_bins * grid_ms) / 1000.0

    # Output matrix with 34 features for this window
    out = np.full((m, 34), np.nan, dtype=np.float64)

    for idx in range(m):
        b = eval_bins[idx]
        b0 = b - w_bins
        b_prev0 = b0 - w_bins
        if b < 0 or b0 < 0:
            continue

        # Prefix sums have length n_bins + 1; sum over (b0, b] = pf[b+1] - pf[b0+1]
        hi = b + 1
        lo = b0 + 1

        b_not = pf_buy_not[hi] - pf_buy_not[lo]
        s_not = pf_sell_not[hi] - pf_sell_not[lo]
        tot_not = b_not + s_not
        net_not = b_not - s_not
        t_cnt = pf_trade_cnt[hi] - pf_trade_cnt[lo]
        not_sq = pf_not_sq[hi] - pf_not_sq[lo]
        l_not = pf_large_not[hi] - pf_large_not[lo]
        xl_not = pf_xlarge_not[hi] - pf_xlarge_not[lo]
        sw_cnt = pf_switches[hi] - pf_switches[lo]
        r_sq = pf_ret_sq[hi] - pf_ret_sq[lo]

        buy_ratio = b_not / (tot_not + eps)
        sell_ratio = s_not / (tot_not + eps)
        imbalance = net_not / (tot_not + eps)
        buy_vel = b_not / win_sec
        sell_vel = s_not / win_sec
        tps = t_cnt / win_sec
        avg_not = tot_not / (t_cnt + eps) if t_cnt > 0 else 0.0
        large_ratio = l_not / (tot_not + eps)
        xlarge_ratio = xl_not / (tot_not + eps)
        hhi = not_sq / (tot_not * tot_not + eps) if tot_not > 0.0 else 0.0
        switch_rate = sw_cnt / max(t_cnt - 1.0, 1.0) if t_cnt > 1 else 0.0

        # Adjacent equal-length prior window (b_prev0, b0] for accelerations
        if b_prev0 >= 0:
            p_lo = b_prev0 + 1
            pb_not = pf_buy_not[lo] - pf_buy_not[p_lo]
            ps_not = pf_sell_not[lo] - pf_sell_not[p_lo]
            pt_cnt = pf_trade_cnt[lo] - pf_trade_cnt[p_lo]
            pb_vel = pb_not / win_sec
            ps_vel = ps_not / win_sec
            ptps = pt_cnt / win_sec
            buy_accel = (buy_vel - pb_vel) / (abs(pb_vel) + 1.0)
            sell_accel = (sell_vel - ps_vel) / (abs(ps_vel) + 1.0)
            freq_accel = (tps - ptps) / (abs(ptps) + 0.1)
            prev_cvd_chg = cvd[b0] - cvd[b_prev0]
            p_prev0 = close_price[b_prev0]
        else:
            buy_accel = 0.0
            sell_accel = 0.0
            freq_accel = 0.0
            prev_cvd_chg = 0.0
            p_prev0 = np.nan

        p_now = close_price[b]
        p_start = close_price[b0]
        if np.isnan(p_now) or np.isnan(p_start) or p_start <= 0.0:
            continue

        price_ret_bps = (p_now - p_start) / p_start * 10000.0
        price_mom = price_ret_bps / win_sec
        if not np.isnan(p_prev0) and p_prev0 > 0.0:
            prev_ret_bps = (p_start - p_prev0) / p_prev0 * 10000.0
            price_accel = (price_ret_bps - prev_ret_bps) / win_sec
        else:
            price_accel = 0.0

        realized_vol = np.sqrt(max(r_sq, 0.0))

        # CVD metrics inside (b0, b]
        cvd_chg = cvd[b] - cvd[b0]
        cvd_slope = cvd_chg / win_sec
        cvd_accel = (cvd_chg - prev_cvd_chg) / (abs(prev_cvd_chg) + 1.0)

        # Sub-block causal path analysis (up to 10 equal sub-blocks inside (b0, b]):
        # Persistence, peak velocity & decay, CVD peak/drawdown, robust price impact regression,
        # buy/sell push efficiency, impact decay, and flow-price correlation.
        n_sub = 10 if w_bins >= 10 else w_bins
        step = w_bins // n_sub
        if step < 1:
            step = 1

        buy_pos_cnt = 0
        sell_pos_cnt = 0
        peak_b_vel = 0.0
        peak_s_vel = 0.0
        last_b_vel = 0.0
        last_s_vel = 0.0
        cvd_rel_peak = 0.0
        cvd_rel_trough = 0.0

        # Accumulators for robust OLS slope of sub-block dp_bps on net_flow (in $100k units)
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        valid_sub = 0

        # First-half vs second-half impact for impact decay
        half_idx = n_sub // 2
        f_flow_abs = 0.0
        f_dp_abs = 0.0
        s_flow_abs = 0.0
        s_dp_abs = 0.0
        buy_eff_num = 0.0
        buy_eff_den = 0.0
        sell_eff_num = 0.0
        sell_eff_den = 0.0

        for k in range(n_sub):
            sb_lo = b0 + k * step
            sb_hi = b0 + (k + 1) * step if k < n_sub - 1 else b
            sb_sec = ((sb_hi - sb_lo) * grid_ms) / 1000.0
            if sb_sec <= 0.0:
                continue
            sb_b = pf_buy_not[sb_hi + 1] - pf_buy_not[sb_lo + 1]
            sb_s = pf_sell_not[sb_hi + 1] - pf_sell_not[sb_lo + 1]
            sb_net = sb_b - sb_s
            bv = sb_b / sb_sec
            sv = sb_s / sb_sec
            if sb_net > 0.0:
                buy_pos_cnt += 1
            elif sb_net < 0.0:
                sell_pos_cnt += 1
            if bv > peak_b_vel:
                peak_b_vel = bv
            if sv > peak_s_vel:
                peak_s_vel = sv
            last_b_vel = bv
            last_s_vel = sv

            rel_cvd = cvd[sb_hi] - cvd[b0]
            if rel_cvd > cvd_rel_peak:
                cvd_rel_peak = rel_cvd
            if rel_cvd < cvd_rel_trough:
                cvd_rel_trough = rel_cvd

            p1 = close_price[sb_lo]
            p2 = close_price[sb_hi]
            if not np.isnan(p1) and not np.isnan(p2) and p1 > 0.0:
                dp = (p2 - p1) / p1 * 10000.0
                x_m = sb_net / 100000.0  # per $100k signed flow
                sx += x_m
                sy += dp
                sxx += x_m * x_m
                syy += dp * dp
                sxy += x_m * dp
                valid_sub += 1

                if k < half_idx:
                    f_flow_abs += abs(x_m)
                    f_dp_abs += abs(dp)
                else:
                    s_flow_abs += abs(x_m)
                    s_dp_abs += abs(dp)

                if sb_b > 0.0 and sb_net > 0.0:
                    buy_eff_num += dp
                    buy_eff_den += sb_b / 100000.0
                if sb_s > 0.0 and sb_net < 0.0:
                    sell_eff_num += -dp
                    sell_eff_den += sb_s / 100000.0

        buy_persist = buy_pos_cnt / float(n_sub)
        sell_persist = sell_pos_cnt / float(n_sub)
        buy_peak_decay = (peak_b_vel - last_b_vel) / (peak_b_vel + 1.0)
        sell_peak_decay = (peak_s_vel - last_s_vel) / (peak_s_vel + 1.0)

        cvd_drawdown = (cvd_rel_peak - cvd_chg) / (abs(cvd_rel_peak) + tot_not * 0.05 + 1.0)
        # CVD reversal speed: drop from peak relative to total window flow
        cvd_rev_speed = (cvd_chg - cvd_rel_peak) / (tot_not + 1.0) if cvd_rel_peak > 0 else (cvd_chg - cvd_rel_trough) / (tot_not + 1.0)

        # Robust OLS impact (Ridge-stabilized denominator to prevent near-zero blowup)
        if valid_sub >= 3:
            mx = sx / valid_sub
            my = sy / valid_sub
            var_x = sxx / valid_sub - mx * mx
            var_y = syy / valid_sub - my * my
            cov_xy = sxy / valid_sub - mx * my
            # Ridge penalty 0.01 ($10k)^2 prevents instability when flow variance is tiny
            price_impact = cov_xy / (var_x + 0.01)
            denom_corr = np.sqrt(max(var_x, 0.0) * max(var_y, 0.0))
            flow_price_corr = cov_xy / (denom_corr + eps) if denom_corr > 1e-12 else 0.0
        else:
            price_impact = 0.0
            flow_price_corr = 0.0

        # Ridge-stabilized push efficiencies (bps per $100k aggressive buy/sell)
        buy_push_eff = buy_eff_num / (buy_eff_den + 0.25)
        sell_push_eff = sell_eff_num / (sell_eff_den + 0.25)

        imp_first = f_dp_abs / (f_flow_abs + 0.25)
        imp_second = s_dp_abs / (s_flow_abs + 0.25)
        impact_decay = (imp_first - imp_second) / (imp_first + 0.1)

        # CVD vs Price divergence: positive when CVD rises strongly while price stalls/drops
        norm_cvd = imbalance
        norm_price = np.tanh(price_ret_bps / max(realized_vol + 1.0, 1.0))
        cvd_price_div = norm_cvd - norm_price

        # Store 34 features in deterministic order
        out[idx, 0] = b_not
        out[idx, 1] = s_not
        out[idx, 2] = net_not
        out[idx, 3] = buy_ratio
        out[idx, 4] = sell_ratio
        out[idx, 5] = buy_vel
        out[idx, 6] = sell_vel
        out[idx, 7] = buy_accel
        out[idx, 8] = sell_accel
        out[idx, 9] = imbalance
        out[idx, 10] = buy_persist
        out[idx, 11] = sell_persist
        out[idx, 12] = peak_b_vel
        out[idx, 13] = peak_s_vel
        out[idx, 14] = buy_peak_decay
        out[idx, 15] = sell_peak_decay
        out[idx, 16] = cvd_chg
        out[idx, 17] = cvd_slope
        out[idx, 18] = cvd_accel
        out[idx, 19] = cvd_rel_peak
        out[idx, 20] = cvd_drawdown
        out[idx, 21] = cvd_price_div
        out[idx, 22] = cvd_rev_speed
        out[idx, 23] = price_ret_bps
        out[idx, 24] = price_mom
        out[idx, 25] = price_accel
        out[idx, 26] = realized_vol
        out[idx, 27] = price_impact
        out[idx, 28] = buy_push_eff
        out[idx, 29] = sell_push_eff
        out[idx, 30] = impact_decay
        out[idx, 31] = flow_price_corr
        out[idx, 32] = tps
        out[idx, 33] = freq_accel

    return out


@njit(cache=True)
def _compute_structure_extra_numba(
    eval_bins: np.ndarray,
    w_bins: int,
    pf_buy_not: np.ndarray,
    pf_sell_not: np.ndarray,
    pf_trade_cnt: np.ndarray,
    pf_not_sq: np.ndarray,
    pf_large_not: np.ndarray,
    pf_xlarge_not: np.ndarray,
    pf_switches: np.ndarray,
    eps: float,
):
    """Additional structure metrics per window (avg notional, large/xlarge ratio, HHI, switch rate)."""
    m = len(eval_bins)
    out = np.full((m, 5), np.nan, dtype=np.float64)
    for idx in range(m):
        b = eval_bins[idx]
        b0 = b - w_bins
        if b < 0 or b0 < 0:
            continue
        hi = b + 1
        lo = b0 + 1
        tot_not = (pf_buy_not[hi] - pf_buy_not[lo]) + (pf_sell_not[hi] - pf_sell_not[lo])
        t_cnt = pf_trade_cnt[hi] - pf_trade_cnt[lo]
        not_sq = pf_not_sq[hi] - pf_not_sq[lo]
        l_not = pf_large_not[hi] - pf_large_not[lo]
        xl_not = pf_xlarge_not[hi] - pf_xlarge_not[lo]
        sw_cnt = pf_switches[hi] - pf_switches[lo]

        out[idx, 0] = tot_not / (t_cnt + eps) if t_cnt > 0 else 0.0
        out[idx, 1] = l_not / (tot_not + eps)
        out[idx, 2] = xl_not / (tot_not + eps)
        out[idx, 3] = not_sq / (tot_not * tot_not + eps) if tot_not > 0.0 else 0.0
        out[idx, 4] = sw_cnt / max(t_cnt - 1.0, 1.0) if t_cnt > 1 else 0.0
    return out


@njit(cache=True)
def _compute_exact_trade_microstructure_numba(
    trade_ts: np.ndarray,
    trade_quote: np.ndarray,
    trade_is_buy: np.ndarray,
    eval_ts_ms: np.ndarray,
    window_ms: int,
):
    """Strictly causal exact tick-level structure features on (T - W, T]:
    median, P90, P95, P99 notional, max consec buy/sell counts & notionals, mean intertrade ms.
    """
    m = len(eval_ts_ms)
    n = len(trade_ts)
    out = np.full((m, 9), np.nan, dtype=np.float64)
    lo = 0
    hi = 0
    for k in range(m):
        t_now = eval_ts_ms[k]
        t_min = t_now - window_ms
        while hi < n and trade_ts[hi] <= t_now:
            hi += 1
        while lo < hi and trade_ts[lo] <= t_min:
            lo += 1
        cnt = hi - lo
        if cnt == 0:
            out[k, 0] = 0.0
            out[k, 1] = 0.0
            out[k, 2] = 0.0
            out[k, 3] = 0.0
            out[k, 4] = 0.0
            out[k, 5] = 0.0
            out[k, 6] = 0.0
            out[k, 7] = 0.0
            out[k, 8] = float(window_ms)
            continue

        # Consecutive streaks & intertrade intervals (exact over all trades in window)
        max_cb = 0
        max_cs = 0
        max_cb_not = 0.0
        max_cs_not = 0.0
        cur_cb = 0
        cur_cs = 0
        cur_cb_not = 0.0
        cur_cs_not = 0.0
        dt_sum = 0.0
        for i in range(lo, hi):
            q = trade_quote[i]
            if trade_is_buy[i]:
                cur_cb += 1
                cur_cb_not += q
                cur_cs = 0
                cur_cs_not = 0.0
                if cur_cb > max_cb:
                    max_cb = cur_cb
                if cur_cb_not > max_cb_not:
                    max_cb_not = cur_cb_not
            else:
                cur_cs += 1
                cur_cs_not += q
                cur_cb = 0
                cur_cb_not = 0.0
                if cur_cs > max_cs:
                    max_cs = cur_cs
                if cur_cs_not > max_cs_not:
                    max_cs_not = cur_cs_not
            if i > lo:
                dt_sum += float(trade_ts[i] - trade_ts[i - 1])

        mean_dt = dt_sum / float(cnt - 1) if cnt > 1 else float(window_ms)

        # Quantiles (subsample up to 512 evenly if window has huge trade count)
        if cnt <= 512:
            buf = trade_quote[lo:hi].copy()
        else:
            buf = np.empty(512, dtype=np.float64)
            stride = cnt / 512.0
            for j in range(512):
                buf[j] = trade_quote[lo + int(j * stride)]
        buf.sort()
        qlen = len(buf)
        out[k, 0] = buf[qlen // 2]
        out[k, 1] = buf[int(0.90 * (qlen - 1))]
        out[k, 2] = buf[int(0.95 * (qlen - 1))]
        out[k, 3] = buf[int(0.99 * (qlen - 1))]
        out[k, 4] = float(max_cb)
        out[k, 5] = float(max_cs)
        out[k, 6] = max_cb_not
        out[k, 7] = max_cs_not
        out[k, 8] = mean_dt

    return out


@njit(cache=True)
def _compute_causal_inferred_order_features_numba(
    io_end_time: np.ndarray,
    io_duration_ms: np.ndarray,
    io_notional: np.ndarray,
    io_impact_bps: np.ndarray,
    io_is_buy: np.ndarray,
    eval_ts_ms: np.ndarray,
    window_ms: int,
    gap_ms: int,
):
    """Strictly causal inferred-order features: only uses orders CLOSED by T (`end_time <= T - gap_ms`)."""
    m = len(eval_ts_ms)
    n = len(io_end_time)
    out = np.full((m, 6), np.nan, dtype=np.float64)
    lo = 0
    hi = 0
    for k in range(m):
        # An inferred order is causally confirmed closed only once gap_ms has elapsed after its end_time!
        t_closed_max = eval_ts_ms[k] - gap_ms
        t_min = eval_ts_ms[k] - window_ms
        while hi < n and io_end_time[hi] <= t_closed_max:
            hi += 1
        while lo < hi and io_end_time[lo] <= t_min:
            lo += 1
        cnt = hi - lo
        if cnt == 0:
            out[k, 0] = 0.0
            out[k, 1] = 0.0
            out[k, 2] = 0.0
            out[k, 3] = 0.0
            out[k, 4] = 0.0
            out[k, 5] = 0.0
            continue

        dur_s = 0.0
        not_s = 0.0
        not_max = 0.0
        imp_s = 0.0
        buy_not = 0.0
        sell_not = 0.0
        for i in range(lo, hi):
            dur_s += io_duration_ms[i]
            nv = io_notional[i]
            not_s += nv
            if nv > not_max:
                not_max = nv
            imp_s += abs(io_impact_bps[i])
            if io_is_buy[i]:
                buy_not += nv
            else:
                sell_not += nv

        out[k, 0] = float(cnt)
        out[k, 1] = dur_s / cnt
        out[k, 2] = not_s / cnt
        out[k, 3] = not_max
        out[k, 4] = imp_s / cnt
        out[k, 5] = (buy_not - sell_not) / (buy_not + sell_not + 1e-9)
    return out


WIN_BASE_NAMES = [
    "buy_notional",
    "sell_notional",
    "net_buy_notional",
    "buy_ratio",
    "sell_ratio",
    "buy_velocity",
    "sell_velocity",
    "buy_acceleration",
    "sell_acceleration",
    "imbalance",
    "buy_persistence",
    "sell_persistence",
    "buy_peak_velocity",
    "sell_peak_velocity",
    "buy_peak_decay",
    "sell_peak_decay",
    "cvd_change",
    "cvd_slope",
    "cvd_accel",
    "cvd_peak",
    "cvd_drawdown",
    "cvd_price_divergence",
    "cvd_reversal_speed",
    "price_return_bps",
    "price_momentum",
    "price_accel",
    "realized_vol_bps",
    "price_impact_per_100k",
    "buy_push_efficiency",
    "sell_push_efficiency",
    "price_impact_decay",
    "flow_price_corr",
    "trades_per_sec",
    "trade_freq_accel",
]

STRUCT_EXTRA_NAMES = [
    "avg_trade_notional",
    "large_trade_ratio",
    "xlarge_trade_ratio",
    "notional_hhi",
    "side_switch_rate",
]


def _win_tag(w_ms: int) -> str:
    if w_ms < 1000:
        return f"{w_ms}ms"
    return f"{w_ms // 1000}s"


def compute_causal_features(
    trades: TradeArrays,
    eval_ts_ms: np.ndarray,
    windows_ms: list[int] | None = None,
    inferred_orders_df: pl.DataFrame | None = None,
    inferred_gap_ms: int = 10,
    grid_ms: int = 100,
    large_lookback_seconds: int = 3600,
    grid_state: CausalGridState | None = None,
    eps: float = 1e-9,
) -> pl.DataFrame:
    """Compute the full strictly-causal multi-window microstructure feature table at `eval_ts_ms`.

    Guarantee: Feature values at timestamp `T` depend ONLY on trades with `timestamp <= T`
    and inferred orders confirmed closed (`end_time <= T - gap_ms`).
    """
    if windows_ms is None:
        windows_ms = [100, 500, 1000, 3000, 5000, 10000, 15000, 30000, 60000, 120000, 300000, 600000]

    eval_ts = np.ascontiguousarray(eval_ts_ms, dtype=np.int64)
    if grid_state is None:
        grid_state = build_causal_grid(
            trades,
            grid_ms=grid_ms,
            large_lookback_seconds=large_lookback_seconds,
        )

    # Map each eval timestamp T to the largest grid bin b with bin_ts[b] <= T (strictly causal!)
    eval_bins = ((eval_ts - grid_state.t_origin) // grid_state.grid_ms).astype(np.int64)
    eval_bins = np.clip(eval_bins, -1, grid_state.n_bins - 1)

    # Build prefix sums (length n_bins + 1)
    def pf(arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(arr) + 1, dtype=np.float64)
        out[0] = 0.0
        np.cumsum(arr.astype(np.float64), out=out[1:])
        return out

    pf_buy = pf(grid_state.buy_notional)
    pf_sell = pf(grid_state.sell_notional)
    pf_cnt = pf(grid_state.trade_count)
    pf_nsq = pf(grid_state.notional_sq)
    pf_lrg = pf(grid_state.large_notional)
    pf_xlrg = pf(grid_state.xlarge_notional)
    pf_sw = pf(grid_state.side_switches)
    pf_rsq = pf(grid_state.log_ret_sq)

    cols: dict[str, np.ndarray] = {
        "timestamp": eval_ts,
        "close_price": np.where(eval_bins >= 0, grid_state.close_price[np.maximum(eval_bins, 0)], np.nan),
    }

    # Compute window features across all configured horizons
    cvd_signs_for_consistency: list[np.ndarray] = []
    for w_ms in windows_ms:
        w_bins = max(int(w_ms // grid_state.grid_ms), 1)
        tag = _win_tag(w_ms)
        mat = _compute_window_features_numba(
            eval_bins,
            w_bins,
            grid_state.grid_ms,
            pf_buy,
            pf_sell,
            pf_cnt,
            pf_nsq,
            pf_lrg,
            pf_xlrg,
            pf_sw,
            pf_rsq,
            grid_state.close_price,
            grid_state.cvd,
            grid_state.buy_notional,
            grid_state.sell_notional,
            float(eps),
        )
        for j, name in enumerate(WIN_BASE_NAMES):
            cols[f"{name}_{tag}"] = mat[:, j]

        ext = _compute_structure_extra_numba(
            eval_bins,
            w_bins,
            pf_buy,
            pf_sell,
            pf_cnt,
            pf_nsq,
            pf_lrg,
            pf_xlrg,
            pf_sw,
            float(eps),
        )
        for j, name in enumerate(STRUCT_EXTRA_NAMES):
            cols[f"{name}_{tag}"] = ext[:, j]

        if w_ms in (5000, 15000, 60000, 300000):
            cvd_signs_for_consistency.append(np.sign(np.nan_to_num(mat[:, 16], nan=0.0)))

    # Multi-scale CVD directional consistency in [-1, 1]
    if cvd_signs_for_consistency:
        cols["cvd_multiscale_consistency"] = np.mean(np.vstack(cvd_signs_for_consistency), axis=0)

    # Exact tick-level structure features on key windows (10s, 60s)
    for w_ms in (10_000, 60_000):
        tag = _win_tag(w_ms)
        micro = _compute_exact_trade_microstructure_numba(
            trades.timestamp,
            trades.quote_quantity,
            trades.is_buy,
            eval_ts,
            w_ms,
        )
        cols[f"median_trade_notional_{tag}"] = micro[:, 0]
        cols[f"p90_trade_notional_{tag}"] = micro[:, 1]
        cols[f"p95_trade_notional_{tag}"] = micro[:, 2]
        cols[f"p99_trade_notional_{tag}"] = micro[:, 3]
        cols[f"max_consec_buy_count_{tag}"] = micro[:, 4]
        cols[f"max_consec_sell_count_{tag}"] = micro[:, 5]
        cols[f"max_consec_buy_notional_{tag}"] = micro[:, 6]
        cols[f"max_consec_sell_notional_{tag}"] = micro[:, 7]
        cols[f"mean_intertrade_ms_{tag}"] = micro[:, 8]

    # Causal inferred-order features (only closed clusters with end_time <= T - gap_ms)
    if inferred_orders_df is not None and inferred_orders_df.height > 0:
        io_end = np.ascontiguousarray(inferred_orders_df["end_time"].to_numpy(), dtype=np.int64)
        io_dur = np.ascontiguousarray(inferred_orders_df["duration_ms"].to_numpy(), dtype=np.float64)
        io_not = np.ascontiguousarray(inferred_orders_df["total_notional"].to_numpy(), dtype=np.float64)
        io_imp = np.ascontiguousarray(inferred_orders_df["price_impact_bps"].to_numpy(), dtype=np.float64)
        io_buy = np.ascontiguousarray((inferred_orders_df["side"] == "BUY").to_numpy(), dtype=np.bool_)
        for w_ms in (10_000, 60_000):
            tag = _win_tag(w_ms)
            io_mat = _compute_causal_inferred_order_features_numba(
                io_end, io_dur, io_not, io_imp, io_buy, eval_ts, w_ms, int(inferred_gap_ms)
            )
            cols[f"inferred_order_count_{tag}"] = io_mat[:, 0]
            cols[f"inferred_order_avg_duration_ms_{tag}"] = io_mat[:, 1]
            cols[f"inferred_order_avg_notional_{tag}"] = io_mat[:, 2]
            cols[f"inferred_order_max_notional_{tag}"] = io_mat[:, 3]
            cols[f"inferred_order_avg_impact_bps_{tag}"] = io_mat[:, 4]
            cols[f"inferred_order_imbalance_{tag}"] = io_mat[:, 5]

    # Section 7.6: Absorption, Exhaustion, Anomaly & Reversal INFERRED PROXIES
    # Explicitly named *_proxy / *_score to denote trade-tape inference (NOT confirmed L2 icebergs).
    if "imbalance_60s" in cols and "price_return_bps_60s" in cols:
        imb60 = np.nan_to_num(cols["imbalance_60s"], nan=0.0)
        imb10 = np.nan_to_num(cols.get("imbalance_10s", imb60), nan=0.0)
        imb5 = np.nan_to_num(cols.get("imbalance_5s", imb10), nan=0.0)
        ret60 = np.nan_to_num(cols["price_return_bps_60s"], nan=0.0)
        vol60 = np.maximum(np.nan_to_num(cols["realized_vol_bps_60s"], nan=1.0), 0.5)
        b_vel60 = np.nan_to_num(cols["buy_velocity_60s"], nan=0.0)
        s_vel60 = np.nan_to_num(cols["sell_velocity_60s"], nan=0.0)
        b_eff60 = np.nan_to_num(cols["buy_push_efficiency_60s"], nan=0.0)
        s_eff60 = np.nan_to_num(cols["sell_push_efficiency_60s"], nan=0.0)
        b_dec60 = np.nan_to_num(cols["buy_peak_decay_60s"], nan=0.0)
        s_dec60 = np.nan_to_num(cols["sell_peak_decay_60s"], nan=0.0)
        b_acc10 = np.nan_to_num(cols.get("buy_acceleration_10s", np.zeros_like(imb60)), nan=0.0)
        s_acc10 = np.nan_to_num(cols.get("sell_acceleration_10s", np.zeros_like(imb60)), nan=0.0)
        imp60 = np.nan_to_num(cols["price_impact_per_100k_60s"], nan=0.0)
        imp300 = np.nan_to_num(cols.get("price_impact_per_100k_300s", imp60), nan=0.0)
        lrg60 = np.nan_to_num(cols.get("large_trade_ratio_60s", np.zeros_like(imb60)), nan=0.0)

        # Buy absorption proxy: strong aggressive buying + large flow, yet price fails to rise / low efficiency
        buy_pressure = np.maximum(imb60, 0.0) * (1.0 + lrg60)
        price_stall_up = np.maximum(0.0, 1.0 - np.tanh(ret60 / vol60))
        cols["buy_absorption_proxy"] = buy_pressure * price_stall_up * (1.0 / (1.0 + np.maximum(b_eff60, 0.0)))

        # Sell absorption proxy: strong aggressive selling, yet price fails to drop
        sell_pressure = np.maximum(-imb60, 0.0) * (1.0 + lrg60)
        price_stall_dn = np.maximum(0.0, 1.0 - np.tanh(-ret60 / vol60))
        cols["sell_absorption_proxy"] = sell_pressure * price_stall_dn * (1.0 / (1.0 + np.maximum(s_eff60, 0.0)))

        # Buy exhaustion proxy: prior strong buy flow decaying from peak while sell acceleration picks up
        cols["buy_exhaustion_score"] = (
            np.maximum(imb60, 0.0) * np.clip(b_dec60, 0.0, 1.0) * np.tanh(np.maximum(s_acc10, 0.0))
        )
        # Sell exhaustion proxy: prior strong sell flow decaying while buy acceleration picks up
        cols["sell_exhaustion_score"] = (
            np.maximum(-imb60, 0.0) * np.clip(s_dec60, 0.0, 1.0) * np.tanh(np.maximum(b_acc10, 0.0))
        )

        # Price impact anomaly: current 60s impact relative to strictly past 300s baseline
        cols["price_impact_anomaly"] = (imp60 - imp300) / (abs(imp300) + 0.5)

        # Order flow divergence: difference between 60s CVD-price divergence and short-term 10s flow
        cols["order_flow_divergence"] = np.nan_to_num(cols["cvd_price_divergence_60s"], nan=0.0)

        # Momentum reversal score: long window (60s) vs short window (5s) imbalance flip weighted by intensity
        cols["momentum_reversal_score"] = (imb5 - imb60) * np.sign(imb60 + eps) * (-1.0)
        # Positive when short-term (5s) strongly flips against 60s trend:
        # e.g., 60s buy (+0.5) & 5s sell (-0.5) -> imb5 - imb60 = -1.0, * (+1) * (-1) = +1.0 (reversal strength!)

        # Volume-weighted directional velocity ratio
        cols["buy_to_sell_velocity_log_ratio_60s"] = np.log((b_vel60 + 1.0) / (s_vel60 + 1.0))

    return pl.DataFrame(cols)
