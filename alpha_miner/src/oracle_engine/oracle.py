from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numba import njit

from src.trade_engine.timeline import TradeArrays
from src.utils.schemas import OracleTrade


@dataclass
class ExecutionCostModel:
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    slippage_bps: float = 1.0        # per side
    latency_ms: int = 100
    position_notional: float = 1000.0
    leverage: float = 1.0
    max_concurrent_positions: int = 1
    funding_rate_8h_bps: float = 1.0
    fee_mode: str = "taker_taker"    # taker_taker | maker_taker | maker_maker

    @property
    def round_trip_fee_bps(self) -> float:
        if self.fee_mode == "taker_taker":
            return 2.0 * self.taker_fee_bps
        if self.fee_mode == "maker_taker":
            return self.maker_fee_bps + self.taker_fee_bps
        if self.fee_mode == "maker_maker":
            return 2.0 * self.maker_fee_bps
        raise ValueError(f"Unsupported fee_mode: {self.fee_mode}")

    @property
    def round_trip_slippage_bps(self) -> float:
        return 2.0 * self.slippage_bps

    def funding_bps(self, holding_ms: float) -> float:
        if holding_ms <= 0.0 or self.funding_rate_8h_bps == 0.0:
            return 0.0
        return self.funding_rate_8h_bps * (holding_ms / (8.0 * 3_600_000.0))

    def total_cost_bps(self, holding_ms: float = 0.0) -> float:
        return self.round_trip_fee_bps + self.round_trip_slippage_bps + self.funding_bps(holding_ms)


def build_candidate_grid(trades: TradeArrays, sample_interval_ms: int = 1000) -> np.ndarray:
    """Build uniform candidate decision timestamps strictly inside trade span."""
    t0 = (trades.start_ts // sample_interval_ms + 1) * sample_interval_ms
    t1 = (trades.end_ts // sample_interval_ms) * sample_interval_ms
    if t1 <= t0:
        return np.array([trades.start_ts], dtype=np.int64)
    return np.arange(t0, t1 + 1, sample_interval_ms, dtype=np.int64)


@njit(cache=True)
def _build_exact_tick_bins_numba(
    trade_ts: np.ndarray,
    trade_price: np.ndarray,
    t_origin: int,
    bin_ms: int,
    n_bins: int,
):
    """Aggregate every single tick into fixed bins preserving EXACT tick high, low, and their timestamps."""
    bin_high = np.full(n_bins, -1.0, dtype=np.float64)
    bin_low = np.full(n_bins, 1e300, dtype=np.float64)
    bin_high_ts = np.zeros(n_bins, dtype=np.int64)
    bin_low_ts = np.zeros(n_bins, dtype=np.int64)
    bin_has = np.zeros(n_bins, dtype=np.bool_)

    n = len(trade_ts)
    for i in range(n):
        b = (trade_ts[i] - t_origin) // bin_ms
        if b < 0 or b >= n_bins:
            continue
        p = trade_price[i]
        if not bin_has[b]:
            bin_has[b] = True
            bin_high[b] = p
            bin_low[b] = p
            bin_high_ts[b] = trade_ts[i]
            bin_low_ts[b] = trade_ts[i]
        else:
            if p > bin_high[b]:
                bin_high[b] = p
                bin_high_ts[b] = trade_ts[i]
            if p < bin_low[b]:
                bin_low[b] = p
                bin_low_ts[b] = trade_ts[i]
    return bin_high, bin_high_ts, bin_low, bin_low_ts, bin_has


@njit(cache=True)
def _forward_sliding_extrema_numba(
    bin_high: np.ndarray,
    bin_high_ts: np.ndarray,
    bin_low: np.ndarray,
    bin_low_ts: np.ndarray,
    bin_has: np.ndarray,
    window_bins: int,
):
    """O(N) monotonic deque forward window [b, b + window_bins] max-high & min-low with exact tick timestamps."""
    n = len(bin_high)
    fwd_max = np.full(n, np.nan, dtype=np.float64)
    fwd_max_ts = np.zeros(n, dtype=np.int64)
    fwd_min = np.full(n, np.nan, dtype=np.float64)
    fwd_min_ts = np.zeros(n, dtype=np.int64)

    # Monotonic deques storing bin indices (sweeping backward from n-1 to 0 gives forward windows!)
    dq_max = np.empty(n, dtype=np.int64)
    dq_min = np.empty(n, dtype=np.int64)
    head_max = 0
    tail_max = 0
    head_min = 0
    tail_min = 0

    for b in range(n - 1, -1, -1):
        limit = b + window_bins
        # Evict indices beyond forward window
        while head_max < tail_max and dq_max[head_max] > limit:
            head_max += 1
        while head_min < tail_min and dq_min[head_min] > limit:
            head_min += 1

        if bin_has[b]:
            h_val = bin_high[b]
            while tail_max > head_max and bin_high[dq_max[tail_max - 1]] <= h_val:
                tail_max -= 1
            dq_max[tail_max] = b
            tail_max += 1

            l_val = bin_low[b]
            while tail_min > head_min and bin_low[dq_min[tail_min - 1]] >= l_val:
                tail_min -= 1
            dq_min[tail_min] = b
            tail_min += 1

        if head_max < tail_max:
            idx_max = dq_max[head_max]
            fwd_max[b] = bin_high[idx_max]
            fwd_max_ts[b] = bin_high_ts[idx_max]
        if head_min < tail_min:
            idx_min = dq_min[head_min]
            fwd_min[b] = bin_low[idx_min]
            fwd_min_ts[b] = bin_low_ts[idx_min]

    return fwd_max, fwd_max_ts, fwd_min, fwd_min_ts


@njit(cache=True)
def _scan_time_to_barriers_numba(
    trade_ts: np.ndarray,
    trade_price: np.ndarray,
    entry_idx: np.ndarray,
    entry_prices: np.ndarray,
    horizon_ms: int,
    target_bps: float,
    stop_bps: float,
):
    """Compute exact time-to-target and time-to-stop (ms, -1 if never reached) for LONG and SHORT."""
    m = len(entry_idx)
    n = len(trade_ts)
    long_t_tp = np.full(m, -1, dtype=np.int64)
    long_t_sl = np.full(m, -1, dtype=np.int64)
    short_t_tp = np.full(m, -1, dtype=np.int64)
    short_t_sl = np.full(m, -1, dtype=np.int64)

    for k in range(m):
        i0 = entry_idx[k]
        if i0 < 0 or i0 >= n:
            continue
        p0 = entry_prices[k]
        if p0 <= 0.0 or np.isnan(p0):
            continue
        t0 = trade_ts[i0]
        t_end = t0 + horizon_ms
        long_tp_p = p0 * (1.0 + target_bps / 10000.0)
        long_sl_p = p0 * (1.0 - stop_bps / 10000.0)
        short_tp_p = p0 * (1.0 - target_bps / 10000.0)
        short_sl_p = p0 * (1.0 + stop_bps / 10000.0)

        ltp = -1
        lsl = -1
        stp = -1
        ssl = -1
        j = i0 + 1
        while j < n and trade_ts[j] <= t_end:
            pj = trade_price[j]
            dt = trade_ts[j] - t0
            if ltp == -1 and pj >= long_tp_p:
                ltp = dt
            if lsl == -1 and pj <= long_sl_p:
                lsl = dt
            if stp == -1 and pj <= short_tp_p:
                stp = dt
            if ssl == -1 and pj >= short_sl_p:
                ssl = dt
            if ltp != -1 and lsl != -1 and stp != -1 and ssl != -1:
                break
            j += 1

        long_t_tp[k] = ltp
        long_t_sl[k] = lsl
        short_t_tp[k] = stp
        short_t_sl[k] = ssl

    return long_t_tp, long_t_sl, short_t_tp, short_t_sl


@njit(cache=True)
def _dp_global_optimal_path_numba(
    entry_prices: np.ndarray,
    exit_prices: np.ndarray,
    valid_mask: np.ndarray,
    max_hold_steps: int,
    cooldown_steps: int,
    round_trip_cost_bps: float,
    funding_bps_per_step: float,
    min_net_return_bps: float,
):
    """Exact Dynamic Programming for global optimal non-overlapping trading path.

    WARNING: Ex-post theoretical ceiling ONLY. Strictly forbidden as a live signal.
    """
    k = len(entry_prices)
    dp = np.zeros(k + 1, dtype=np.float64)
    choice_side = np.zeros(k, dtype=np.int8)      # 0 = skip, 1 = LONG, -1 = SHORT
    choice_exit = np.full(k, -1, dtype=np.int64)

    for i in range(k - 1, -1, -1):
        best_val = dp[i + 1]
        best_s = np.int8(0)
        best_j = -1

        if valid_mask[i]:
            p_in = entry_prices[i]
            if p_in > 0.0:
                j_max = i + max_hold_steps
                if j_max >= k:
                    j_max = k - 1
                inv_p_in = 10000.0 / p_in
                for j in range(i + 1, j_max + 1):
                    if not valid_mask[j]:
                        continue
                    p_out = exit_prices[j]
                    cost = round_trip_cost_bps + funding_bps_per_step * (j - i)
                    next_idx = j + cooldown_steps
                    if next_idx > k:
                        next_idx = k
                    cont = dp[next_idx]

                    long_net = (p_out - p_in) * inv_p_in - cost
                    if long_net > min_net_return_bps:
                        cand_l = long_net + cont
                        if cand_l > best_val:
                            best_val = cand_l
                            best_s = np.int8(1)
                            best_j = j

                    short_net = (p_in - p_out) * inv_p_in - cost
                    if short_net > min_net_return_bps:
                        cand_s = short_net + cont
                        if cand_s > best_val:
                            best_val = cand_s
                            best_s = np.int8(-1)
                            best_j = j

        dp[i] = best_val
        choice_side[i] = best_s
        choice_exit[i] = best_j

    # Backtrack non-overlapping optimal path
    out_entry = np.empty(k, dtype=np.int64)
    out_exit = np.empty(k, dtype=np.int64)
    out_side = np.empty(k, dtype=np.int8)
    cnt = 0
    idx = 0
    while idx < k:
        s = choice_side[idx]
        if s != 0:
            j = choice_exit[idx]
            out_entry[cnt] = idx
            out_exit[cnt] = j
            out_side[cnt] = s
            cnt += 1
            idx = j + cooldown_steps
        else:
            idx += 1

    return dp[0], out_entry[:cnt], out_exit[:cnt], out_side[:cnt]


class OracleTradeEngine:
    """Level-3 Theoretical Oracle Trade Mining Engine (Modes A, B, and C).

    All outputs are EX-POST upper bounds / training labels and must NEVER be used as real-time signals.
    """

    def __init__(self, trades: TradeArrays, cost_model: ExecutionCostModel):
        self.trades = trades
        self.cost = cost_model

    def _fill_prices_at(self, decision_ts_ms: np.ndarray, latency_ms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find latency-adjusted fill trade index, timestamp, and price (first trade >= t + latency)."""
        target_ts = decision_ts_ms + int(latency_ms)
        idx = self.trades.first_trade_idx_at_or_after(target_ts)
        valid = idx < self.trades.n_trades
        safe_idx = np.clip(idx, 0, max(self.trades.n_trades - 1, 0))
        fill_ts = np.where(valid, self.trades.timestamp[safe_idx], -1)
        fill_price = np.where(valid, self.trades.price[safe_idx], np.nan)
        return np.where(valid, idx, -1), fill_ts, fill_price

    def mode_a_fixed_holding_scan(
        self,
        candidate_ts_ms: np.ndarray,
        holding_periods_ms: list[int],
        experimental_threshold_ms: int = 1000,
    ) -> dict[str, Any]:
        """Mode A: Fixed holding period scan outputting complete Long/Short net return matrices."""
        _, entry_ts, entry_price = self._fill_prices_at(candidate_ts_ms, self.cost.latency_ms)
        k = len(candidate_ts_ms)
        h_count = len(holding_periods_ms)

        long_gross_mat = np.full((k, h_count), np.nan, dtype=np.float64)
        short_gross_mat = np.full((k, h_count), np.nan, dtype=np.float64)
        long_net_mat = np.full((k, h_count), np.nan, dtype=np.float64)
        short_net_mat = np.full((k, h_count), np.nan, dtype=np.float64)

        summary_rows: list[dict[str, Any]] = []

        for col_i, h_ms in enumerate(holding_periods_ms):
            _, exit_ts, exit_price = self._fill_prices_at(candidate_ts_ms + int(h_ms), self.cost.latency_ms)
            valid = (~np.isnan(entry_price)) & (~np.isnan(exit_price)) & (exit_ts >= entry_ts) & (entry_price > 0)
            gross_l = np.where(valid, (exit_price - entry_price) / entry_price * 10000.0, np.nan)
            gross_s = np.where(valid, (entry_price - exit_price) / entry_price * 10000.0, np.nan)
            total_cost = self.cost.total_cost_bps(holding_ms=float(h_ms))
            net_l = gross_l - total_cost
            net_s = gross_s - total_cost

            long_gross_mat[:, col_i] = gross_l
            short_gross_mat[:, col_i] = gross_s
            long_net_mat[:, col_i] = net_l
            short_net_mat[:, col_i] = net_s

            v_l = net_l[~np.isnan(net_l)]
            v_s = net_s[~np.isnan(net_s)]
            n_valid = len(v_l)
            n_long_prof = int(np.sum(v_l > 0.0))
            n_short_prof = int(np.sum(v_s > 0.0))
            n_any_prof = int(np.sum((v_l > 0.0) | (v_s > 0.0))) if n_valid else 0

            summary_rows.append(
                {
                    "holding_ms": int(h_ms),
                    "holding_seconds": round(h_ms / 1000.0, 3),
                    "experimental_executability_warning": bool(h_ms < experimental_threshold_ms),
                    "total_cost_bps": round(total_cost, 4),
                    "valid_candidates": n_valid,
                    "long_profitable_count": n_long_prof,
                    "short_profitable_count": n_short_prof,
                    "any_side_profitable_count": n_any_prof,
                    "long_profitable_pct": round(n_long_prof / max(n_valid, 1) * 100.0, 2),
                    "short_profitable_pct": round(n_short_prof / max(n_valid, 1) * 100.0, 2),
                    "any_side_profitable_pct": round(n_any_prof / max(n_valid, 1) * 100.0, 2),
                    "mean_long_net_bps": round(float(np.mean(v_l)), 4) if n_valid else 0.0,
                    "mean_short_net_bps": round(float(np.mean(v_s)), 4) if n_valid else 0.0,
                    "p95_long_net_bps": round(float(np.percentile(v_l, 95)), 4) if n_valid else 0.0,
                    "p95_short_net_bps": round(float(np.percentile(v_s, 95)), 4) if n_valid else 0.0,
                    "max_long_net_bps": round(float(np.max(v_l)), 4) if n_valid else 0.0,
                    "max_short_net_bps": round(float(np.max(v_s)), 4) if n_valid else 0.0,
                }
            )

        return {
            "candidate_ts_ms": candidate_ts_ms,
            "holding_periods_ms": holding_periods_ms,
            "long_gross_matrix_bps": long_gross_mat,
            "short_gross_matrix_bps": short_gross_mat,
            "long_net_matrix_bps": long_net_mat,
            "short_net_matrix_bps": short_net_mat,
            "summary": summary_rows,
        }

    def mode_b_optimal_exit_scan(
        self,
        candidate_ts_ms: np.ndarray,
        max_holding_ms: int = 60_000,
        target_bps: float = 20.0,
        stop_bps: float = 15.0,
        bin_ms: int = 100,
    ) -> pl.DataFrame:
        """Mode B: Ex-post optimal exit within horizon using O(N) monotonic deque over exact tick extrema."""
        entry_idx, entry_ts, entry_price = self._fill_prices_at(candidate_ts_ms, self.cost.latency_ms)

        t_origin = self.trades.start_ts
        n_bins = int((self.trades.end_ts - t_origin) // bin_ms) + 2
        bin_high, bin_high_ts, bin_low, bin_low_ts, bin_has = _build_exact_tick_bins_numba(
            self.trades.timestamp, self.trades.price, t_origin, bin_ms, n_bins
        )
        window_bins = max(int(max_holding_ms // bin_ms), 1)
        fwd_max, fwd_max_ts, fwd_min, fwd_min_ts = _forward_sliding_extrema_numba(
            bin_high, bin_high_ts, bin_low, bin_low_ts, bin_has, window_bins
        )

        # Map each entry fill timestamp to bin index (+1 bin to ensure strictly after entry or same bin)
        valid = (entry_idx >= 0) & (~np.isnan(entry_price)) & (entry_price > 0)
        b_idx = np.clip(((entry_ts - t_origin) // bin_ms).astype(np.int64), 0, n_bins - 1)

        max_p = np.where(valid, fwd_max[b_idx], np.nan)
        max_ts = np.where(valid, fwd_max_ts[b_idx], -1)
        min_p = np.where(valid, fwd_min[b_idx], np.nan)
        min_ts = np.where(valid, fwd_min_ts[b_idx], -1)

        # Gross MFE/MAE
        long_mfe_bps = np.where(valid, (max_p - entry_price) / entry_price * 10000.0, np.nan)
        long_mae_bps = np.where(valid, (min_p - entry_price) / entry_price * 10000.0, np.nan)
        short_mfe_bps = np.where(valid, (entry_price - min_p) / entry_price * 10000.0, np.nan)
        short_mae_bps = np.where(valid, (entry_price - max_p) / entry_price * 10000.0, np.nan)

        long_hold_ms = np.maximum(max_ts - entry_ts, 0)
        short_hold_ms = np.maximum(min_ts - entry_ts, 0)

        long_cost = self.cost.round_trip_fee_bps + self.cost.round_trip_slippage_bps + (
            self.cost.funding_rate_8h_bps * long_hold_ms / (8.0 * 3_600_000.0)
        )
        short_cost = self.cost.round_trip_fee_bps + self.cost.round_trip_slippage_bps + (
            self.cost.funding_rate_8h_bps * short_hold_ms / (8.0 * 3_600_000.0)
        )

        long_opt_net_bps = long_mfe_bps - long_cost
        short_opt_net_bps = short_mfe_bps - short_cost

        # Exact tick-level time-to-target and time-to-stop
        long_t_tp, long_t_sl, short_t_tp, short_t_sl = _scan_time_to_barriers_numba(
            self.trades.timestamp,
            self.trades.price,
            entry_idx.astype(np.int64),
            entry_price.astype(np.float64),
            int(max_holding_ms),
            float(target_bps),
            float(stop_bps),
        )

        # Best theoretical side (ex-post upper bound only!)
        best_side = np.where(
            (long_opt_net_bps > 0) & (long_opt_net_bps >= np.nan_to_num(short_opt_net_bps, nan=-1e9)),
            "LONG",
            np.where(short_opt_net_bps > 0, "SHORT", "NO_TRADE"),
        )

        return pl.DataFrame(
            {
                "decision_time": candidate_ts_ms,
                "entry_time": entry_ts,
                "entry_price": entry_price,
                "long_opt_exit_time": max_ts,
                "long_opt_exit_price": max_p,
                "long_mfe_bps": long_mfe_bps,
                "long_mae_bps": long_mae_bps,
                "long_opt_net_bps": long_opt_net_bps,
                "long_time_to_tp_ms": long_t_tp,
                "long_time_to_sl_ms": long_t_sl,
                "short_opt_exit_time": min_ts,
                "short_opt_exit_price": min_p,
                "short_mfe_bps": short_mfe_bps,
                "short_mae_bps": short_mae_bps,
                "short_opt_net_bps": short_opt_net_bps,
                "short_time_to_tp_ms": short_t_tp,
                "short_time_to_sl_ms": short_t_sl,
                "ex_post_best_side": best_side,
            }
        )

    def mode_c_global_optimal_path(
        self,
        candidate_ts_ms: np.ndarray,
        max_holding_seconds: int = 300,
        cooldown_seconds: int = 5,
        min_net_return_bps: float = 0.0,
    ) -> tuple[float, list[OracleTrade], pl.DataFrame]:
        """Mode C: Global optimal non-overlapping trading path via exact Dynamic Programming.

        Ex-post upper bound benchmark ONLY. Cannot be executed live.
        """
        if len(candidate_ts_ms) < 2:
            return 0.0, [], pl.DataFrame()

        step_ms = int(np.median(np.diff(candidate_ts_ms)))
        max_hold_steps = max(int(round(max_holding_seconds * 1000 / step_ms)), 1)
        cooldown_steps = max(int(round(cooldown_seconds * 1000 / step_ms)), 1)

        _, entry_ts, entry_price = self._fill_prices_at(candidate_ts_ms, self.cost.latency_ms)
        # Same latency applies to exit decision
        exit_ts = entry_ts
        exit_price = entry_price
        valid = (~np.isnan(entry_price)) & (entry_price > 0)

        rt_cost = self.cost.round_trip_fee_bps + self.cost.round_trip_slippage_bps
        funding_per_step = self.cost.funding_bps(float(step_ms))

        total_net_bps, e_indices, x_indices, sides = _dp_global_optimal_path_numba(
            np.nan_to_num(entry_price, nan=0.0),
            np.nan_to_num(exit_price, nan=0.0),
            valid,
            max_hold_steps,
            cooldown_steps,
            rt_cost,
            funding_per_step,
            float(min_net_return_bps),
        )

        # Build exact OracleTrade objects including tick-exact MFE/MAE during each DP trade
        oracle_trades: list[OracleTrade] = []
        records: list[dict[str, Any]] = []
        for n_i in range(len(e_indices)):
            ei = int(e_indices[n_i])
            xi = int(x_indices[n_i])
            side = "LONG" if sides[n_i] == 1 else "SHORT"
            t_in = int(entry_ts[ei])
            t_out = int(exit_ts[xi])
            p_in = float(entry_price[ei])
            p_out = float(exit_price[xi])
            hold_ms = max(t_out - t_in, 0)

            gross = (p_out - p_in) / p_in * 10000.0 if side == "LONG" else (p_in - p_out) / p_in * 10000.0
            fee = self.cost.round_trip_fee_bps + self.cost.funding_bps(float(hold_ms))
            slip = self.cost.round_trip_slippage_bps
            net = gross - fee - slip

            # Exact tick MFE/MAE inside [t_in, t_out]
            lo = int(np.searchsorted(self.trades.timestamp, t_in, side="left"))
            hi = int(np.searchsorted(self.trades.timestamp, t_out, side="right"))
            if hi > lo:
                seg_p = self.trades.price[lo:hi]
                p_hi = float(np.max(seg_p))
                p_lo = float(np.min(seg_p))
            else:
                p_hi = max(p_in, p_out)
                p_lo = min(p_in, p_out)

            if side == "LONG":
                mfe = (p_hi - p_in) / p_in * 10000.0
                mae = (p_lo - p_in) / p_in * 10000.0
            else:
                mfe = (p_in - p_lo) / p_in * 10000.0
                mae = (p_in - p_hi) / p_in * 10000.0

            label = f"{side}_PROFIT" if net > 0 else f"{side}_LOSS"
            ot = OracleTrade(
                oracle_trade_id=f"ORC_DP_{n_i:05d}",
                symbol=self.trades.symbol,
                side=side,
                entry_time=t_in,
                exit_time=t_out,
                entry_price=p_in,
                exit_price=p_out,
                holding_time_ms=hold_ms,
                position_size=self.cost.position_notional,
                gross_return_bps=round(gross, 4),
                fee_bps=round(fee, 4),
                slippage_bps=round(slip, 4),
                net_return_bps=round(net, 4),
                max_favorable_excursion_bps=round(mfe, 4),
                max_adverse_excursion_bps=round(mae, 4),
                label=label,
            )
            oracle_trades.append(ot)
            records.append(ot.__dict__)

        df = pl.DataFrame(records) if records else pl.DataFrame()
        return float(total_net_bps), oracle_trades, df


def run_cost_scenario_matrix(
    trades: TradeArrays,
    candidate_ts_ms: np.ndarray,
    holding_periods_ms: list[int],
    cost_scenarios: list[dict[str, Any]],
    base_cost: ExecutionCostModel,
) -> list[dict[str, Any]]:
    """Evaluate theoretical opportunity counts across multiple fee/slippage/latency scenarios."""
    out: list[dict[str, Any]] = []
    for sc in cost_scenarios:
        cm = ExecutionCostModel(
            maker_fee_bps=base_cost.maker_fee_bps,
            taker_fee_bps=float(sc["taker_fee_bps"]),
            slippage_bps=float(sc["slippage_bps"]),
            latency_ms=int(sc["latency_ms"]),
            position_notional=base_cost.position_notional,
            leverage=base_cost.leverage,
            funding_rate_8h_bps=base_cost.funding_rate_8h_bps,
            fee_mode=base_cost.fee_mode,
        )
        eng = OracleTradeEngine(trades, cm)
        res = eng.mode_a_fixed_holding_scan(candidate_ts_ms, holding_periods_ms)
        for row in res["summary"]:
            row_copy = dict(row)
            row_copy["scenario"] = sc["name"]
            row_copy["taker_fee_bps"] = cm.taker_fee_bps
            row_copy["slippage_bps_per_side"] = cm.slippage_bps
            row_copy["latency_ms"] = cm.latency_ms
            out.append(row_copy)
    return out
