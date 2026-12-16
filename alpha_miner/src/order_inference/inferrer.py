from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numba import njit

from src.trade_engine.timeline import TradeArrays
from src.utils.schemas import InferredOrder


@njit(cache=True)
def _infer_orders_numba(
    trade_id: np.ndarray,
    timestamp: np.ndarray,
    price: np.ndarray,
    quantity: np.ndarray,
    quote_quantity: np.ndarray,
    is_buy: np.ndarray,
    gap_ms: int,
    max_id_gap: int,
    max_price_change_bps: float,
):
    n = len(timestamp)
    # Upper bound on clusters is n
    start_time = np.empty(n, dtype=np.int64)
    end_time = np.empty(n, dtype=np.int64)
    side_buy = np.empty(n, dtype=np.bool_)
    trade_count = np.empty(n, dtype=np.int64)
    total_qty = np.empty(n, dtype=np.float64)
    total_notional = np.empty(n, dtype=np.float64)
    avg_price = np.empty(n, dtype=np.float64)
    first_price = np.empty(n, dtype=np.float64)
    last_price = np.empty(n, dtype=np.float64)
    highest_price = np.empty(n, dtype=np.float64)
    lowest_price = np.empty(n, dtype=np.float64)
    duration_ms = np.empty(n, dtype=np.int64)
    price_impact_bps = np.empty(n, dtype=np.float64)
    confidence = np.empty(n, dtype=np.float64)

    if n == 0:
        return (
            start_time[:0], end_time[:0], side_buy[:0], trade_count[:0],
            total_qty[:0], total_notional[:0], avg_price[:0], first_price[:0],
            last_price[:0], highest_price[:0], lowest_price[:0], duration_ms[:0],
            price_impact_bps[:0], confidence[:0],
        )

    c = 0
    cur_start = timestamp[0]
    cur_end = timestamp[0]
    cur_side = is_buy[0]
    cur_cnt = 1
    cur_qty = quantity[0]
    cur_notional = quote_quantity[0]
    cur_first_p = price[0]
    cur_last_p = price[0]
    cur_high_p = price[0]
    cur_low_p = price[0]
    cur_id_contiguous = 0
    cur_same_ms = 0
    cur_monotonic_sweep = 0

    for i in range(1, n):
        dt = timestamp[i] - cur_end
        id_diff = trade_id[i] - trade_id[i - 1]
        if id_diff < 0:
            id_diff = -id_diff
        p_diff_bps = abs(price[i] - cur_last_p) / cur_last_p * 10000.0 if cur_last_p > 0.0 else 0.0

        same_cluster = (
            (is_buy[i] == cur_side)
            and (dt >= 0)
            and (dt <= gap_ms)
            and (id_diff <= max_id_gap)
            and (p_diff_bps <= max_price_change_bps)
        )

        if same_cluster:
            if dt == 0:
                cur_same_ms += 1
            if id_diff == 1:
                cur_id_contiguous += 1
            if (cur_side and price[i] >= cur_last_p) or ((not cur_side) and price[i] <= cur_last_p):
                cur_monotonic_sweep += 1
            cur_end = timestamp[i]
            cur_cnt += 1
            cur_qty += quantity[i]
            cur_notional += quote_quantity[i]
            cur_last_p = price[i]
            if price[i] > cur_high_p:
                cur_high_p = price[i]
            if price[i] < cur_low_p:
                cur_low_p = price[i]
        else:
            # Finalize current cluster
            start_time[c] = cur_start
            end_time[c] = cur_end
            side_buy[c] = cur_side
            trade_count[c] = cur_cnt
            total_qty[c] = cur_qty
            total_notional[c] = cur_notional
            avg_price[c] = cur_notional / cur_qty if cur_qty > 0.0 else cur_first_p
            first_price[c] = cur_first_p
            last_price[c] = cur_last_p
            highest_price[c] = cur_high_p
            lowest_price[c] = cur_low_p
            dur = cur_end - cur_start
            duration_ms[c] = dur
            if cur_first_p > 0.0:
                if cur_side:
                    price_impact_bps[c] = (cur_last_p - cur_first_p) / cur_first_p * 10000.0
                else:
                    price_impact_bps[c] = (cur_first_p - cur_last_p) / cur_first_p * 10000.0
            else:
                price_impact_bps[c] = 0.0

            # Heuristic inference confidence in [0, 1] (behavioral cluster cohesion, NOT proven parent order)
            if cur_cnt == 1:
                confidence[c] = 0.25
            else:
                steps = float(cur_cnt - 1)
                id_score = cur_id_contiguous / steps
                ms_score = cur_same_ms / steps
                sweep_score = cur_monotonic_sweep / steps
                tightness = 1.0 / (1.0 + (dur / float(max(gap_ms, 1))))
                conf = 0.35 * id_score + 0.25 * ms_score + 0.25 * sweep_score + 0.15 * tightness
                if conf > 0.99:
                    conf = 0.99
                confidence[c] = conf

            c += 1
            cur_start = timestamp[i]
            cur_end = timestamp[i]
            cur_side = is_buy[i]
            cur_cnt = 1
            cur_qty = quantity[i]
            cur_notional = quote_quantity[i]
            cur_first_p = price[i]
            cur_last_p = price[i]
            cur_high_p = price[i]
            cur_low_p = price[i]
            cur_id_contiguous = 0
            cur_same_ms = 0
            cur_monotonic_sweep = 0

    # Finalize last cluster
    start_time[c] = cur_start
    end_time[c] = cur_end
    side_buy[c] = cur_side
    trade_count[c] = cur_cnt
    total_qty[c] = cur_qty
    total_notional[c] = cur_notional
    avg_price[c] = cur_notional / cur_qty if cur_qty > 0.0 else cur_first_p
    first_price[c] = cur_first_p
    last_price[c] = cur_last_p
    highest_price[c] = cur_high_p
    lowest_price[c] = cur_low_p
    dur = cur_end - cur_start
    duration_ms[c] = dur
    if cur_first_p > 0.0:
        if cur_side:
            price_impact_bps[c] = (cur_last_p - cur_first_p) / cur_first_p * 10000.0
        else:
            price_impact_bps[c] = (cur_first_p - cur_last_p) / cur_first_p * 10000.0
    else:
        price_impact_bps[c] = 0.0

    if cur_cnt == 1:
        confidence[c] = 0.25
    else:
        steps = float(cur_cnt - 1)
        id_score = cur_id_contiguous / steps
        ms_score = cur_same_ms / steps
        sweep_score = cur_monotonic_sweep / steps
        tightness = 1.0 / (1.0 + (dur / float(max(gap_ms, 1))))
        conf = 0.35 * id_score + 0.25 * ms_score + 0.25 * sweep_score + 0.15 * tightness
        if conf > 0.99:
            conf = 0.99
        confidence[c] = conf

    c += 1
    return (
        start_time[:c], end_time[:c], side_buy[:c], trade_count[:c],
        total_qty[:c], total_notional[:c], avg_price[:c], first_price[:c],
        last_price[:c], highest_price[:c], lowest_price[:c], duration_ms[:c],
        price_impact_bps[:c], confidence[:c],
    )


def infer_orders(
    trades: TradeArrays,
    gap_ms: int = 10,
    max_id_gap: int = 100,
    max_price_change_bps: float = 50.0,
) -> pl.DataFrame:
    """Cluster Level-1 trades into Level-2 behavioral InferredOrders.

    Note: Inferred orders represent behavioral trade clusters, NOT verified parent orders
    belonging to a single market participant.
    """
    (
        start_time, end_time, side_buy, trade_count,
        total_qty, total_notional, avg_price, first_price,
        last_price, highest_price, lowest_price, duration_ms,
        price_impact_bps, confidence,
    ) = _infer_orders_numba(
        trades.trade_id,
        trades.timestamp,
        trades.price,
        trades.quantity,
        trades.quote_quantity,
        trades.is_buy,
        int(gap_ms),
        int(max_id_gap),
        float(max_price_change_bps),
    )

    n = len(start_time)
    side_arr = np.where(side_buy, "BUY", "SELL")
    ids = [f"IO_{gap_ms}ms_{i:08d}" for i in range(n)]

    return pl.DataFrame(
        {
            "inferred_order_id": ids,
            "start_time": start_time,
            "end_time": end_time,
            "side": side_arr,
            "trade_count": trade_count,
            "total_quantity": total_qty,
            "total_notional": total_notional,
            "average_price": avg_price,
            "first_price": first_price,
            "last_price": last_price,
            "highest_price": highest_price,
            "lowest_price": lowest_price,
            "duration_ms": duration_ms,
            "price_impact_bps": price_impact_bps,
            "inference_confidence": confidence,
        }
    )


def run_order_inference_sensitivity(
    trades: TradeArrays,
    gaps_ms: list[int] | None = None,
    max_id_gap: int = 100,
    max_price_change_bps: float = 50.0,
) -> list[dict[str, Any]]:
    """Run gap sensitivity analysis across multiple clustering thresholds (1ms to 1000ms)."""
    if gaps_ms is None:
        gaps_ms = [1, 5, 10, 50, 100, 500, 1000]
    rows: list[dict[str, Any]] = []
    n_trades = max(trades.n_trades, 1)
    for g in gaps_ms:
        (
            start_time, end_time, side_buy, trade_count,
            total_qty, total_notional, avg_price, first_price,
            last_price, highest_price, lowest_price, duration_ms,
            price_impact_bps, confidence,
        ) = _infer_orders_numba(
            trades.trade_id,
            trades.timestamp,
            trades.price,
            trades.quantity,
            trades.quote_quantity,
            trades.is_buy,
            int(g),
            int(max_id_gap),
            float(max_price_change_bps),
        )
        n_orders = len(start_time)
        multi_mask = trade_count > 1
        rows.append(
            {
                "gap_ms": int(g),
                "inferred_order_count": int(n_orders),
                "compression_ratio": round(n_trades / max(n_orders, 1), 3),
                "multi_trade_order_pct": round(float(np.mean(multi_mask) * 100.0), 2) if n_orders else 0.0,
                "mean_trades_per_order": round(float(np.mean(trade_count)), 3) if n_orders else 0.0,
                "median_notional": round(float(np.median(total_notional)), 2) if n_orders else 0.0,
                "p95_notional": round(float(np.percentile(total_notional, 95)), 2) if n_orders else 0.0,
                "p99_notional": round(float(np.percentile(total_notional, 99)), 2) if n_orders else 0.0,
                "max_notional": round(float(np.max(total_notional)), 2) if n_orders else 0.0,
                "mean_duration_ms": round(float(np.mean(duration_ms)), 3) if n_orders else 0.0,
                "mean_abs_impact_bps": round(float(np.mean(np.abs(price_impact_bps))), 4) if n_orders else 0.0,
                "buy_order_pct": round(float(np.mean(side_buy) * 100.0), 2) if n_orders else 0.0,
                "mean_confidence": round(float(np.mean(confidence)), 4) if n_orders else 0.0,
            }
        )
    return rows


def row_to_inferred_order(row: dict[str, Any]) -> InferredOrder:
    return InferredOrder(
        inferred_order_id=str(row["inferred_order_id"]),
        start_time=int(row["start_time"]),
        end_time=int(row["end_time"]),
        side=str(row["side"]),
        trade_count=int(row["trade_count"]),
        total_quantity=float(row["total_quantity"]),
        total_notional=float(row["total_notional"]),
        average_price=float(row["average_price"]),
        first_price=float(row["first_price"]),
        last_price=float(row["last_price"]),
        highest_price=float(row["highest_price"]),
        lowest_price=float(row["lowest_price"]),
        duration_ms=int(row["duration_ms"]),
        price_impact_bps=float(row["price_impact_bps"]),
        inference_confidence=float(row["inference_confidence"]),
    )
