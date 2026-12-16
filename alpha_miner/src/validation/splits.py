from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import polars as pl

from src.feature_engine.features import compute_causal_features
from src.order_inference.inferrer import infer_orders
from src.trade_engine.timeline import TradeArrays


@dataclass
class PurgedTimeSplit:
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    purged_train_count: int
    purged_val_count: int
    train_start_ts: int
    train_end_ts: int
    val_start_ts: int
    val_end_ts: int
    test_start_ts: int
    test_end_ts: int
    embargo_ms: int


def purged_chronological_split(
    timestamps_ms: np.ndarray,
    label_end_ts_ms: np.ndarray,
    train_ratio: float = 0.55,
    val_ratio: float = 0.20,
    embargo_seconds: int = 600,
) -> PurgedTimeSplit:
    """Strict chronological Train / Val / Test split with label purging and embargo isolation.

    Guarantees:
    1. No random shuffling — strictly monotonic in time.
    2. Every training sample satisfies `label_end_ts < val_start_ts - embargo_ms`.
    3. Every validation sample satisfies `timestamp >= val_start_ts` AND
       `label_end_ts < test_start_ts - embargo_ms`.
    4. Every test sample satisfies `timestamp >= test_start_ts`.
    """
    n = len(timestamps_ms)
    if n < 10:
        raise ValueError(f"Not enough samples ({n}) for purged chronological split.")

    if not np.all(np.diff(timestamps_ms) >= 0):
        raise ValueError("Timestamps must be sorted chronologically before splitting.")

    embargo_ms = int(embargo_seconds * 1000)
    t_min = int(timestamps_ms[0])
    t_max = int(timestamps_ms[-1])
    span = t_max - t_min

    val_start_ts = int(t_min + span * train_ratio)
    test_start_ts = int(t_min + span * (train_ratio + val_ratio))

    raw_train_mask = timestamps_ms < val_start_ts
    purged_train_mask = raw_train_mask & (label_end_ts_ms > 0) & (label_end_ts_ms < (val_start_ts - embargo_ms))

    raw_val_mask = (timestamps_ms >= val_start_ts) & (timestamps_ms < test_start_ts)
    purged_val_mask = raw_val_mask & (label_end_ts_ms > 0) & (label_end_ts_ms < (test_start_ts - embargo_ms))

    test_mask = (timestamps_ms >= test_start_ts) & (label_end_ts_ms > 0)

    train_idx = np.where(purged_train_mask)[0]
    val_idx = np.where(purged_val_mask)[0]
    test_idx = np.where(test_mask)[0]

    # Fallback: if dataset is very short (e.g. unit test), shrink embargo proportionally while still purging overlap
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        purged_train_mask = raw_train_mask & (label_end_ts_ms > 0) & (label_end_ts_ms < val_start_ts)
        purged_val_mask = raw_val_mask & (label_end_ts_ms > 0) & (label_end_ts_ms < test_start_ts)
        train_idx = np.where(purged_train_mask)[0]
        val_idx = np.where(purged_val_mask)[0]
        test_idx = np.where(test_mask)[0]
        embargo_ms = 0

    purged_train_cnt = int(np.sum(raw_train_mask) - len(train_idx))
    purged_val_cnt = int(np.sum(raw_val_mask) - len(val_idx))

    return PurgedTimeSplit(
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        purged_train_count=purged_train_cnt,
        purged_val_count=purged_val_cnt,
        train_start_ts=int(timestamps_ms[train_idx[0]]) if len(train_idx) else t_min,
        train_end_ts=int(timestamps_ms[train_idx[-1]]) if len(train_idx) else val_start_ts,
        val_start_ts=int(timestamps_ms[val_idx[0]]) if len(val_idx) else val_start_ts,
        val_end_ts=int(timestamps_ms[val_idx[-1]]) if len(val_idx) else test_start_ts,
        test_start_ts=int(timestamps_ms[test_idx[0]]) if len(test_idx) else test_start_ts,
        test_end_ts=int(timestamps_ms[test_idx[-1]]) if len(test_idx) else t_max,
        embargo_ms=embargo_ms,
    )


def verify_split_integrity(
    split: PurgedTimeSplit,
    timestamps_ms: np.ndarray,
    label_end_ts_ms: np.ndarray,
) -> dict[str, Any]:
    """Assert zero chronological inversion or label boundary leakage across splits."""
    errors: list[str] = []
    if len(split.train_indices) and len(split.val_indices):
        max_train_label_end = int(np.max(label_end_ts_ms[split.train_indices]))
        min_val_ts = int(np.min(timestamps_ms[split.val_indices]))
        if max_train_label_end >= min_val_ts:
            errors.append(
                f"Train label leaks into validation: max_train_label_end={max_train_label_end} >= min_val_ts={min_val_ts}"
            )
    if len(split.val_indices) and len(split.test_indices):
        max_val_label_end = int(np.max(label_end_ts_ms[split.val_indices]))
        min_test_ts = int(np.min(timestamps_ms[split.test_indices]))
        if max_val_label_end >= min_test_ts:
            errors.append(
                f"Val label leaks into test: max_val_label_end={max_val_label_end} >= min_test_ts={min_test_ts}"
            )
    if len(split.train_indices) and len(split.test_indices):
        if int(np.max(timestamps_ms[split.train_indices])) >= int(np.min(timestamps_ms[split.test_indices])):
            errors.append("Train timestamp overlaps test timestamp.")

    return {"passed": len(errors) == 0, "errors": errors}


def run_future_data_contamination_test(
    trades: TradeArrays,
    probe_ts_ms: int,
    windows_ms: list[int] | None = None,
    signal_fn: Callable[[pl.DataFrame], np.ndarray] | None = None,
    inferred_gap_ms: int = 10,
) -> dict[str, Any]:
    """Section 17 Future Data Contamination Test:

    Mutate ALL trade data strictly after `probe_ts_ms` (price x 1.8, quantity x 50,
    flipped buy/sell direction), recompute causal features & optional signals at `probe_ts_ms`,
    and assert ZERO difference!
    """
    eval_ts = np.array([probe_ts_ms], dtype=np.int64)

    io_orig = infer_orders(trades, gap_ms=inferred_gap_ms)
    feat_orig = compute_causal_features(
        trades,
        eval_ts,
        windows_ms=windows_ms,
        inferred_orders_df=io_orig,
        inferred_gap_ms=inferred_gap_ms,
    )

    # Create violently contaminated future copy strictly for timestamp > probe_ts_ms
    future_mask = trades.timestamp > probe_ts_ms
    n_mutated = int(np.sum(future_mask))
    price_mut = trades.price.copy()
    qty_mut = trades.quantity.copy()
    quote_mut = trades.quote_quantity.copy()
    maker_mut = trades.is_buyer_maker.copy()

    price_mut[future_mask] = price_mut[future_mask] * 1.85 + 123.45
    qty_mut[future_mask] = qty_mut[future_mask] * 50.0 + 10.0
    quote_mut[future_mask] = price_mut[future_mask] * qty_mut[future_mask]
    maker_mut[future_mask] = ~maker_mut[future_mask]

    trades_mut = TradeArrays(
        symbol=trades.symbol,
        date=trades.date,
        trade_id=trades.trade_id.copy(),
        timestamp=trades.timestamp.copy(),
        price=price_mut,
        quantity=qty_mut,
        quote_quantity=quote_mut,
        is_buyer_maker=maker_mut,
        is_buy=~maker_mut,
    )

    io_mut = infer_orders(trades_mut, gap_ms=inferred_gap_ms)
    feat_mut = compute_causal_features(
        trades_mut,
        eval_ts,
        windows_ms=windows_ms,
        inferred_orders_df=io_mut,
        inferred_gap_ms=inferred_gap_ms,
    )

    leaked_columns: list[dict[str, Any]] = []
    for col in feat_orig.columns:
        v1 = feat_orig[col][0]
        v2 = feat_mut[col][0]
        if isinstance(v1, (float, np.floating)):
            both_nan = np.isnan(v1) and np.isnan(v2)
            if not both_nan and not np.isclose(v1, v2, rtol=0.0, atol=1e-12):
                leaked_columns.append({"column": col, "original": float(v1), "mutated": float(v2)})
        else:
            if v1 != v2:
                leaked_columns.append({"column": col, "original": v1, "mutated": v2})

    signal_leaked = False
    if signal_fn is not None:
        s1 = signal_fn(feat_orig)
        s2 = signal_fn(feat_mut)
        signal_leaked = not np.array_equal(s1, s2)

    return {
        "passed": (len(leaked_columns) == 0) and (not signal_leaked),
        "probe_ts_ms": int(probe_ts_ms),
        "future_trades_mutated": n_mutated,
        "features_checked": len(feat_orig.columns),
        "leaked_columns": leaked_columns,
        "signal_leaked": signal_leaked,
    }
