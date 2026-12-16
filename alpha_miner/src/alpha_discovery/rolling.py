from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from src.alpha_discovery.discovery import (
    compute_trade_metrics,
    discover_strategies,
    evaluate_rule_mask,
)
from src.validation.splits import PurgedTimeSplit


def run_rolling_strategy_discovery(
    dataset_df: pl.DataFrame,
    execution_assumptions: dict[str, Any],
    train_hours: float = 6.0,
    forward_minutes: float = 60.0,
    embargo_seconds: int = 300,
    stop_loss_bps: float = 15.0,
    take_profit_bps: float = 20.0,
    max_holding_seconds: int = 60,
    optuna_trials: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 8: Rolling Strategy Discovery Engine.

    Strictly rolls forward in time:
      [t - train_hours, t) -> discover & freeze best validation strategy ->
      evaluate ONCE on untouched [t, t + forward_minutes) -> log true OOS result -> advance t.

    Frozen strategies are NEVER re-tuned after observing forward OOS performance.
    """
    ts = dataset_df["timestamp"].to_numpy().astype(np.int64)
    label_end = dataset_df["label_end_time"].to_numpy().astype(np.int64)
    t_min = int(ts[0])
    t_max = int(ts[-1])
    span_hours = (t_max - t_min) / 3_600_000.0

    train_ms = int(train_hours * 3_600_000)
    fwd_ms = int(forward_minutes * 60_000)
    embargo_ms = int(embargo_seconds * 1000)
    min_spacing_ms = max_holding_seconds * 1000

    folds: list[dict[str, Any]] = []
    all_oos_returns: list[float] = []

    cursor = t_min + train_ms
    fold_idx = 0
    while cursor + fwd_ms <= t_max:
        win_start = cursor - train_ms
        # Split [win_start, cursor) into 75% train + 25% internal val (strictly purged)
        val_cut = win_start + int(0.75 * train_ms)

        tr_idx = np.where((ts >= win_start) & (ts < val_cut) & (label_end > 0) & (label_end < val_cut - embargo_ms))[0]
        va_idx = np.where((ts >= val_cut) & (ts < cursor) & (label_end > 0) & (label_end < cursor - embargo_ms))[0]
        te_idx = np.where((ts >= cursor) & (ts < cursor + fwd_ms) & (label_end > 0))[0]

        if len(tr_idx) < 40 or len(va_idx) < 15 or len(te_idx) < 10:
            cursor += fwd_ms
            continue

        split = PurgedTimeSplit(
            train_indices=tr_idx,
            val_indices=va_idx,
            test_indices=te_idx,
            purged_train_count=0,
            purged_val_count=0,
            train_start_ts=int(ts[tr_idx[0]]),
            train_end_ts=int(ts[tr_idx[-1]]),
            val_start_ts=int(ts[va_idx[0]]),
            val_end_ts=int(ts[va_idx[-1]]),
            test_start_ts=int(ts[te_idx[0]]),
            test_end_ts=int(ts[te_idx[-1]]),
            embargo_ms=embargo_ms,
        )

        res = discover_strategies(
            dataset_df=dataset_df,
            split=split,
            execution_assumptions=execution_assumptions,
            stop_loss_bps=stop_loss_bps,
            take_profit_bps=take_profit_bps,
            max_holding_seconds=max_holding_seconds,
            min_trades_train=15,
            min_trades_val=5,
            optuna_trials=optuna_trials,
            seed=seed + fold_idx,
        )

        # Select ONLY based on internal validation (strictly before looking at forward window!)
        selected = None
        for st in res["strategies"]:
            if st.val_metrics["trade_count"] >= 5 and st.val_metrics["avg_net_return_bps"] > 0.0:
                selected = st
                break

        fwd_df = dataset_df[te_idx.tolist()]
        if selected is not None:
            ret_col = "long_net_return_bps" if selected.direction == "LONG" else "short_net_return_bps"
            mask = evaluate_rule_mask(fwd_df, selected.entry_conditions)
            fwd_rets = fwd_df[ret_col].to_numpy()[mask]
            fwd_ts = fwd_df["timestamp"].to_numpy()[mask]
            oos_m = compute_trade_metrics(fwd_rets, fwd_ts, min_spacing_ms=min_spacing_ms, seed=seed)

            # Collect spaced OOS returns for cumulative curve
            valid = ~np.isnan(fwd_rets)
            r_v, t_v = fwd_rets[valid], fwd_ts[valid]
            last_t = -10**18
            for rv, tv in zip(r_v, t_v):
                if tv - last_t >= min_spacing_ms:
                    all_oos_returns.append(float(rv))
                    last_t = int(tv)
        else:
            oos_m = compute_trade_metrics(np.array([], dtype=np.float64))

        folds.append(
            {
                "fold_idx": fold_idx,
                "train_start_ts": win_start,
                "train_end_ts": cursor,
                "forward_start_ts": cursor,
                "forward_end_ts": cursor + fwd_ms,
                "selected_strategy": selected.strategy_name if selected else "NO_TRADE_DEPLOYED",
                "direction": selected.direction if selected else "NONE",
                "val_avg_net_bps": selected.val_metrics["avg_net_return_bps"] if selected else 0.0,
                "forward_oos_trades": oos_m["trade_count"],
                "forward_oos_win_rate": oos_m["win_rate"],
                "forward_oos_avg_net_bps": oos_m["avg_net_return_bps"],
                "forward_oos_total_net_bps": oos_m["total_net_return_bps"],
            }
        )
        fold_idx += 1
        cursor += fwd_ms

    overall_oos = compute_trade_metrics(np.asarray(all_oos_returns, dtype=np.float64), seed=seed)
    return {
        "mode": "multi_day_rolling" if span_hours >= 36.0 else "intraday_rolling_single_day",
        "dataset_span_hours": round(span_hours, 2),
        "train_hours": train_hours,
        "forward_minutes": forward_minutes,
        "n_folds": len(folds),
        "folds_deployed": sum(1 for f in folds if f["selected_strategy"] != "NO_TRADE_DEPLOYED"),
        "overall_oos_metrics": overall_oos,
        "folds": folds,
        "note": (
            "Executed true multi-day rolling forward validation."
            if span_hours >= 36.0
            else "Single-day dataset: executed intraday chronological rolling validation; download additional consecutive dates for 24h+ multi-day rolling."
        ),
    }
