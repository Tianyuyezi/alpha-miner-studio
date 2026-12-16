from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.alpha_discovery.discovery import discover_strategies, get_feature_columns
from src.alpha_discovery.rolling import run_rolling_strategy_discovery
from src.backtest_engine.backtest import EventDrivenBacktestEngine, run_stress_test_suite
from src.data_engine.cleaner import ingest_zip_to_parquet
from src.data_engine.downloader import download_binance_daily_trades, find_latest_available_dates
from src.feature_engine.features import build_causal_grid, compute_causal_features
from src.label_engine.labels import generate_triple_barrier_labels, mine_hard_negatives
from src.market_state.dynamics import (
    classify_market_regimes_series,
    cluster_pre_entry_trajectories,
    compute_state_transition_matrix,
)
from src.oracle_engine.oracle import (
    ExecutionCostModel,
    OracleTradeEngine,
    build_candidate_grid,
    run_cost_scenario_matrix,
)
from src.order_inference.inferrer import infer_orders, run_order_inference_sensitivity
from src.reporting.reports import (
    generate_market_analysis_report,
    generate_oracle_report,
    generate_performance_report,
    generate_reverse_analysis_report,
    generate_strategy_discovery_report,
)
from src.trade_engine.timeline import TradeArrays, concat_trade_arrays
from src.utils.config import (
    PerformanceTracker,
    get_code_version,
    hash_dict,
    load_config,
    resolve_path,
)
from src.utils.logging_utils import get_logger
from src.validation.splits import (
    purged_chronological_split,
    run_future_data_contamination_test,
    verify_split_integrity,
)


def run_pipeline(
    config_path: str | None = None,
    symbol: str | None = None,
    dates: list[str] | None = None,
    n_days: int = 1,
    market: str | None = None,
    force_download: bool = False,
    force_clean: bool = False,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    root = Path(cfg["_project_root"])
    log_file = resolve_path(cfg, cfg["data"]["experiments_dir"]) / "alpha_miner.log"
    logger = get_logger("alpha_miner.main", log_file=log_file)
    perf = PerformanceTracker()

    sym = symbol or cfg["data"]["symbol"]
    mkt = market or cfg["data"]["market"]
    dtype = cfg["data"]["data_type"]
    base_url = cfg["data"]["base_url"]
    seed = int(cfg["project"]["random_seed"])

    raw_dir = resolve_path(cfg, cfg["data"]["raw_dir"])
    proc_dir = resolve_path(cfg, cfg["data"]["processed_dir"])
    feat_dir = resolve_path(cfg, cfg["data"]["features_dir"])
    rep_dir = resolve_path(cfg, cfg["data"]["reports_dir"])
    exp_dir = resolve_path(cfg, cfg["data"]["experiments_dir"])
    for d in (raw_dir, proc_dir, feat_dir, rep_dir, exp_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Resolve target UTC date(s)
    if dates:
        target_dates = sorted(dates)
    elif cfg["data"].get("dates"):
        target_dates = sorted(cfg["data"]["dates"])
    elif cfg["data"].get("date"):
        target_dates = [str(cfg["data"]["date"])]
    else:
        target_dates = find_latest_available_dates(
            symbol=sym, market=mkt, data_type=dtype, base_url=base_url, count=n_days
        )

    logger.info("Starting Alpha Miner pipeline for %s (%s/%s) dates=%s", sym, mkt, dtype, target_dates)

    # Stage 1: Download & Clean real Binance Vision data
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    trade_parts: list[TradeArrays] = []
    quality_reports: list[dict[str, Any]] = []
    clean_parquets: list[str] = []
    for d_str in target_dates:
        dl = download_binance_daily_trades(
            symbol=sym,
            date_str=d_str,
            raw_dir=raw_dir,
            market=mkt,
            data_type=dtype,
            base_url=base_url,
            force=force_download,
        )
        ing = ingest_zip_to_parquet(
            zip_path=Path(dl["zip_path"]),
            processed_dir=proc_dir,
            symbol=sym,
            date_str=d_str,
            market=mkt,
            data_type=dtype,
            checksum_verified=dl["checksum_verified"],
            max_price_jump_pct=float(cfg["data"]["quality"]["max_price_jump_pct"]),
            max_gap_ms=int(cfg["data"]["quality"]["max_gap_ms"]),
            force=force_clean,
        )
        clean_parquets.append(ing["clean_parquet"])
        quality_reports.append(ing["quality_report"])
        trade_parts.append(TradeArrays.from_parquet(ing["clean_parquet"], symbol=sym, date=d_str))

    trades = concat_trade_arrays(trade_parts)
    date_label = target_dates[0] if len(target_dates) == 1 else f"{target_dates[0]}_to_{target_dates[-1]}"
    perf.record(
        "1_download_clean_load",
        t0,
        r0,
        rows_processed=trades.n_trades,
        notes=f"{len(target_dates)} day(s), checksum_ok={all(q['checksum_verified'] for q in quality_reports)}",
    )

    # Combine quality summary if multi-day
    primary_qr = dict(quality_reports[0])
    if len(quality_reports) > 1:
        primary_qr["date"] = date_label
        primary_qr["raw_row_count"] = sum(q["raw_row_count"] for q in quality_reports)
        primary_qr["clean_row_count"] = sum(q["clean_row_count"] for q in quality_reports)
        primary_qr["duplicate_trade_ids_removed"] = sum(q["duplicate_trade_ids_removed"] for q in quality_reports)
        primary_qr["start_timestamp_ms"] = min(q["start_timestamp_ms"] for q in quality_reports)
        primary_qr["end_timestamp_ms"] = max(q["end_timestamp_ms"] for q in quality_reports)
        primary_qr["span_hours"] = round(
            (primary_qr["end_timestamp_ms"] - primary_qr["start_timestamp_ms"]) / 3_600_000.0, 4
        )
        primary_qr["total_volume"] = sum(q["total_volume"] for q in quality_reports)
        primary_qr["total_notional"] = sum(q["total_notional"] for q in quality_reports)
        primary_qr["buy_notional"] = sum(q["buy_notional"] for q in quality_reports)
        primary_qr["sell_notional"] = sum(q["sell_notional"] for q in quality_reports)
        primary_qr["min_price"] = min(q["min_price"] for q in quality_reports)
        primary_qr["max_price"] = max(q["max_price"] for q in quality_reports)

    # Stage 2: Level-2 Order Inference + Sensitivity
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    oi_cfg = cfg["order_inference"]
    default_gap_ms = int(oi_cfg["default_gap_ms"])
    inferred_orders_df = infer_orders(
        trades,
        gap_ms=default_gap_ms,
        max_id_gap=int(oi_cfg["max_id_gap"]),
        max_price_change_bps=float(oi_cfg["max_price_change_bps"]),
    )
    order_sens = run_order_inference_sensitivity(
        trades,
        gaps_ms=[int(g) for g in oi_cfg["sensitivity_gaps_ms"]],
        max_id_gap=int(oi_cfg["max_id_gap"]),
        max_price_change_bps=float(oi_cfg["max_price_change_bps"]),
    )
    io_path = feat_dir / f"{sym}_{date_label}_inferred_orders_{default_gap_ms}ms.parquet"
    inferred_orders_df.write_parquet(io_path, compression="zstd")
    perf.record(
        "2_order_inference_and_sensitivity",
        t0,
        r0,
        rows_processed=trades.n_trades,
        notes=f"{inferred_orders_df.height:,} inferred orders at {default_gap_ms}ms + {len(order_sens)} gap sweeps",
    )

    # Stage 3: Level-3 Oracle Trade Engine (Modes A, B, C + Cost Scenarios)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    ex_cfg = cfg["execution"]
    cost_model = ExecutionCostModel(
        maker_fee_bps=float(ex_cfg["maker_fee_bps"]),
        taker_fee_bps=float(ex_cfg["taker_fee_bps"]),
        slippage_bps=float(ex_cfg["slippage_bps"]),
        latency_ms=int(ex_cfg["latency_ms"]),
        position_notional=float(ex_cfg["position_notional"]),
        leverage=float(ex_cfg["leverage"]),
        max_concurrent_positions=int(ex_cfg["max_concurrent_positions"]),
        funding_rate_8h_bps=float(ex_cfg["funding_rate_8h_bps"]),
        fee_mode=str(ex_cfg["fee_mode"]),
    )
    orc_cfg = cfg["oracle"]
    cand_ts = build_candidate_grid(trades, sample_interval_ms=int(orc_cfg["sample_interval_ms"]))
    oracle_engine = OracleTradeEngine(trades, cost_model)

    all_horizons_ms = [int(x) for x in orc_cfg["experimental_short_periods_ms"]] + [
        int(s) * 1000 for s in orc_cfg["holding_periods_seconds"]
    ]
    mode_a_res = oracle_engine.mode_a_fixed_holding_scan(cand_ts, all_horizons_ms)
    cost_scenario_rows = run_cost_scenario_matrix(
        trades,
        cand_ts,
        [10_000, 60_000, 300_000],
        orc_cfg["cost_scenarios"],
        cost_model,
    )
    lbl_cfg = cfg["labels"]
    mode_b_df = oracle_engine.mode_b_optimal_exit_scan(
        cand_ts,
        max_holding_ms=int(orc_cfg["primary_horizon_seconds"]) * 1000,
        target_bps=float(lbl_cfg["take_profit_bps"]),
        stop_bps=float(lbl_cfg["stop_loss_bps"]),
    )
    dp_total_bps, _, dp_df = oracle_engine.mode_c_global_optimal_path(
        cand_ts,
        max_holding_seconds=int(orc_cfg["dp_max_holding_seconds"]),
        cooldown_seconds=int(orc_cfg["dp_cooldown_seconds"]),
        min_net_return_bps=float(orc_cfg["dp_min_net_return_bps"]),
    )
    dp_path = feat_dir / f"{sym}_{date_label}_oracle_dp_trades.parquet"
    if dp_df.height > 0:
        dp_df.write_parquet(dp_path, compression="zstd")
    mode_b_path = feat_dir / f"{sym}_{date_label}_oracle_mode_b.parquet"
    mode_b_df.write_parquet(mode_b_path, compression="zstd")
    perf.record(
        "3_oracle_trade_engine",
        t0,
        r0,
        rows_processed=len(cand_ts),
        notes=f"Modes A/B/C; DP trades={dp_df.height:,}, DP ceiling={dp_total_bps:,.1f} bps",
    )

    # Stage 4 & 5: Causal 100ms Grid + Multi-Window Features + Market Regimes + Dynamics Clustering
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    f_cfg = cfg["features"]
    grid = build_causal_grid(
        trades,
        grid_ms=int(f_cfg["base_grid_ms"]),
        large_lookback_seconds=int(f_cfg["large_trade_lookback_seconds"]),
        large_quantile=float(f_cfg["large_trade_quantile"]),
        xlarge_quantile=float(f_cfg["xlarge_trade_quantile"]),
    )
    ds_step_ms = int(lbl_cfg["dataset_sample_interval_seconds"]) * 1000
    eval_ts = build_candidate_grid(trades, sample_interval_ms=ds_step_ms)
    # Require at least 10 minutes of causal history before first sample (clean 600s windows!)
    eval_ts = eval_ts[eval_ts >= trades.start_ts + 600_000]
    windows_ms = [int(w) for w in f_cfg["feature_windows_ms"]]

    features_df = compute_causal_features(
        trades=trades,
        eval_ts_ms=eval_ts,
        windows_ms=windows_ms,
        inferred_orders_df=inferred_orders_df,
        inferred_gap_ms=default_gap_ms,
        grid_ms=int(f_cfg["base_grid_ms"]),
        large_lookback_seconds=int(f_cfg["large_trade_lookback_seconds"]),
        grid_state=grid,
        eps=float(f_cfg["epsilon"]),
    )
    regimes = classify_market_regimes_series(features_df)
    features_df = features_df.with_columns(pl.Series("market_regime", regimes.tolist()))
    trans_mat = compute_state_transition_matrix(regimes)
    perf.record(
        "4_causal_features_and_regimes",
        t0,
        r0,
        rows_processed=features_df.height,
        notes=f"{features_df.width} columns across {len(windows_ms)} causal windows",
    )

    # Stage 6: Full Timeline Triple Barrier Labels + Overlap Weights + Hard Negatives
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    labels_df = generate_triple_barrier_labels(
        trades=trades,
        decision_ts_ms=eval_ts,
        cost_model=cost_model,
        take_profit_bps=float(lbl_cfg["take_profit_bps"]),
        stop_loss_bps=float(lbl_cfg["stop_loss_bps"]),
        max_holding_seconds=int(lbl_cfg["max_holding_seconds"]),
    )
    dataset_df = features_df.join(labels_df, on="timestamp", how="inner")
    dataset_path = feat_dir / f"{sym}_{date_label}_dataset.parquet"
    dataset_df.write_parquet(dataset_path, compression="zstd")

    # Purged chronological split BEFORE hard-negative mining and strategy discovery
    disc_cfg = cfg["discovery"]
    split = purged_chronological_split(
        timestamps_ms=dataset_df["timestamp"].to_numpy(),
        label_end_ts_ms=dataset_df["label_end_time"].to_numpy(),
        train_ratio=float(disc_cfg["train_ratio"]),
        val_ratio=float(disc_cfg["val_ratio"]),
        embargo_seconds=int(disc_cfg["embargo_seconds"]),
    )
    split_check = verify_split_integrity(
        split,
        dataset_df["timestamp"].to_numpy(),
        dataset_df["label_end_time"].to_numpy(),
    )
    if not split_check["passed"]:
        raise RuntimeError(f"Split integrity check failed: {split_check['errors']}")

    # Hard negative mining strictly on training fold
    train_df = dataset_df[split.train_indices.tolist()]
    feat_cols = get_feature_columns(dataset_df)
    hn_long = mine_hard_negatives(train_df, feat_cols, side="LONG", k_neighbors=int(lbl_cfg["hard_negative_k"]))
    hn_short = mine_hard_negatives(train_df, feat_cols, side="SHORT", k_neighbors=int(lbl_cfg["hard_negative_k"]))

    # Pre-entry 10-minute trajectory clustering on training fold
    dyn_cfg = cfg["dynamics"]
    tr_valid_l = train_df.filter(pl.col("long_net_return_bps").is_not_nan())
    dyn_cluster = cluster_pre_entry_trajectories(
        grid=grid,
        entry_timestamps_ms=tr_valid_l["timestamp"].to_numpy(),
        net_returns_bps=tr_valid_l["long_net_return_bps"].to_numpy(),
        lookback_seconds=int(dyn_cfg["lookback_seconds"]),
        bucket_seconds=30,
        n_clusters=int(dyn_cfg["n_clusters"]),
        max_samples=int(dyn_cfg["dtw_max_samples"]),
        random_seed=seed,
    )
    perf.record(
        "5_labels_dynamics_hard_negatives",
        t0,
        r0,
        rows_processed=dataset_df.height,
        notes=f"train={len(split.train_indices)}, val={len(split.val_indices)}, test={len(split.test_indices)}, purged={split.purged_train_count + split.purged_val_count}",
    )

    # Automated Future Data Contamination Audit on real trade slice!
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    probe_ts = int(eval_ts[len(eval_ts) // 2])
    # Slice a 25-minute real-data window around probe_ts so full 600s history + future mutation runs fast
    sub_trades = trades.slice_time_range(probe_ts - 1_200_000, probe_ts + 300_000)
    contam_res = run_future_data_contamination_test(
        trades=sub_trades,
        probe_ts_ms=probe_ts,
        windows_ms=windows_ms,
        inferred_gap_ms=default_gap_ms,
    )
    if not contam_res["passed"]:
        raise RuntimeError(f"CRITICAL: Future data leakage detected! {contam_res['leaked_columns'][:5]}")
    perf.record(
        "6_future_contamination_audit",
        t0,
        r0,
        rows_processed=sub_trades.n_trades,
        notes=f"PASSED={contam_res['passed']}, checked={contam_res['features_checked']} features",
    )

    # Stage 7: Automated Strategy Discovery (Single-factor, Motif Optuna, Tree Rules, LightGBM)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    exec_assump = {
        "taker_fee_bps": cost_model.taker_fee_bps,
        "maker_fee_bps": cost_model.maker_fee_bps,
        "slippage_bps_per_side": cost_model.slippage_bps,
        "latency_ms": cost_model.latency_ms,
        "round_trip_cost_bps": cost_model.total_cost_bps(holding_ms=int(lbl_cfg["max_holding_seconds"]) * 1000),
        "fee_mode": cost_model.fee_mode,
        "position_notional": cost_model.position_notional,
    }
    discovery_res = discover_strategies(
        dataset_df=dataset_df,
        split=split,
        execution_assumptions=exec_assump,
        stop_loss_bps=float(lbl_cfg["stop_loss_bps"]),
        take_profit_bps=float(lbl_cfg["take_profit_bps"]),
        max_holding_seconds=int(lbl_cfg["max_holding_seconds"]),
        min_trades_train=int(disc_cfg["min_trades_train"]),
        min_trades_val=int(disc_cfg["min_trades_val"]),
        optuna_trials=int(disc_cfg["optuna_trials"]),
        seed=seed,
    )
    perf.record(
        "7_alpha_discovery",
        t0,
        r0,
        rows_processed=dataset_df.height,
        notes=f"candidates={discovery_res['total_candidates']}, passed_oos={discovery_res['passed_oos_count']}",
    )

    # Stage 8: Rolling Strategy Discovery (Intraday or Multi-day)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    roll_cfg = cfg["rolling"]
    span_h = (trades.end_ts - trades.start_ts) / 3_600_000.0
    train_h = 24.0 if span_h >= 36.0 else float(roll_cfg["intraday_train_hours"])
    fwd_m = 60.0 if span_h >= 36.0 else float(roll_cfg["intraday_forward_minutes"])
    rolling_res = run_rolling_strategy_discovery(
        dataset_df=dataset_df,
        execution_assumptions=exec_assump,
        train_hours=train_h,
        forward_minutes=fwd_m,
        embargo_seconds=int(disc_cfg["embargo_seconds"]),
        stop_loss_bps=float(lbl_cfg["stop_loss_bps"]),
        take_profit_bps=float(lbl_cfg["take_profit_bps"]),
        max_holding_seconds=int(lbl_cfg["max_holding_seconds"]),
        optuna_trials=15,
        seed=seed,
    )
    perf.record(
        "8_rolling_forward_discovery",
        t0,
        r0,
        rows_processed=rolling_res["n_folds"],
        notes=f"mode={rolling_res['mode']}, folds={rolling_res['n_folds']}",
    )

    # Stage 9: Independent Event-Driven Backtest + Stress Tests on best validation candidate (evaluated on Test period!)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    bt_cfg = cfg["backtest"]
    backtest_res = None
    stress_rows: list[dict[str, Any]] = []
    if discovery_res["strategies"]:
        # Always pick strictly by validation rank (index 0), NEVER by test rank!
        best_val_strat = discovery_res["strategies"][0]
        bt_engine = EventDrivenBacktestEngine(
            trades=trades,
            cost_model=cost_model,
            initial_capital=float(bt_cfg["initial_capital"]),
            cooldown_seconds=int(bt_cfg["cooldown_seconds"]),
        )
        backtest_res = bt_engine.run_strategy(
            strategy=best_val_strat,
            features_df=dataset_df,
            start_ts_ms=split.test_start_ts,
            end_ts_ms=split.test_end_ts,
            seed=seed,
        )
        stress_rows = run_stress_test_suite(
            trades=trades,
            strategy=best_val_strat,
            features_df=dataset_df,
            base_cost=cost_model,
            start_ts_ms=split.test_start_ts,
            end_ts_ms=split.test_end_ts,
            initial_capital=float(bt_cfg["initial_capital"]),
            cooldown_seconds=int(bt_cfg["cooldown_seconds"]),
            stress_cfg=bt_cfg["stress_tests"],
            seed=seed,
        )
    perf.record(
        "9_event_driven_backtest_and_stress",
        t0,
        r0,
        rows_processed=len(split.test_indices),
        notes=f"stress_cases={len(stress_rows)}",
    )

    # Stage 10: Generate Research Reports & Experiment Artifact Bundle
    experiment_meta = {
        "symbol": sym,
        "market": mkt,
        "data_type": dtype,
        "date": date_label,
        "dates": target_dates,
        "clean_trade_count": trades.n_trades,
        "code_version": get_code_version(root),
        "config_hash": hash_dict(cfg),
        "random_seed": seed,
        "latency_ms": cost_model.latency_ms,
        "round_trip_cost_bps": cost_model.total_cost_bps(holding_ms=int(lbl_cfg["max_holding_seconds"]) * 1000),
        "clean_parquets": clean_parquets,
        "dataset_parquet": str(dataset_path),
        "inferred_orders_parquet": str(io_path),
        "oracle_dp_parquet": str(dp_path),
        "oracle_mode_b_parquet": str(mode_b_path),
    }

    r1 = generate_market_analysis_report(rep_dir, primary_qr, order_sens, dataset_df, regimes, trans_mat, experiment_meta)
    r2 = generate_oracle_report(rep_dir, mode_a_res["summary"], cost_scenario_rows, mode_b_df, dp_total_bps, dp_df, experiment_meta)
    r3 = generate_reverse_analysis_report(rep_dir, dp_df, dataset_df, grid, dyn_cluster, hn_long, hn_short)
    r4 = generate_strategy_discovery_report(
        rep_dir, discovery_res, backtest_res, stress_rows, rolling_res, contam_res, split_check, experiment_meta
    )
    perf_dict = perf.to_dict()
    r5 = generate_performance_report(rep_dir, perf_dict, experiment_meta)

    # Persist machine-readable summary for Streamlit workbench & reproducibility
    bundle = {
        "experiment_meta": experiment_meta,
        "quality_report": primary_qr,
        "order_sensitivity": order_sens,
        "oracle_mode_a_summary": mode_a_res["summary"],
        "cost_scenarios": cost_scenario_rows,
        "dp_total_net_bps": dp_total_bps,
        "dp_trade_count": dp_df.height,
        "regime_transitions": trans_mat,
        "dynamics_clustering": dyn_cluster,
        "hard_negatives_long": {k: v for k, v in hn_long.items() if k != "hard_negative_timestamps"},
        "hard_negatives_short": {k: v for k, v in hn_short.items() if k != "hard_negative_timestamps"},
        "contamination_test": contam_res,
        "split_integrity": split_check,
        "single_factor_long": discovery_res["single_factor_long"][:30],
        "single_factor_short": discovery_res["single_factor_short"][:30],
        "strategies": [s.to_dict() for s in discovery_res["strategies"]],
        "passed_oos_count": discovery_res["passed_oos_count"],
        "lgbm_benchmark": discovery_res["lgbm_benchmark"],
        "backtest_result": backtest_res,
        "stress_tests": stress_rows,
        "rolling_result": rolling_res,
        "performance": perf_dict,
        "report_paths": [str(r1), str(r2), str(r3), str(r4), str(r5)],
    }
    bundle_path = exp_dir / f"experiment_{sym}_{date_label}.json"
    bundle_path.write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    (exp_dir / "latest_experiment.json").write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")

    logger.info("Alpha Miner pipeline complete! Reports written to %s", rep_dir)
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Alpha Miner — High-Frequency Tick Reverse-Analysis Engine")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--symbol", type=str, default=None, help="Trading pair symbol, e.g. BTCUSDT")
    parser.add_argument("--market", type=str, default=None, help="Market type: futures_um | futures_cm | spot")
    parser.add_argument("--dates", nargs="*", default=None, help="Explicit UTC date(s) YYYY-MM-DD")
    parser.add_argument("--n-days", type=int, default=1, help="Number of latest complete UTC days to fetch")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-clean", action="store_true")
    parser.add_argument("--download-only", action="store_true", help="Only download and checksum-verify raw zip(s)")
    args = parser.parse_args()

    if args.download_only:
        cfg = load_config(args.config)
        sym = args.symbol or cfg["data"]["symbol"]
        mkt = args.market or cfg["data"]["market"]
        dtype = cfg["data"]["data_type"]
        base_url = cfg["data"]["base_url"]
        raw_dir = resolve_path(cfg, cfg["data"]["raw_dir"])
        target_dates = (
            sorted(args.dates)
            if args.dates
            else find_latest_available_dates(symbol=sym, market=mkt, data_type=dtype, base_url=base_url, count=args.n_days)
        )
        for d_str in target_dates:
            info = download_binance_daily_trades(
                symbol=sym,
                date_str=d_str,
                raw_dir=raw_dir,
                market=mkt,
                data_type=dtype,
                base_url=base_url,
                force=args.force_download,
            )
            print(json.dumps(info, indent=2))
        return

    res = run_pipeline(
        config_path=args.config,
        symbol=args.symbol,
        dates=args.dates,
        n_days=args.n_days,
        market=args.market,
        force_download=args.force_download,
        force_clean=args.force_clean,
    )
    print(f"\n=== Alpha Miner Run Complete ===")
    print(f"Symbol/Date: {res['experiment_meta']['symbol']} / {res['experiment_meta']['date']}")
    print(f"Clean Trades: {res['experiment_meta']['clean_trade_count']:,}")
    print(f"DP Oracle Trades: {res['dp_trade_count']:,} | DP Theoretical Ceiling: {res['dp_total_net_bps']:,.2f} bps")
    print(f"Future Contamination Test Passed: {res['contamination_test']['passed']}")
    print(f"Strategies Passed Strict OOS: {res['passed_oos_count']} / {len(res['strategies'])}")
    print(f"Reports: {', '.join(res['report_paths'])}")


if __name__ == "__main__":
    main()
