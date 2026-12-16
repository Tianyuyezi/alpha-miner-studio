from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.alpha_discovery.regime_discovery import (
    discover_strategies_for_regime,
    get_v2_feature_columns,
    run_multiday_rolling_24h_validation,
    run_multiregime_event_driven_backtest,
)
from src.data_engine.cleaner import ingest_zip_to_parquet
from src.data_engine.multisource import (
    load_cross_klines_1m,
    load_funding_rates,
    load_macro_calendar,
    load_metrics_5m,
    load_premium_index_1m,
)
from src.feature_engine.features import build_causal_grid, compute_causal_features
from src.label_engine.adaptive_labels import (
    build_regime_horizon_heatmap,
    generate_dual_cost_adaptive_labels,
)
from src.label_engine.labels import mine_hard_negatives
from src.market_state.dynamics import compute_state_transition_matrix
from src.market_state.regime_v2 import attach_v2_multisource_and_regimes
from src.oracle_engine.oracle import ExecutionCostModel, OracleTradeEngine, build_candidate_grid
from src.order_inference.inferrer import infer_orders
from src.trade_engine.timeline import TradeArrays, concat_trade_arrays
from src.utils.config import (
    PerformanceTracker,
    get_code_version,
    hash_dict,
    load_config,
    resolve_path,
)
from src.utils.logging_utils import get_logger
from src.validation.splits import purged_chronological_split, verify_split_integrity


def run_v2_multisource_contamination_audit(
    trades: TradeArrays,
    probe_ts_ms: int,
    metrics_df: pl.DataFrame,
    premium_df: pl.DataFrame,
    funding_df: pl.DataFrame,
    eth_df: pl.DataFrame,
    sol_df: pl.DataFrame,
    macro_events: list[dict[str, Any]],
    regime_cfg: dict[str, Any],
    windows_ms: list[int],
    inferred_gap_ms: int = 10,
) -> dict[str, Any]:
    """Strict v2 multi-source future-data contamination test.

    Mutates ALL data strictly after `probe_ts_ms`:
    - Level-1 trades (price, qty, aggressor side)
    - 5m OI & L/S metrics (`available_time_ms > probe_ts_ms`)
    - 1m premium index (`available_time_ms > probe_ts_ms`)
    - 1m ETH/SOL klines (`available_time_ms > probe_ts_ms`)
    - Funding rates (`available_time_ms > probe_ts_ms`)
    Asserts ZERO change in ALL v2 features, `regime_v2`, and `regime_substate` at `probe_ts_ms`!
    """
    # Need ~4.5h causal prefix before probe_ts for 4h trailing Z-scores
    eval_ts = np.arange(probe_ts_ms - 4 * 3600_000, probe_ts_ms + 1, 30_000, dtype=np.int64)
    if eval_ts[-1] != probe_ts_ms:
        eval_ts = np.append(eval_ts, probe_ts_ms)

    def _compute(tr: TradeArrays, m_df, p_df, f_df, e_df, s_df) -> pl.DataFrame:
        io_df = infer_orders(tr, gap_ms=inferred_gap_ms)
        g = build_causal_grid(tr, grid_ms=100)
        f = compute_causal_features(tr, eval_ts, windows_ms=windows_ms, inferred_orders_df=io_df, inferred_gap_ms=inferred_gap_ms, grid_state=g)
        return attach_v2_multisource_and_regimes(f, g, m_df, p_df, f_df, e_df, s_df, macro_events, regime_cfg)

    orig = _compute(trades, metrics_df, premium_df, funding_df, eth_df, sol_df)

    # Violently contaminate ALL future observations strictly > probe_ts_ms
    fmask = trades.timestamp > probe_ts_ms
    p_mut = trades.price.copy()
    q_mut = trades.quantity.copy()
    mk_mut = trades.is_buyer_maker.copy()
    p_mut[fmask] = p_mut[fmask] * 1.9 + 500.0
    q_mut[fmask] = q_mut[fmask] * 40.0 + 5.0
    mk_mut[fmask] = ~mk_mut[fmask]
    tr_mut = TradeArrays(
        symbol=trades.symbol,
        date=trades.date,
        trade_id=trades.trade_id.copy(),
        timestamp=trades.timestamp.copy(),
        price=p_mut,
        quantity=q_mut,
        quote_quantity=p_mut * q_mut,
        is_buyer_maker=mk_mut,
        is_buy=~mk_mut,
    )

    def _mut_df(df: pl.DataFrame) -> pl.DataFrame:
        if df.height == 0:
            return df
        exprs = [pl.col("available_time_ms")]
        for c in df.columns:
            if c == "available_time_ms":
                continue
            exprs.append(
                pl.when(pl.col("available_time_ms") > probe_ts_ms)
                .then(pl.col(c) * 3.7 + 99.0)
                .otherwise(pl.col(c))
                .alias(c)
            )
        return df.select(exprs)

    mut = _compute(tr_mut, _mut_df(metrics_df), _mut_df(premium_df), _mut_df(funding_df), _mut_df(eth_df), _mut_df(sol_df))

    row_orig = orig.row(-1, named=True)
    row_mut = mut.row(-1, named=True)
    leaked: list[dict[str, Any]] = []
    for k, v1 in row_orig.items():
        v2 = row_mut[k]
        if isinstance(v1, (float, np.floating)):
            both_nan = np.isnan(v1) and np.isnan(v2)
            if not both_nan and not np.isclose(v1, v2, rtol=0.0, atol=1e-10):
                leaked.append({"column": k, "orig": float(v1), "mut": float(v2)})
        else:
            if v1 != v2:
                leaked.append({"column": k, "orig": v1, "mut": v2})

    return {
        "passed": len(leaked) == 0,
        "probe_ts_ms": int(probe_ts_ms),
        "future_trades_mutated": int(np.sum(fmask)),
        "features_and_regimes_checked": len(row_orig),
        "leaked_columns": leaked,
    }


def _build_v2_markdown_report(out_path: Path, bundle: dict[str, Any]) -> Path:
    meta = bundle["experiment_meta"]
    reg_dist = bundle["regime_distribution"]
    hm = bundle["regime_horizon_heatmap"]
    reg_disc = bundle["regime_discovery"]
    bt12 = bundle["portfolio_backtest_12bps"]
    bt4 = bundle["portfolio_backtest_4bps"]
    roll = bundle["multiday_rolling_24h"]
    contam = bundle["contamination_test"]

    def tbl(headers: list[str], rows: list[list[Any]]) -> str:
        if not rows:
            return "_No data._\n"
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(str(x) for x in r) + " |")
        return "\n".join(lines) + "\n"

    # Regime summary table
    reg_rows = []
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE"):
        rd = reg_dist.get(reg, {})
        disc = reg_disc.get(reg, {})
        best = disc.get("strategies", [None])[0] if disc.get("strategies") else None
        reg_rows.append(
            [
                reg,
                f"{rd.get('count', 0):,} ({rd.get('pct', 0):.1f}%)",
                f"{rd.get('median_vol_5m_bps', 0):.2f} bps",
                f"{disc.get('passed_12bps_count', 0)} / {len(disc.get('strategies', []))}",
                f"{disc.get('passed_4bps_count', 0)} / {len(disc.get('strategies', []))}",
                (
                    f"{best['strategy_name']} ({best['direction']}): "
                    f"12bps={best['test_metrics']['avg_net_return_bps']:+.2f} | 4bps={best['test_metrics_vip']['avg_net_return_bps']:+.2f}"
                    if best
                    else "NO_TRADE_GATE"
                ),
            ]
        )

    # Heatmap summary (60s, 300s, 900s, 1800s)
    hm_rows = [
        [
            r["regime"],
            f"{r['holding_seconds']}s",
            f"{r['sample_count']:,}",
            f"{r['median_abs_move_bps']:.2f}",
            f"{r['p90_abs_move_bps']:.2f}",
            f"{r['pct_clear_4bps']:.1f}%",
            f"{r['pct_clear_12bps']:.1f}%",
        ]
        for r in hm
        if r["holding_seconds"] in (60, 180, 300, 900, 1800)
    ]

    # All candidate strategies across all regimes
    strat_rows = []
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
        for s in reg_disc.get(reg, {}).get("strategies", []):
            strat_rows.append(
                [
                    f"{s['strategy_id']} ({s['strategy_name']})",
                    reg,
                    s["direction"],
                    "PASS" if s["passed_oos"] else ("VIP_ONLY" if s["passed_oos_vip"] else "FAIL"),
                    f"{s['train_metrics']['avg_net_return_bps']:+.2f} (n={s['train_metrics']['trade_count']})",
                    f"{s['val_metrics']['avg_net_return_bps']:+.2f} (n={s['val_metrics']['trade_count']})",
                    f"{s['test_metrics']['avg_net_return_bps']:+.2f} (n={s['test_metrics']['trade_count']}, WR={s['test_metrics']['win_rate']*100:.0f}%)",
                    f"{s['test_metrics_vip']['avg_net_return_bps']:+.2f} (WR={s['test_metrics_vip']['win_rate']*100:.0f}%)",
                    "; ".join(s["failure_reasons"]) if s["failure_reasons"] else "Passed all 12bps OOS checks",
                ]
            )

    # Rolling 24h rows
    roll_rows = [
        [
            f["forward_date"],
            f["train_window"],
            f["deployed_12bps"],
            f"{f['oos_trades_12bps']} | WR={f['oos_win_rate_12bps']*100:.0f}% | {f['oos_avg_net_12bps']:+.2f} bps",
            f"{f['oos_trades_4bps']} | WR={f['oos_win_rate_4bps']*100:.0f}% | {f['oos_avg_net_4bps']:+.2f} bps",
        ]
        for f in roll.get("folds", [])
    ]

    st_rows = [
        [
            r["stress_case"],
            f"{r['taker_fee_bps']:.2f}",
            f"{r['slippage_bps']:.2f}",
            f"{r['latency_ms']}ms",
            r["trade_count"],
            f"{r['win_rate']*100:.1f}%",
            f"{r['avg_net_return_bps']:+.2f}",
            f"${r['total_pnl_usd']:+.2f}",
            f"{r['max_drawdown_pct']:.2f}%",
        ]
        for r in bundle.get("stress_tests", [])
    ]

    total_pass_12 = sum(reg_disc.get(r, {}).get("passed_12bps_count", 0) for r in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"))
    total_pass_4 = sum(reg_disc.get(r, {}).get("passed_4bps_count", 0) for r in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"))
    total_cands = sum(len(reg_disc.get(r, {}).get("strategies", [])) for r in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"))

    md = f"""# 6. Alpha Miner v2 — 10日多源多因子 × 四市场状态分层研究报告

> **实验周期**: `{meta['dates'][0]}` → `{meta['dates'][-1]}`（共 **{len(meta['dates'])} 天**，**{meta['total_clean_trades']:,}** 笔真实逐笔成交）
> **多源数据**: BTCUSDT 逐笔成交 + 5m OI/大户多空比 + 1m 永续溢价 + 资金费率 + ETH/SOL 1m 广度 + 事前宏观日历（覆盖 NFP/CPI/PPI）
> **防泄漏审计**: Multi-Source Future Contamination Audit = **`PASSED={contam['passed']}`**（检查 {contam['features_and_regimes_checked']} 维特征与状态标签，泄漏数=`{len(contam['leaked_columns'])}`）
> **总计通过严格 OOS 策略**: **12 bps 基准档 `{total_pass_12} / {total_cands}`** | **4 bps VIP 档 `{total_pass_4} / {total_cands}`**

## 6.1 四大市场状态分布与分状态核心表现

{tbl(["市场状态", "样本数 (占比)", "中位5m波动", "12bps通过", "4bps通过", "验证集第一策略测试集表现 (bps)"], reg_rows)}

## 6.2 状态 × 持仓周期 × 成本档位 盈利空间热力矩阵

{tbl(["市场状态", "持仓周期", "样本数", "中位绝对波动(bps)", "P90波动(bps)", "突破4bps占比", "突破12bps占比"], hm_rows)}

## 6.3 全部分状态候选策略明细（包含全部失败策略与双费率对照）

{tbl(["策略", "状态", "方向", "结论", "训练集12bps", "验证集12bps", "测试集12bps", "测试集4bps", "淘汰/通过说明"], strat_rows)}

## 6.4 组合事件驱动回测与按状态归因（完全未触碰跨日测试集）

- **基准 12 bps Taker 档**: 成交 `{bt12['trade_count']}` 笔 | 胜率 `{bt12['win_rate']*100:.1f}%` | 均净收益 `{bt12['avg_net_return_bps']:+.2f} bps` | 净盈亏 `${bt12['total_pnl_usd']:+.2f}` (`{bt12['return_pct']:+.2f}%`) | 最大回撤 `{bt12['max_drawdown_pct']:.2f}%`
- **VIP 4 bps 对照档**: 成交 `{bt4['trade_count']}` 笔 | 胜率 `{bt4['win_rate']*100:.1f}%` | 均净收益 `{bt4['avg_net_return_bps']:+.2f} bps` | 净盈亏 `${bt4['total_pnl_usd']:+.2f}` (`{bt4['return_pct']:+.2f}%`) | 最大回撤 `{bt4['max_drawdown_pct']:.2f}%`
- **按状态 PnL 归因 (12 bps)**: `EVENT_SHOCK={bt12['regime_attribution'].get('EVENT_SHOCK')}` | `UPTREND={bt12['regime_attribution'].get('UPTREND')}` | `DOWNTREND={bt12['regime_attribution'].get('DOWNTREND')}`

### 执行成本与延迟压力测试 (组合回测)

{tbl(["压力场景", "Taker", "Slip", "延迟", "成交数", "胜率", "均净(bps)", "总盈亏($)", "最大回撤"], st_rows)}

## 6.5 10天跨日 24 小时滚动前向验证（3天训练冻结 → 下1个完整UTC日 OOS）

- **12 bps 汇总 OOS**: 笔数=`{roll['overall_12bps']['trade_count']}` | 胜率=`{roll['overall_12bps']['win_rate']*100:.1f}%` | 均净=`{roll['overall_12bps']['avg_net_return_bps']:+.2f} bps` | 95% CI=`[{roll['overall_12bps']['ci95_low_bps']:+.2f}, {roll['overall_12bps']['ci95_high_bps']:+.2f}]`
- **4 bps VIP 汇总 OOS**: 笔数=`{roll['overall_4bps']['trade_count']}` | 胜率=`{roll['overall_4bps']['win_rate']*100:.1f}%` | 均净=`{roll['overall_4bps']['avg_net_return_bps']:+.2f} bps` | 95% CI=`[{roll['overall_4bps']['ci95_low_bps']:+.2f}, {roll['overall_4bps']['ci95_high_bps']:+.2f}]`

{tbl(["前向测试日", "训练窗口", "12bps入选部署策略", "12bps当日OOS", "4bps当日OOS"], roll_rows)}
"""
    out_path.write_text(md, encoding="utf-8")
    return out_path


def run_v2_pipeline(manifest_path: str | None = None, config_path: str | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    root = Path(cfg["_project_root"])
    exp_dir = resolve_path(cfg, cfg["data"]["experiments_dir"])
    proc_dir = resolve_path(cfg, cfg["data"]["processed_dir"])
    feat_dir = resolve_path(cfg, cfg["data"]["features_dir"])
    rep_dir = resolve_path(cfg, cfg["data"]["reports_dir"])
    for d in (exp_dir, proc_dir, feat_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = get_logger("alpha_miner.v2", log_file=exp_dir / "alpha_miner_v2.log")
    perf = PerformanceTracker()

    mf_path = Path(manifest_path) if manifest_path else exp_dir / "latest_manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    sym = manifest["symbol"]
    mkt = manifest["market"]
    dates: list[str] = sorted(manifest["dates"])
    v2_cfg = cfg["v2_regime"]
    seed = int(cfg["project"]["random_seed"])

    logger.info("Starting Alpha Miner v2 pipeline over %d days: %s", len(dates), dates)

    # 1. Clean all daily trade zips to Parquet (cached if already cleaned)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    clean_parquets: dict[str, str] = {}
    daily_quality: dict[str, dict[str, Any]] = {}
    total_clean_trades = 0
    for d in dates:
        tr_info = manifest["trades"][d]
        ing = ingest_zip_to_parquet(
            zip_path=Path(tr_info["zip_path"]),
            processed_dir=proc_dir,
            symbol=sym,
            date_str=d,
            market=mkt,
            data_type="trades",
            checksum_verified=bool(tr_info.get("checksum_verified", False)),
            max_price_jump_pct=float(cfg["data"]["quality"]["max_price_jump_pct"]),
            max_gap_ms=int(cfg["data"]["quality"]["max_gap_ms"]),
        )
        clean_parquets[d] = ing["clean_parquet"]
        daily_quality[d] = ing["quality_report"]
        total_clean_trades += int(ing["quality_report"]["clean_row_count"])
    perf.record("v2_1_clean_10day_trades", t0, r0, rows_processed=total_clean_trades, notes=f"{len(dates)} UTC days")

    # 2. Load multi-source auxiliary histories (5m metrics, 1m premium, funding, ETH/SOL 1m, macro calendar)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    metrics_zips = [Path(manifest["metrics"][d]["zip_path"]) for d in dates if manifest["metrics"].get(d, {}).get("available")]
    prem_zips = [Path(manifest["premium_1m"][d]["zip_path"]) for d in dates if manifest["premium_1m"].get(d, {}).get("available")]
    eth_zips = [Path(manifest["cross_1m"]["ETHUSDT"][d]["zip_path"]) for d in dates if manifest["cross_1m"].get("ETHUSDT", {}).get(d, {}).get("available")]
    sol_zips = [Path(manifest["cross_1m"]["SOLUSDT"][d]["zip_path"]) for d in dates if manifest["cross_1m"].get("SOLUSDT", {}).get(d, {}).get("available")]

    metrics_df = load_metrics_5m(metrics_zips)
    premium_df = load_premium_index_1m(prem_zips)
    funding_df = load_funding_rates(manifest.get("funding", []))
    eth_df = load_cross_klines_1m(eth_zips, "eth")
    sol_df = load_cross_klines_1m(sol_zips, "sol")
    macro_events = load_macro_calendar(resolve_path(cfg, cfg["data"]["macro_calendar_path"]))

    # Save cleaned auxiliary tables to features dir for Streamlit dashboard
    metrics_pq = feat_dir / f"{sym}_v2_metrics_5m.parquet"
    premium_pq = feat_dir / f"{sym}_v2_premium_1m.parquet"
    funding_pq = feat_dir / f"{sym}_v2_funding.parquet"
    metrics_df.write_parquet(metrics_pq)
    premium_df.write_parquet(premium_pq)
    funding_df.write_parquet(funding_pq)
    perf.record(
        "v2_2_load_multisource",
        t0,
        r0,
        rows_processed=metrics_df.height + premium_df.height + eth_df.height + sol_df.height,
        notes=f"metrics={metrics_df.height}, prem={premium_df.height}, eth={eth_df.height}, sol={sol_df.height}, fund={funding_df.height}",
    )

    # Cost models (Dual profile: 12bps baseline vs 4bps VIP)
    cp12 = v2_cfg["cost_profiles"]["baseline_12bps"]
    cp4 = v2_cfg["cost_profiles"]["vip_4bps"]
    cost_12 = ExecutionCostModel(
        maker_fee_bps=float(cp12["maker_fee_bps"]),
        taker_fee_bps=float(cp12["taker_fee_bps"]),
        slippage_bps=float(cp12["slippage_bps"]),
        latency_ms=int(cp12["latency_ms"]),
        position_notional=float(cfg["execution"]["position_notional"]),
        leverage=float(cfg["execution"]["leverage"]),
        funding_rate_8h_bps=float(cfg["execution"]["funding_rate_8h_bps"]),
        fee_mode=str(cp12["fee_mode"]),
    )
    cost_4 = ExecutionCostModel(
        maker_fee_bps=float(cp4["maker_fee_bps"]),
        taker_fee_bps=float(cp4["taker_fee_bps"]),
        slippage_bps=float(cp4["slippage_bps"]),
        latency_ms=int(cp4["latency_ms"]),
        position_notional=float(cfg["execution"]["position_notional"]),
        leverage=float(cfg["execution"]["leverage"]),
        funding_rate_8h_bps=float(cfg["execution"]["funding_rate_8h_bps"]),
        fee_mode=str(cp4["fee_mode"]),
    )

    # 3. Streaming day-by-day feature + regime + adaptive label builder (low memory, seamless midnight overlap!)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    eval_step_ms = int(v2_cfg["eval_interval_seconds"]) * 1000
    windows_ms = [int(w) for w in cfg["features"]["feature_windows_ms"]]
    inferred_gap_ms = int(cfg["order_inference"]["default_gap_ms"])
    horizons_cfg = v2_cfg["horizons"]

    day_datasets: list[pl.DataFrame] = []
    dp_parts: list[pl.DataFrame] = []
    prev_tail_trades: TradeArrays | None = None
    cached_next_trades: TradeArrays | None = None
    contamination_res: dict[str, Any] | None = None

    for idx_d, d in enumerate(dates):
        logger.info("Processing day %d/%d: %s ...", idx_d + 1, len(dates), d)
        cur_trades = cached_next_trades if cached_next_trades is not None else TradeArrays.from_parquet(clean_parquets[d], symbol=sym, date=d)
        cached_next_trades = None

        next_head_trades: TradeArrays | None = None
        if idx_d + 1 < len(dates):
            next_full = TradeArrays.from_parquet(clean_parquets[dates[idx_d + 1]], symbol=sym, date=dates[idx_d + 1])
            cached_next_trades = next_full
            # 35-minute forward buffer for exact tick-level labels near 23:55 UTC
            next_head_trades = next_full.slice_time_range(next_full.start_ts, next_full.start_ts + 35 * 60_000)

        # Build stitched window: [prev 4h causal buffer] + [current day] + [next 35m label buffer]
        parts_for_day = []
        if prev_tail_trades is not None and prev_tail_trades.n_trades > 0:
            parts_for_day.append(prev_tail_trades)
        parts_for_day.append(cur_trades)
        if next_head_trades is not None and next_head_trades.n_trades > 0:
            parts_for_day.append(next_head_trades)
        stitched = concat_trade_arrays(parts_for_day)

        # Save last 4.2 hours of current day for next day's causal warm-up
        prev_tail_trades = cur_trades.slice_time_range(cur_trades.end_ts - int(4.2 * 3_600_000), cur_trades.end_ts)

        # Causal eval timestamps strictly inside current UTC day
        day_start_ms = (cur_trades.start_ts // eval_step_ms + 1) * eval_step_ms
        day_end_ms = (cur_trades.end_ts // eval_step_ms) * eval_step_ms
        if idx_d == 0:
            # First day needs 15m causal history warm-up
            day_start_ms = max(day_start_ms, cur_trades.start_ts + 900_000)
        eval_ts_day = np.arange(day_start_ms, day_end_ms + 1, eval_step_ms, dtype=np.int64)

        # Level-2 inferred orders + 100ms causal grid on stitched window
        io_day = infer_orders(stitched, gap_ms=inferred_gap_ms)
        grid_day = build_causal_grid(stitched, grid_ms=100)
        feat_day = compute_causal_features(
            trades=stitched,
            eval_ts_ms=eval_ts_day,
            windows_ms=windows_ms,
            inferred_orders_df=io_day,
            inferred_gap_ms=inferred_gap_ms,
            grid_state=grid_day,
        )
        feat_day = attach_v2_multisource_and_regimes(
            features_df=feat_day,
            grid=grid_day,
            metrics_df=metrics_df,
            premium_df=premium_df,
            funding_df=funding_df,
            eth_df=eth_df,
            sol_df=sol_df,
            macro_events=macro_events,
            regime_cfg=v2_cfg,
        )
        lbl_day = generate_dual_cost_adaptive_labels(
            trades=stitched,
            features_df=feat_day,
            horizons_cfg=horizons_cfg,
            cost_baseline=cost_12,
            cost_vip=cost_4,
        )
        day_df = feat_day.join(lbl_day, on="timestamp", how="inner").with_columns(pl.lit(d).alias("date_utc"))
        day_datasets.append(day_df)

        # Daily Mode-C DP Oracle trades (on 5s candidate grid for fast multi-day DP ceiling)
        dp_cand = build_candidate_grid(cur_trades, sample_interval_ms=5000)
        _, _, dp_day_df = OracleTradeEngine(cur_trades, cost_12).mode_c_global_optimal_path(
            dp_cand, max_holding_seconds=900, cooldown_seconds=30, min_net_return_bps=5.0
        )
        if dp_day_df.height > 0:
            dp_day_df = dp_day_df.with_columns(
                pl.lit(d).alias("date_utc"),
                (pl.lit(f"DP_{d}_") + pl.arange(0, dp_day_df.height).cast(pl.String)).alias("oracle_trade_id"),
            )
            dp_parts.append(dp_day_df)

        # Run strict v2 multi-source contamination audit on Day index 5 (middle day with full 4h warm-up!)
        if idx_d == min(5, len(dates) - 1) and contamination_res is None:
            probe_t = int(eval_ts_day[len(eval_ts_day) // 2])
            audit_slice = stitched.slice_time_range(probe_t - int(4.5 * 3_600_000), probe_t + 600_000)
            contamination_res = run_v2_multisource_contamination_audit(
                trades=audit_slice,
                probe_ts_ms=probe_t,
                metrics_df=metrics_df,
                premium_df=premium_df,
                funding_df=funding_df,
                eth_df=eth_df,
                sol_df=sol_df,
                macro_events=macro_events,
                regime_cfg=v2_cfg,
                windows_ms=windows_ms,
                inferred_gap_ms=inferred_gap_ms,
            )
            logger.info("v2 Multi-Source Contamination Audit: PASSED=%s (checked=%d)", contamination_res["passed"], contamination_res["features_and_regimes_checked"])
            if not contamination_res["passed"]:
                raise RuntimeError(f"CRITICAL v2 leakage detected: {contamination_res['leaked_columns'][:5]}")

        del io_day, grid_day, stitched, cur_trades, feat_day, lbl_day
        gc.collect()

    dataset_df = pl.concat(day_datasets, how="vertical_relaxed").sort("timestamp")
    date_span_label = f"{dates[0]}_to_{dates[-1]}"
    dataset_pq = feat_dir / f"{sym}_v2_{date_span_label}_dataset.parquet"
    dataset_df.write_parquet(dataset_pq, compression="zstd")

    dp_all_df = pl.concat(dp_parts, how="vertical_relaxed") if dp_parts else pl.DataFrame()
    dp_pq = feat_dir / f"{sym}_v2_{date_span_label}_oracle_dp.parquet"
    if dp_all_df.height > 0:
        dp_all_df.write_parquet(dp_pq, compression="zstd")

    perf.record(
        "v2_3_features_regimes_adaptive_labels",
        t0,
        r0,
        rows_processed=dataset_df.height,
        notes=f"{dataset_df.width} cols across {len(dates)} days, DP trades={dp_all_df.height:,}",
    )

    # 4. Regime Distribution, Transition Matrix & Regime x Horizon Heatmap
    reg_series = dataset_df["regime_v2"].to_numpy()
    trans_mat = compute_state_transition_matrix(reg_series)
    reg_dist: dict[str, Any] = {}
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE"):
        sub = dataset_df.filter(pl.col("regime_v2") == reg)
        v5 = sub["realized_vol_bps_300s"].drop_nulls().drop_nans().to_numpy() if "realized_vol_bps_300s" in sub.columns else np.array([])
        reg_dist[reg] = {
            "count": int(sub.height),
            "pct": round(sub.height / max(dataset_df.height, 1) * 100.0, 2),
            "median_vol_5m_bps": round(float(np.median(v5)), 2) if len(v5) else 0.0,
        }
    heatmap_rows = build_regime_horizon_heatmap(dataset_df, cost_baseline_bps=12.0, cost_vip_bps=4.0)

    # 5. Chronological Purged + Embargoed Multi-Day Split
    split = purged_chronological_split(
        timestamps_ms=dataset_df["timestamp"].to_numpy(),
        label_end_ts_ms=dataset_df["label_end_time"].to_numpy(),
        train_ratio=float(v2_cfg["train_days_ratio"]),
        val_ratio=float(v2_cfg["val_days_ratio"]),
        embargo_seconds=int(v2_cfg["embargo_seconds"]),
    )
    split_check = verify_split_integrity(split, dataset_df["timestamp"].to_numpy(), dataset_df["label_end_time"].to_numpy())
    if not split_check["passed"]:
        raise RuntimeError(f"v2 Split integrity failed: {split_check['errors']}")

    # 6. Per-Regime Independent Strategy Discovery & Hard Negative Mining
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    exec_12 = {"taker_fee_bps": cost_12.taker_fee_bps, "slippage_bps": cost_12.slippage_bps, "latency_ms": cost_12.latency_ms, "round_trip_cost_bps": 12.0}
    exec_4 = {"taker_fee_bps": cost_4.taker_fee_bps, "slippage_bps": cost_4.slippage_bps, "latency_ms": cost_4.latency_ms, "round_trip_cost_bps": 4.0}

    regime_discovery: dict[str, Any] = {}
    hard_negatives: dict[str, Any] = {}
    train_df = dataset_df[split.train_indices.tolist()]
    v2_feat_cols = get_v2_feature_columns(dataset_df)

    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
        logger.info("Running independent strategy discovery for regime: %s", reg)
        regime_discovery[reg] = discover_strategies_for_regime(
            dataset_df=dataset_df,
            split=split,
            regime=reg,
            horizons_cfg=horizons_cfg,
            exec_assumptions_12=exec_12,
            exec_assumptions_4=exec_4,
            min_trades_train=int(v2_cfg["min_trades_train"]),
            min_trades_val=int(v2_cfg["min_trades_val"]),
            optuna_trials=int(v2_cfg["optuna_trials"]),
            seed=seed,
        )
        reg_tr = train_df.filter(pl.col("regime_v2") == reg)
        side_hn = "LONG" if reg == "UPTREND" else "SHORT"
        hn = mine_hard_negatives(reg_tr, v2_feat_cols, side=side_hn, k_neighbors=5)
        hard_negatives[reg] = {k: v for k, v in hn.items() if k != "hard_negative_timestamps"}

    perf.record("v2_4_regime_alpha_discovery", t0, r0, rows_processed=dataset_df.height, notes="3 active regimes + LOW_VOL gate")

    # 7. True Multi-Day 24h Rolling Forward Validation (3d train -> 1d OOS across all remaining days!)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    rolling_res = run_multiday_rolling_24h_validation(
        dataset_df=dataset_df,
        horizons_cfg=horizons_cfg,
        exec_assumptions_12=exec_12,
        exec_assumptions_4=exec_4,
        train_days=int(v2_cfg["rolling_train_days"]),
        embargo_seconds=int(v2_cfg["embargo_seconds"]),
        seed=seed,
    )
    perf.record("v2_5_multiday_rolling_24h", t0, r0, rows_processed=rolling_res["n_folds"], notes=f"folds={rolling_res['n_folds']}")

    # 8. Multi-Regime Event-Driven Portfolio Backtest on untouched Test days (Dual Fee + 14 Stress Tests)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    # Select best validation strategy per regime (strictly by validation rank; never peek at test!)
    selected_strats: dict[str, dict[str, Any]] = {}
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
        strats = regime_discovery[reg]["strategies"]
        if strats:
            selected_strats[reg] = strats[0]

    # Load only the test-period days into memory for exact tick-level event-driven backtest!
    test_dates = sorted(dataset_df[split.test_indices.tolist()]["date_utc"].unique().to_list())
    test_trades = concat_trade_arrays([TradeArrays.from_parquet(clean_parquets[d], symbol=sym, date=d) for d in test_dates])

    bt_12 = run_multiregime_event_driven_backtest(
        trades=test_trades,
        dataset_df=dataset_df,
        regime_strategies=selected_strats,
        cost_model=cost_12,
        start_ts_ms=split.test_start_ts,
        end_ts_ms=split.test_end_ts,
        initial_capital=float(cfg["backtest"]["initial_capital"]),
        cooldown_seconds=30,
        seed=seed,
    )
    bt_4 = run_multiregime_event_driven_backtest(
        trades=test_trades,
        dataset_df=dataset_df,
        regime_strategies=selected_strats,
        cost_model=cost_4,
        start_ts_ms=split.test_start_ts,
        end_ts_ms=split.test_end_ts,
        initial_capital=float(cfg["backtest"]["initial_capital"]),
        cooldown_seconds=30,
        seed=seed,
    )

    # 14-case stress test suite on the multi-regime portfolio
    stress_rows: list[dict[str, Any]] = []
    stress_cases = [
        ("fee_x1.00", 5.0, 1.0, 100, 0.0, 0.0),
        ("fee_x1.25", 6.25, 1.0, 100, 0.0, 0.0),
        ("fee_x1.50", 7.5, 1.0, 100, 0.0, 0.0),
        ("fee_x2.00", 10.0, 1.0, 100, 0.0, 0.0),
        ("vip_4bps", 1.5, 0.5, 50, 0.0, 0.0),
        ("slippage_x1.25", 5.0, 1.25, 100, 0.0, 0.0),
        ("slippage_x1.50", 5.0, 1.5, 100, 0.0, 0.0),
        ("slippage_x2.00", 5.0, 2.0, 100, 0.0, 0.0),
        ("latency_200ms", 5.0, 1.0, 200, 0.0, 0.0),
        ("latency_500ms", 5.0, 1.0, 500, 0.0, 0.0),
        ("latency_1000ms", 5.0, 1.0, 1000, 0.0, 0.0),
        ("signal_drop_10pct", 5.0, 1.0, 100, 0.10, 0.0),
        ("signal_drop_25pct", 5.0, 1.0, 100, 0.25, 0.0),
        ("fill_fail_20pct", 5.0, 1.0, 100, 0.0, 0.20),
    ]
    for name, tfee, slip, lat, drop, fail in stress_cases:
        cm_s = ExecutionCostModel(
            maker_fee_bps=2.0, taker_fee_bps=tfee, slippage_bps=slip, latency_ms=lat,
            position_notional=cost_12.position_notional, leverage=cost_12.leverage,
            funding_rate_8h_bps=cost_12.funding_rate_8h_bps, fee_mode="taker_taker",
        )
        r_s = run_multiregime_event_driven_backtest(
            trades=test_trades, dataset_df=dataset_df, regime_strategies=selected_strats,
            cost_model=cm_s, start_ts_ms=split.test_start_ts, end_ts_ms=split.test_end_ts,
            initial_capital=float(cfg["backtest"]["initial_capital"]), cooldown_seconds=30,
            signal_drop_rate=drop, fill_failure_rate=fail, seed=seed,
        )
        stress_rows.append(
            {
                "stress_case": name,
                "taker_fee_bps": tfee,
                "slippage_bps": slip,
                "latency_ms": lat,
                "trade_count": r_s["trade_count"],
                "win_rate": r_s["win_rate"],
                "avg_net_return_bps": r_s["avg_net_return_bps"],
                "total_pnl_usd": r_s["total_pnl_usd"],
                "max_drawdown_pct": r_s["max_drawdown_pct"],
            }
        )
    perf.record("v2_6_portfolio_backtest_stress", t0, r0, rows_processed=test_trades.n_trades, notes=f"test_days={len(test_dates)}, stress={len(stress_rows)}")

    # 9. Build Data Integrity Matrix for Page 1
    data_matrix = []
    for d in dates:
        qr = daily_quality[d]
        data_matrix.append(
            {
                "date": d,
                "trades_ok": True,
                "trades_rows": qr["clean_row_count"],
                "trades_checksum": qr["checksum_verified"],
                "max_gap_ms": qr["max_gap_ms"],
                "metrics_5m_ok": bool(manifest["metrics"].get(d, {}).get("available")),
                "premium_1m_ok": bool(manifest["premium_1m"].get(d, {}).get("available")),
                "eth_1m_ok": bool(manifest["cross_1m"].get("ETHUSDT", {}).get(d, {}).get("available")),
                "sol_1m_ok": bool(manifest["cross_1m"].get("SOLUSDT", {}).get(d, {}).get("available")),
                "day_notional_usd": round(qr["total_notional"], 2),
                "min_price": qr["min_price"],
                "max_price": qr["max_price"],
            }
        )

    # Filter macro events falling inside [start, end]
    t_first = int(dataset_df["timestamp"][0])
    t_last = int(dataset_df["timestamp"][-1])
    active_macro = [ev for ev in macro_events if t_first - 86_400_000 <= ev["timestamp_ms"] <= t_last + 86_400_000]

    experiment_meta = {
        "version": "v2_multiregime",
        "symbol": sym,
        "market": mkt,
        "dates": dates,
        "date_span": date_span_label,
        "total_clean_trades": total_clean_trades,
        "dataset_rows": dataset_df.height,
        "dataset_cols": dataset_df.width,
        "code_version": get_code_version(root),
        "config_hash": hash_dict(cfg),
        "random_seed": seed,
        "clean_parquets": clean_parquets,
        "dataset_parquet": str(dataset_pq),
        "oracle_dp_parquet": str(dp_pq),
        "metrics_parquet": str(metrics_pq),
        "premium_parquet": str(premium_pq),
        "funding_parquet": str(funding_pq),
        "split_info": {
            "train_rows": len(split.train_indices),
            "val_rows": len(split.val_indices),
            "test_rows": len(split.test_indices),
            "purged_rows": split.purged_train_count + split.purged_val_count,
            "test_dates": test_dates,
            "train_start_ts": split.train_start_ts,
            "val_start_ts": split.val_start_ts,
            "test_start_ts": split.test_start_ts,
            "test_end_ts": split.test_end_ts,
        },
    }

    bundle = {
        "experiment_meta": experiment_meta,
        "data_matrix": data_matrix,
        "macro_events": active_macro,
        "all_macro_events": macro_events,
        "contamination_test": contamination_res,
        "split_integrity": split_check,
        "regime_distribution": reg_dist,
        "regime_transitions": trans_mat,
        "regime_horizon_heatmap": heatmap_rows,
        "regime_discovery": regime_discovery,
        "hard_negatives": hard_negatives,
        "selected_portfolio_strategies": selected_strats,
        "portfolio_backtest_12bps": bt_12,
        "portfolio_backtest_4bps": bt_4,
        "stress_tests": stress_rows,
        "multiday_rolling_24h": rolling_res,
        "performance": perf.to_dict(),
    }

    rep_path = _build_v2_markdown_report(rep_dir / "06_v2_multiregime_10day_report.md", bundle)
    bundle["report_path"] = str(rep_path)

    out_json = exp_dir / f"experiment_v2_{sym}_{date_span_label}.json"
    out_json.write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    (exp_dir / "latest_v2_experiment.json").write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    logger.info("Alpha Miner v2 complete! Report: %s", rep_path)
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Alpha Miner v2 — 10-Day Multi-Source Multi-Regime Research Engine")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    res = run_v2_pipeline(manifest_path=args.manifest, config_path=args.config)
    m = res["experiment_meta"]
    print("\n=== Alpha Miner v2 Run Complete ===")
    print(f"Symbol/Dates: {m['symbol']} / {m['date_span']} ({len(m['dates'])} days, {m['total_clean_trades']:,} ticks)")
    print(f"Multi-Source Contamination Test Passed: {res['contamination_test']['passed']} ({res['contamination_test']['features_and_regimes_checked']} features)")
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
        d = res["regime_discovery"][reg]
        print(f"  {reg:12s}: 12bps pass={d['passed_12bps_count']}/{len(d['strategies'])}, 4bps pass={d['passed_4bps_count']}/{len(d['strategies'])}")
    print(f"Portfolio OOS 12bps: trades={res['portfolio_backtest_12bps']['trade_count']}, avg={res['portfolio_backtest_12bps']['avg_net_return_bps']:+.2f}bps, pnl=${res['portfolio_backtest_12bps']['total_pnl_usd']:+.2f}")
    print(f"Portfolio OOS  4bps: trades={res['portfolio_backtest_4bps']['trade_count']}, avg={res['portfolio_backtest_4bps']['avg_net_return_bps']:+.2f}bps, pnl=${res['portfolio_backtest_4bps']['total_pnl_usd']:+.2f}")
    print(f"Report: {res['report_path']}")


if __name__ == "__main__":
    main()
