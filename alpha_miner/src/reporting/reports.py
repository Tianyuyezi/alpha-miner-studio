from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.feature_engine.features import CausalGridState
from src.market_state.dynamics import extract_pre_entry_dynamics
from src.utils.schemas import DiscoveredStrategy


def _fmt_ts(ts_ms: int) -> str:
    if ts_ms <= 0:
        return "N/A"
    return dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_No data available._\n"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines) + "\n"


def generate_market_analysis_report(
    out_dir: Path,
    quality_report: dict[str, Any],
    order_sensitivity: list[dict[str, Any]],
    features_df: pl.DataFrame,
    regimes: np.ndarray,
    transition_matrix: dict[str, dict[str, float]],
    experiment_meta: dict[str, Any],
) -> Path:
    """Section 13.1: 24-Hour Market Microstructure Analysis Report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "01_market_analysis_report.md"

    buy_not = quality_report["buy_notional"]
    sell_not = quality_report["sell_notional"]
    tot_not = quality_report["total_notional"]
    buy_pct = buy_not / max(tot_not, 1e-9) * 100.0
    sell_pct = sell_not / max(tot_not, 1e-9) * 100.0

    # Distribution stats on 60s window
    def pct_stats(col: str) -> list[Any]:
        if col not in features_df.columns:
            return [col, "N/A", "N/A", "N/A", "N/A", "N/A"]
        arr = features_df[col].to_numpy().astype(np.float64)
        arr = arr[~np.isnan(arr) & ~np.isinf(arr)]
        if len(arr) == 0:
            return [col, "N/A", "N/A", "N/A", "N/A", "N/A"]
        return [
            col,
            f"{np.mean(arr):.4f}",
            f"{np.percentile(arr, 10):.4f}",
            f"{np.median(arr):.4f}",
            f"{np.percentile(arr, 90):.4f}",
            f"{np.percentile(arr, 99):.4f}",
        ]

    dist_rows = [
        pct_stats("imbalance_60s"),
        pct_stats("trades_per_sec_60s"),
        pct_stats("buy_velocity_60s"),
        pct_stats("sell_velocity_60s"),
        pct_stats("price_impact_per_100k_60s"),
        pct_stats("realized_vol_bps_60s"),
        pct_stats("large_trade_ratio_60s"),
        pct_stats("buy_absorption_proxy"),
        pct_stats("sell_absorption_proxy"),
        pct_stats("buy_exhaustion_score"),
        pct_stats("sell_exhaustion_score"),
        pct_stats("momentum_reversal_score"),
    ]

    # Market state distribution
    uniq, cnts = np.unique(regimes, return_counts=True)
    tot_r = max(len(regimes), 1)
    regime_rows = [
        [str(u), int(c), f"{c / tot_r * 100.0:.2f}%"]
        for u, c in sorted(zip(uniq, cnts), key=lambda x: -x[1])
    ]

    # Top anomalous inferred order-flow events (absorption / exhaustion / divergence)
    anom_rows = []
    if "buy_absorption_proxy" in features_df.columns:
        top_b = features_df.sort("buy_absorption_proxy", descending=True).head(5)
        for r in top_b.iter_rows(named=True):
            anom_rows.append(
                [
                    "BUY_ABSORPTION_PROXY (Inferred)",
                    _fmt_ts(int(r["timestamp"])),
                    f"{r['close_price']:.2f}",
                    f"{r['buy_absorption_proxy']:.4f}",
                    f"imb60={r['imbalance_60s']:.3f}, ret60={r['price_return_bps_60s']:.2f}bps",
                ]
            )
    if "sell_absorption_proxy" in features_df.columns:
        top_s = features_df.sort("sell_absorption_proxy", descending=True).head(5)
        for r in top_s.iter_rows(named=True):
            anom_rows.append(
                [
                    "SELL_ABSORPTION_PROXY (Inferred)",
                    _fmt_ts(int(r["timestamp"])),
                    f"{r['close_price']:.2f}",
                    f"{r['sell_absorption_proxy']:.4f}",
                    f"imb60={r['imbalance_60s']:.3f}, ret60={r['price_return_bps_60s']:.2f}bps",
                ]
            )

    io_rows = [
        [
            f"{r['gap_ms']} ms",
            f"{r['inferred_order_count']:,}",
            f"{r['compression_ratio']:.2f}x",
            f"{r['multi_trade_order_pct']:.1f}%",
            f"{r['mean_trades_per_order']:.2f}",
            f"${r['median_notional']:,.2f}",
            f"${r['p99_notional']:,.2f}",
            f"{r['mean_duration_ms']:.2f} ms",
            f"{r['mean_abs_impact_bps']:.4f} bps",
        ]
        for r in order_sensitivity
    ]

    # Top state transitions
    trans_rows = []
    for st, nxt in sorted(transition_matrix.items()):
        top_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in list(nxt.items())[:3])
        trans_rows.append([st, top_str])

    md = f"""# 1. 24小时市场逐笔成交与微观结构分析报告

> **实验元数据**: Symbol=`{quality_report['symbol']}` | Market=`{quality_report['market']}` | Date=`{quality_report['date']}` | Code=`{experiment_meta.get('code_version')}` | ConfigHash=`{experiment_meta.get('config_hash')}` | Seed=`{experiment_meta.get('random_seed')}`
>
> **方法论声明**: 本文所有推断订单（Level 2）与吸收/衰竭代理指标均基于公开逐笔成交（Level 1）行为聚类与统计推断，**不代表确认的真实母订单、冰山订单或单一交易者行为**。

## 1.1 数据完整性与基础成交统计

- **原始记录数**: {quality_report['raw_row_count']:,}
- **清洗后有效逐笔成交数**: {quality_report['clean_row_count']:,}（去除重复 `trade_id`: {quality_report['duplicate_trade_ids_removed']:,}）
- **SHA-256 校验**: `{quality_report['checksum_verified']}`
- **自动识别时间戳单位**: `{quality_report['detected_timestamp_unit']}`（统一归一化为毫秒）
- **时间覆盖范围**: {_fmt_ts(quality_report['start_timestamp_ms'])} → {_fmt_ts(quality_report['end_timestamp_ms'])}（{quality_report['span_hours']:.2f} 小时）
- **价格区间**: ${quality_report['min_price']:,.2f} — ${quality_report['max_price']:,.2f}
- **总成交量**: {quality_report['total_volume']:,.4f}
- **总成交金额**: ${tot_not:,.2f}
- **主动买入金额**: ${buy_not:,.2f} ({buy_pct:.2f}%)
- **主动卖出金额**: ${sell_not:,.2f} ({sell_pct:.2f}%)
- **净主动买盘 (Day CVD)**: ${buy_not - sell_not:,.2f}
- **数据质量告警**: 原始乱序={quality_report['non_monotonic_raw_count']:,} | 超阈值时间缺口={quality_report['gap_count_over_threshold']:,} (最大 {quality_report['max_gap_ms']:,} ms) | 极端单笔跳变标记(保留未删)={quality_report['extreme_price_jump_count']:,}

## 1.2 买卖力量、成交频率与价格冲击分布 (60s 滚动窗口)

{_md_table(["因子", "均值", "P10", "中位数", "P90", "P99"], dist_rows)}

## 1.3 Level 2 推断订单行为统计与时间间隔敏感性测试

{_md_table(["聚合间隔", "推断订单数", "压缩比", "多笔聚合占比", "均笔数", "中位金额", "P99金额", "均持续时间", "均绝对冲击"], io_rows)}

## 1.4 市场短期状态分布与状态转移概率

{_md_table(["市场状态 (推断)", "样本数", "时间占比"], regime_rows)}

### 状态转移矩阵 (Top-3 下一状态转移概率)

{_md_table(["当前状态", "最可能转移至"], trans_rows)}

## 1.5 显著异常订单流代理事件 (Top-5 买盘/卖盘吸收代理)

{_md_table(["事件类型", "发生时间 (UTC)", "价格", "代理得分", "上下文特征"], anom_rows)}
"""
    path.write_text(md, encoding="utf-8")
    return path


def generate_oracle_report(
    out_dir: Path,
    mode_a_summary: list[dict[str, Any]],
    cost_scenario_rows: list[dict[str, Any]],
    mode_b_df: pl.DataFrame,
    dp_total_bps: float,
    dp_df: pl.DataFrame,
    experiment_meta: dict[str, Any],
) -> Path:
    """Section 13.2: Theoretical Oracle Opportunity Report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "02_oracle_trades_report.md"

    ma_rows = [
        [
            f"{r['holding_seconds']}s" + (" [实验/低可执行性]" if r["experimental_executability_warning"] else ""),
            f"{r['total_cost_bps']:.2f}",
            f"{r['valid_candidates']:,}",
            f"{r['long_profitable_count']:,} ({r['long_profitable_pct']:.2f}%)",
            f"{r['short_profitable_count']:,} ({r['short_profitable_pct']:.2f}%)",
            f"{r['any_side_profitable_count']:,} ({r['any_side_profitable_pct']:.2f}%)",
            f"{r['mean_long_net_bps']:.2f}",
            f"{r['mean_short_net_bps']:.2f}",
            f"{r['p95_long_net_bps']:.2f} / {r['p95_short_net_bps']:.2f}",
        ]
        for r in mode_a_summary
    ]

    # Cost sensitivity for 10s, 60s, 300s
    cs_filtered = [r for r in cost_scenario_rows if r["holding_ms"] in (10_000, 60_000, 300_000)]
    cs_rows = [
        [
            r["scenario"],
            f"{r['holding_seconds']}s",
            f"{r['taker_fee_bps']:.1f} / {r['slippage_bps_per_side']:.1f} / {r['latency_ms']}ms",
            f"{r['total_cost_bps']:.2f}",
            f"{r['any_side_profitable_count']:,} ({r['any_side_profitable_pct']:.2f}%)",
            f"{r['p95_long_net_bps']:.2f}",
            f"{r['p95_short_net_bps']:.2f}",
        ]
        for r in cs_filtered
    ]

    # Mode B stats
    mb_l = mode_b_df["long_opt_net_bps"].drop_nulls().drop_nans().to_numpy()
    mb_s = mode_b_df["short_opt_net_bps"].drop_nulls().drop_nans().to_numpy()
    mb_mfe_l = mode_b_df["long_mfe_bps"].drop_nulls().drop_nans().to_numpy()
    mb_mae_l = mode_b_df["long_mae_bps"].drop_nulls().drop_nans().to_numpy()
    mb_mfe_s = mode_b_df["short_mfe_bps"].drop_nulls().drop_nans().to_numpy()
    mb_mae_s = mode_b_df["short_mae_bps"].drop_nulls().drop_nans().to_numpy()

    # Mode C DP stats
    dp_count = dp_df.height
    dp_long = int(dp_df.filter(pl.col("side") == "LONG").height) if dp_count else 0
    dp_short = int(dp_df.filter(pl.col("side") == "SHORT").height) if dp_count else 0
    dp_avg_hold = float(dp_df["holding_time_ms"].mean()) / 1000.0 if dp_count else 0.0
    dp_avg_net = float(dp_df["net_return_bps"].mean()) if dp_count else 0.0
    dp_avg_mfe = float(dp_df["max_favorable_excursion_bps"].mean()) if dp_count else 0.0
    dp_avg_mae = float(dp_df["max_adverse_excursion_bps"].mean()) if dp_count else 0.0

    top_dp_rows = []
    if dp_count > 0:
        for r in dp_df.sort("net_return_bps", descending=True).head(15).iter_rows(named=True):
            top_dp_rows.append(
                [
                    r["oracle_trade_id"],
                    r["side"],
                    _fmt_ts(int(r["entry_time"])),
                    f"{r['holding_time_ms']/1000.0:.1f}s",
                    f"{r['entry_price']:.2f} → {r['exit_price']:.2f}",
                    f"{r['gross_return_bps']:.2f}",
                    f"{r['fee_bps'] + r['slippage_bps']:.2f}",
                    f"{r['net_return_bps']:.2f}",
                    f"{r['max_favorable_excursion_bps']:.2f} / {r['max_adverse_excursion_bps']:.2f}",
                ]
            )

    md = f"""# 2. 理论盈利订单挖掘报告 (Oracle Trade Engine)

> **严正声明 (Ex-Post Upper Bound Warning)**:
> 本报告中的所有理论盈利订单（Mode A / Mode B / Mode C）均利用历史完整价格路径事后计算，**仅代表理论收益上限与事后研究标签，绝对不等于可执行策略收益**，严禁直接用于实时信号生成。
>
> **实验元数据**: Symbol=`{experiment_meta.get('symbol')}` | Date=`{experiment_meta.get('date')}` | Latency=`{experiment_meta.get('latency_ms')}ms` | Round-trip Taker Cost=`{experiment_meta.get('round_trip_cost_bps'):.2f} bps`

## 2.1 模式A：固定持仓周期理论净收益扫描 (基准成本)

{_md_table(["持仓周期", "总成本(bps)", "有效候选点", "做多净盈利数(%)", "做空净盈利数(%)", "任一方向净盈利(%)", "做多均净收益", "做空均净收益", "P95 多/空净收益"], ma_rows)}

## 2.2 交易成本敏感性分析 (手续费 / 滑点 / 延迟对机会数量的影响)

{_md_table(["成本场景", "持仓周期", "Taker/Slip/Latency", "总成本(bps)", "任一方向净盈利(%)", "P95做多净收益", "P95做空净收益"], cs_rows)}

## 2.3 模式B：未来最优出场扫描 (60s 持仓上限，事后上限)

- **做多存在事后净盈利机会占比**: {float(np.mean(mb_l > 0)*100.0) if len(mb_l) else 0.0:.2f}% | 均值最优净收益: {float(np.mean(mb_l)) if len(mb_l) else 0.0:.2f} bps | 中位 MFE: {float(np.median(mb_mfe_l)) if len(mb_mfe_l) else 0.0:.2f} bps | 中位 MAE: {float(np.median(mb_mae_l)) if len(mb_mae_l) else 0.0:.2f} bps
- **做空存在事后净盈利机会占比**: {float(np.mean(mb_s > 0)*100.0) if len(mb_s) else 0.0:.2f}% | 均值最优净收益: {float(np.mean(mb_s)) if len(mb_s) else 0.0:.2f} bps | 中位 MFE: {float(np.median(mb_mfe_s)) if len(mb_mfe_s) else 0.0:.2f} bps | 中位 MAE: {float(np.median(mb_mae_s)) if len(mb_mae_s) else 0.0:.2f} bps

## 2.4 模式C：动态规划全局最优非重叠路径 (事后理论天花板)

- **理论非重叠最优交易笔数**: {dp_count:,}（做多 {dp_long:,} 笔 / 做空 {dp_short:,} 笔）
- **理论最优累计净收益 (扣除基准成本与冷却约束)**: **{dp_total_bps:,.2f} bps**（单笔均值 {dp_avg_net:.2f} bps）
- **平均持仓时长**: {dp_avg_hold:.1f} 秒
- **平均 MFE / MAE**: +{dp_avg_mfe:.2f} bps / {dp_avg_mae:.2f} bps

### Top-15 理论最优交易示例 (DP路径)

{_md_table(["ID", "方向", "入场时间(UTC)", "持仓", "开→平价格", "毛收益(bps)", "成本(bps)", "净收益(bps)", "MFE / MAE (bps)"], top_dp_rows)}
"""
    path.write_text(md, encoding="utf-8")
    return path


def generate_reverse_analysis_report(
    out_dir: Path,
    dp_df: pl.DataFrame,
    dataset_df: pl.DataFrame,
    grid: CausalGridState,
    dynamics_cluster_res: dict[str, Any],
    hard_neg_long: dict[str, Any],
    hard_neg_short: dict[str, Any],
    n_detailed_trades: int = 8,
) -> Path:
    """Section 13.3: Per-Trade Reverse Analysis Report (including 10-min pre-entry evolution & similar wins/losses)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "03_reverse_trade_analysis_report.md"

    sections: list[str] = [
        "# 3. 逐笔理论交易逆向分析报告 (入场前10分钟市场行为演化)\n",
        "> 本报告对代表性理论盈利订单回溯其入场前 10 分钟的严格因果市场数据，并与特征空间中最相似的亏损反例（Hard Negatives）进行对照。\n",
    ]

    # Cluster summary
    cl_rows = [
        [
            f"Cluster {c['cluster_id']}",
            c["sample_count"],
            f"{c['win_rate']*100:.1f}%",
            f"{c['mean_net_return_bps']:.2f} bps",
            f"{c['mean_dtw_to_centroid']:.4f}",
            f"{c['early_imbalance_mean']:+.3f} → {c['late_imbalance_mean']:+.3f}",
            f"{c['late_price_trend_tanh']:+.3f}",
        ]
        for c in dynamics_cluster_res.get("clusters", [])
    ]
    sections.append("## 3.1 入场前10分钟动力学轨迹聚类与 DTW 相似度分析\n")
    sections.append(
        f"- 聚类样本数: {dynamics_cluster_res.get('n_samples', 0)} (时间分桶: {dynamics_cluster_res.get('bucket_seconds', 30)}s)\n"
        f"- 盈利样本间平均 DTW 距离 (Win-Win): `{dynamics_cluster_res.get('dtw_win_win_mean')}` vs 盈利-亏损间平均 DTW 距离 (Win-Loss): `{dynamics_cluster_res.get('dtw_win_loss_mean')}`\n\n"
    )
    sections.append(
        _md_table(
            ["聚类", "样本数", "胜率", "均净收益", "类内DTW距离", "早→晚买卖不平衡", "末段价格趋势"],
            cl_rows,
        )
    )

    # Hard negative separators
    sections.append("\n## 3.2 相似反例 (Hard Negatives) 关键区分特征\n")
    for title, hn in (("做多 (LONG)", hard_neg_long), ("做空 (SHORT)", hard_neg_short)):
        sections.append(
            f"### {title}: 盈利样本={hn.get('win_count', 0)}, 亏损样本={hn.get('loss_count', 0)}, 识别相似反例={hn.get('hard_negative_count', 0)}\n"
        )
        sep_rows = [
            [s["feature"], f"{s['win_mean']:.4f}", f"{s['hard_neg_mean']:.4f}", f"{s['cohen_d']:+.3f}"]
            for s in hn.get("top_feature_separators", [])[:10]
        ]
        sections.append(_md_table(["特征", "盈利样本均值", "相似反例均值", "Cohen's d 差异"], sep_rows))

    # Detailed per-trade reverse anatomy for Top DP Oracle trades
    sections.append("\n## 3.3 代表性逐笔理论盈利订单逆向解剖 (入场前10分钟演化)\n")
    ds_ts = dataset_df["timestamp"].to_numpy()
    if dp_df.height > 0:
        sample_trades = dp_df.sort("net_return_bps", descending=True).head(n_detailed_trades)
        for r in sample_trades.iter_rows(named=True):
            t_in = int(r["entry_time"])
            side = str(r["side"])
            # 10 x 60s buckets covering T-600s -> T
            dyn_60 = extract_pre_entry_dynamics(grid, t_in, lookback_seconds=600, bucket_seconds=60)
            b_rows = [
                [
                    f"{b['rel_sec_start']}s..{b['rel_sec_end']}s",
                    f"{b['price']:.2f}" if not np.isnan(b["price"]) else "N/A",
                    f"{b['price_return_bps']:+.2f}",
                    f"${b['buy_notional']:,.0f}",
                    f"${b['sell_notional']:,.0f}",
                    f"{b['imbalance']:+.3f}",
                    f"{b['trades_per_sec']:.1f}/s",
                    f"{b['large_trade_ratio']*100:.1f}%",
                    b["state"],
                ]
                for b in dyn_60.iter_rows(named=True)
            ]

            # Find closest feature snapshot in dataset_df strictly <= t_in
            idx_near = int(np.searchsorted(ds_ts, t_in, side="right")) - 1
            snap_text = ""
            if 0 <= idx_near < dataset_df.height:
                row_f = dataset_df.row(idx_near, named=True)
                snap_text = (
                    f"- **入场前快照因子**: `imbalance_60s={row_f.get('imbalance_60s', 0):.3f}` | "
                    f"`cvd_price_div_60s={row_f.get('cvd_price_divergence_60s', 0):.3f}` | "
                    f"`buy_abs_proxy={row_f.get('buy_absorption_proxy', 0):.3f}` | "
                    f"`sell_abs_proxy={row_f.get('sell_absorption_proxy', 0):.3f}` | "
                    f"`buy_exh={row_f.get('buy_exhaustion_score', 0):.3f}` | "
                    f"`sell_exh={row_f.get('sell_exhaustion_score', 0):.3f}` | "
                    f"`mom_rev={row_f.get('momentum_reversal_score', 0):.3f}` | "
                    f"`inferred_ord_cnt_60s={row_f.get('inferred_order_count_60s', 0):.0f}`\n"
                )

            sections.append(
                f"### {r['oracle_trade_id']} ({side}) | Net: **{r['net_return_bps']:+.2f} bps** "
                f"(Gross: {r['gross_return_bps']:+.2f} bps, Cost: {r['fee_bps']+r['slippage_bps']:.2f} bps)\n"
                f"- **入场→出场**: {_fmt_ts(t_in)} (${r['entry_price']:,.2f}) → {_fmt_ts(int(r['exit_time']))} (${r['exit_price']:,.2f}) | 持仓 {r['holding_time_ms']/1000.0:.1f}s | MFE={r['max_favorable_excursion_bps']:+.2f}bps / MAE={r['max_adverse_excursion_bps']:+.2f}bps\n"
                + snap_text
                + "\n"
                + _md_table(
                    ["相对时间", "价格", "涨跌(bps)", "主动买($)", "主动卖($)", "不平衡", "成交频", "大单占比", "状态(推断)"],
                    b_rows,
                )
                + "\n"
            )

    path.write_text("\n".join(sections), encoding="utf-8")
    return path


def generate_strategy_discovery_report(
    out_dir: Path,
    discovery_res: dict[str, Any],
    backtest_res: dict[str, Any] | None,
    stress_rows: list[dict[str, Any]],
    rolling_res: dict[str, Any],
    contamination_res: dict[str, Any],
    split_integrity: dict[str, Any],
    experiment_meta: dict[str, Any],
) -> Path:
    """Section 13.4: Strategy Discovery, Validation, Backtest & Failure Analysis Report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "04_strategy_discovery_report.md"

    strategies: list[DiscoveredStrategy] = discovery_res["strategies"]
    passed = [s for s in strategies if s.passed_oos]

    sf_l_rows = [
        [
            r["factor"],
            f"{r['spearman_ic']:+.4f}",
            f"{r['p_value']:.4g}",
            f"{r['ic_ir']:+.2f}",
            f"{r['sign_consistency']*100:.0f}%",
            f"{r['q5_mean_net_bps']:+.2f}",
            f"{r['q1_mean_net_bps']:+.2f}",
            f"{r['best_tail']} ({r['best_tail_win_rate']*100:.1f}%, n={r['best_tail_trades']})",
        ]
        for r in discovery_res["single_factor_long"][:12]
    ]
    sf_s_rows = [
        [
            r["factor"],
            f"{r['spearman_ic']:+.4f}",
            f"{r['p_value']:.4g}",
            f"{r['ic_ir']:+.2f}",
            f"{r['sign_consistency']*100:.0f}%",
            f"{r['q5_mean_net_bps']:+.2f}",
            f"{r['q1_mean_net_bps']:+.2f}",
            f"{r['best_tail']} ({r['best_tail_win_rate']*100:.1f}%, n={r['best_tail_trades']})",
        ]
        for r in discovery_res["single_factor_short"][:12]
    ]

    strat_rows = []
    for s in strategies:
        tr, va, te = s.train_metrics, s.val_metrics, s.test_metrics
        status = "PASS" if s.passed_oos else "FAIL"
        cond_str = " AND ".join(f"`{c['feature']} {c['op']} {c['threshold']:.4g}`" for c in s.entry_conditions)
        strat_rows.append(
            [
                f"{s.strategy_id} ({s.strategy_name})",
                s.direction,
                status,
                f"{tr['avg_net_return_bps']:+.2f} (n={tr['trade_count']}, WR={tr['win_rate']*100:.0f}%)",
                f"{va['avg_net_return_bps']:+.2f} (n={va['trade_count']}, WR={va['win_rate']*100:.0f}%)",
                f"{te['avg_net_return_bps']:+.2f} (n={te['trade_count']}, WR={te['win_rate']*100:.0f}%, PF={te['profit_factor']:.2f})",
                f"[{te['ci95_low_bps']:+.2f}, {te['ci95_high_bps']:+.2f}]",
                "; ".join(s.failure_reasons) if s.failure_reasons else "Passed all OOS checks",
            ]
        )

    # LightGBM summary
    lgb_lines = []
    for side in ("LONG", "SHORT"):
        lb = discovery_res["lgbm_benchmark"].get(side, {})
        if lb.get("status") == "ok":
            tm = lb["test_top_decile_metrics"]
            vm = lb["val_top_decile_metrics"]
            lgb_lines.append(
                f"- **LightGBM {side}**: Val AUC=`{lb['val_auc']}` | Test AUC=`{lb['test_auc']}` | "
                f"Val Top-10% 均净收益=`{vm['avg_net_return_bps']:+.2f} bps` (n={vm['trade_count']}) | "
                f"Test Top-10% 均净收益=`{tm['avg_net_return_bps']:+.2f} bps` (n={tm['trade_count']}, WR={tm['win_rate']*100:.1f}%, 95% CI=[{tm['ci95_low_bps']:+.2f}, {tm['ci95_high_bps']:+.2f}])"
            )
        else:
            lgb_lines.append(f"- **LightGBM {side}**: {lb.get('status')}")

    bt_section = "_No candidate strategy executed in event-driven backtest._\n"
    if backtest_res is not None:
        bt_section = (
            f"- **回测策略**: `{backtest_res['strategy_id']}` ({backtest_res['strategy_name']} / {backtest_res['direction']}) — 仅在严格未知样本外测试集执行\n"
            f"- **成交次数**: {backtest_res['trade_count']} (信号总数 {backtest_res['signals_seen']})\n"
            f"- **胜率**: {backtest_res['win_rate']*100:.2f}% | **平均净收益**: {backtest_res['avg_net_return_bps']:+.2f} bps | **Profit Factor**: {backtest_res['profit_factor']:.2f}\n"
            f"- **净盈亏**: ${backtest_res['total_pnl_usd']:+.2f} ({backtest_res['return_pct']:+.2f}%) | **最大回撤**: ${backtest_res['max_drawdown_usd']:.2f} ({backtest_res['max_drawdown_pct']:.2f}%)\n"
            f"- **成本明细**: 手续费=${backtest_res['total_fees_usd']:.2f}, 滑点=${backtest_res['total_slippage_usd']:.2f}, 资金费率=${backtest_res['total_funding_usd']:.4f}\n"
            f"- **成交模拟局限性声明**: {backtest_res['fill_limitation_note']}\n"
        )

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
        for r in stress_rows
    ]

    roll_m = rolling_res.get("overall_oos_metrics", {})
    roll_rows = [
        [
            f"Fold {f['fold_idx']}",
            _fmt_ts(f["forward_start_ts"]),
            f["selected_strategy"],
            f["direction"],
            f"{f['val_avg_net_bps']:+.2f}",
            f["forward_oos_trades"],
            f"{f['forward_oos_win_rate']*100:.1f}%",
            f"{f['forward_oos_avg_net_bps']:+.2f}",
        ]
        for f in rolling_res.get("folds", [])
    ]

    verdict = (
        f"发现 {len(passed)} 个候选策略通过严格样本外与统计置信区间检验。"
        if passed
        else "**科学实验结论：在当前手续费、滑点、延迟与样本外统计检验标准下，未发现具备稳健正期望收益的可执行策略（0 / "
        f"{len(strategies)} 候选策略通过）。** 根据项目研究原则，如实保留并展示全部失败候选策略，绝不降低检验标准或使用未来数据。"
    )

    # Detailed rule dump for top 5 candidates
    rule_details = []
    for s in strategies[:6]:
        cond_str = " AND ".join(f"`{c['feature']} {c['op']} {c['threshold']:.5g}`" for c in s.entry_conditions)
        rule_details.append(f"- **{s.strategy_id} ({s.strategy_name}, {s.direction})**: {cond_str}")

    md = f"""# 4. 自动策略发现、样本外验证与压力测试报告

> **核心研究结论**: {verdict}

## 4.1 严防未来数据泄漏与切分隔离审计

- **未来数据污染测试 (Section 17)**: `PASSED={contamination_res['passed']}`（篡改时间点 T 之后 {contamination_res['future_trades_mutated']:,} 笔逐笔成交，检查 {contamination_res['features_checked']} 个因果特征，泄漏特征数=`{len(contamination_res['leaked_columns'])}`）
- **Purged & Embargoed 时间序列切分校验**: `PASSED={split_integrity['passed']}`（Errors: `{split_integrity['errors']}`）
- **实验版本**: Code=`{experiment_meta.get('code_version')}` | ConfigHash=`{experiment_meta.get('config_hash')}` | Seed=`{experiment_meta.get('random_seed')}`

## 4.2 单因子研究排名 (仅在训练集计算)

### 做多方向 (LONG) Top-12 单因子

{_md_table(["因子", "Spearman IC", "p值", "IC_IR", "跨时段一致", "Q5均净收益", "Q1均净收益", "最优分位表现"], sf_l_rows)}

### 做空方向 (SHORT) Top-12 单因子

{_md_table(["因子", "Spearman IC", "p值", "IC_IR", "跨时段一致", "Q5均净收益", "Q1均净收益", "最优分位表现"], sf_s_rows)}

## 4.3 候选多因子规则完整表现 (包含全部失败策略)

{_md_table(["策略", "方向", "OOS结论", "训练集(bps)", "验证集(bps)", "独立测试集(bps)", "测试集95%CI", "失败/通过原因"], strat_rows)}

### 代表性候选规则逻辑定义

{chr(10).join(rule_details)}

## 4.4 非线性基准模型 (LightGBM 严格时间顺序验证)

{chr(10).join(lgb_lines)}

## 4.5 独立事件驱动回测 (样本外测试期)

{bt_section}

### 交易成本与执行压力测试

{_md_table(["压力场景", "Taker(bps)", "Slip(bps)", "延迟", "交易数", "胜率", "均净收益(bps)", "总盈亏($)", "最大回撤"], st_rows)}

## 4.6 滚动前向学习实验 (Rolling Strategy Discovery)

- **运行模式**: `{rolling_res.get('mode')}`（数据跨度 {rolling_res.get('dataset_span_hours')} 小时 | 训练窗 {rolling_res.get('train_hours')}h → 前向验证 {rolling_res.get('forward_minutes')}m）
- **说明**: {rolling_res.get('note')}
- **汇总样本外表现**: 折数={rolling_res.get('n_folds')}（触发部署={rolling_res.get('folds_deployed')}） | 总交易={roll_m.get('trade_count', 0)} | 胜率={roll_m.get('win_rate', 0)*100:.1f}% | 均净收益={roll_m.get('avg_net_return_bps', 0):+.2f} bps | 95% CI=[{roll_m.get('ci95_low_bps', 0):+.2f}, {roll_m.get('ci95_high_bps', 0):+.2f}] bps

{_md_table(["Fold", "前向起点(UTC)", "验证集入选策略", "方向", "验证集均净(bps)", "前向OOS笔数", "前向胜率", "前向均净(bps)"], roll_rows)}
"""
    path.write_text(md, encoding="utf-8")
    return path


def generate_performance_report(
    out_dir: Path,
    perf_dict: dict[str, Any],
    experiment_meta: dict[str, Any],
) -> Path:
    """Section 16: Real Measured Performance Benchmark Report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "05_performance_benchmark_report.md"

    hw = perf_dict["hardware"]
    rows = [
        [
            s["stage_name"],
            f"{s['elapsed_seconds']:.3f} s",
            f"{s['rows_processed']:,}" if s["rows_processed"] else "-",
            f"{s['throughput_rows_per_sec']:,.0f} rows/s" if s["throughput_rows_per_sec"] else "-",
            f"{s['rss_before_mb']:.1f} → {s['rss_after_mb']:.1f} MB",
            f"{s['peak_rss_mb']:.1f} MB",
            s["notes"],
        ]
        for s in perf_dict["stages"]
    ]

    md = f"""# 5. 实际运行性能测试报告

> 所有耗时与内存指标均为本次真实执行实测值（由 `time.perf_counter()` 与 OS `resource.getrusage` / `psutil` 采集），无任何虚构数据。

## 5.1 硬件与运行环境

- **操作系统**: `{hw['os']}`
- **架构**: `{hw['machine']}` ({hw['processor']})
- **Python**: `{hw['python_version']}`
- **逻辑 CPU 核心数**: {hw['cpu_count_logical']}
- **总物理内存**: {hw['total_ram_gb']} GB
- **本次任务整体峰值 RSS 内存**: **{perf_dict['overall_peak_rss_mb']:.1f} MB**
- **数据规模**: `{experiment_meta.get('symbol')}` `{experiment_meta.get('date')}` ({experiment_meta.get('clean_trade_count', 0):,} 笔真实逐笔成交)

## 5.2 分阶段实测耗时与吞吐

{_md_table(["阶段", "耗时", "处理规模", "吞吐速率", "RSS 变化", "峰值 RSS", "备注"], rows)}
"""
    path.write_text(md, encoding="utf-8")
    (out_dir / "performance_benchmark.json").write_text(json.dumps(perf_dict, indent=2), encoding="utf-8")
    return path
