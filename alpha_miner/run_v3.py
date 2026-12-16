from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.alpha_discovery.discovery import compute_trade_metrics
from src.alpha_discovery.v3_engines import (
    V3_EXEC_PROFILES,
    build_combined_v3_portfolio,
    build_engine_candidates_table,
    run_engine_c_cross_sectional_pair,
    run_meta_labeling_engine,
)
from src.data_engine.multisource import load_macro_calendar
from src.feature_engine.v3_factors import (
    add_cross_sectional_features,
    build_symbol_v3_dataframe,
    build_v3_master_panel,
)
from src.utils.config import (
    PerformanceTracker,
    get_code_version,
    hash_dict,
    load_config,
    resolve_path,
)
from src.utils.logging_utils import get_logger

logger = get_logger("alpha_miner.v3")


def run_v3_multisymbol_contamination_audit(
    sym_raw_inputs: dict[str, dict[str, pl.DataFrame]],
    probe_ts_ms: int,
    macro_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strict v3 Multi-Symbol Future Data Contamination Test.

    Mutates ALL future 1m klines, 5m OI metrics, 1m premium, 1m spot, and funding
    across ALL 4 symbols strictly for `available_time_ms > probe_ts_ms`, rebuilds the entire
    cross-sectional panel, and asserts ZERO change at `probe_ts_ms` for every symbol & column!
    """
    def _build(inputs):
        frames = []
        for sym, d in inputs.items():
            frames.append(
                build_symbol_v3_dataframe(
                    sym, d["klines"], d["metrics"], d["premium"], d["spot"], d["funding"], d.get("coinbase"), macro_events
                )
            )
        return add_cross_sectional_features(pl.concat(frames, how="vertical_relaxed"))

    orig = _build(sym_raw_inputs).filter(pl.col("timestamp") == probe_ts_ms).sort("symbol")

    def _mut_df(df: pl.DataFrame | None) -> pl.DataFrame | None:
        if df is None or df.height == 0:
            return df
        exprs = []
        for c in df.columns:
            if c in ("available_time_ms", "open_time_ms"):
                exprs.append(pl.col(c))
            else:
                exprs.append(
                    pl.when(pl.col("available_time_ms") > probe_ts_ms)
                    .then(pl.col(c) * 2.7 + 77.0)
                    .otherwise(pl.col(c))
                    .alias(c)
                )
        return df.select(exprs)

    mut_inputs = {
        sym: {k: _mut_df(v) for k, v in d.items()}
        for sym, d in sym_raw_inputs.items()
    }
    mut = _build(mut_inputs).filter(pl.col("timestamp") == probe_ts_ms).sort("symbol")

    leaked: list[dict[str, Any]] = []
    if orig.height != mut.height or orig.height == 0:
        return {"passed": False, "error": f"Row mismatch at probe_ts={probe_ts_ms}: orig={orig.height} mut={mut.height}", "leaked_columns": []}

    for r_idx in range(orig.height):
        ro = orig.row(r_idx, named=True)
        rm = mut.row(r_idx, named=True)
        for col, v1 in ro.items():
            v2 = rm[col]
            if isinstance(v1, (float, np.floating)):
                if not (np.isnan(v1) and np.isnan(v2)) and not np.isclose(v1, v2, rtol=0.0, atol=1e-10):
                    leaked.append({"symbol": ro["symbol"], "column": col, "orig": float(v1), "mut": float(v2)})
            elif v1 != v2:
                leaked.append({"symbol": ro["symbol"], "column": col, "orig": v1, "mut": v2})

    return {
        "passed": len(leaked) == 0,
        "probe_ts_ms": int(probe_ts_ms),
        "symbols_checked": orig.height,
        "features_checked_per_symbol": len(orig.columns),
        "leaked_columns": leaked,
    }


def run_weekly_walk_forward(
    cand_a: pl.DataFrame,
    cand_b: pl.DataFrame,
    panel_df: pl.DataFrame,
    dates: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """True 90-day Weekly Walk-Forward Rolling Validation (42d Train + 14d Val -> 7d Untouched OOS)."""
    if len(dates) < 63:
        return {"mode": "insufficient_days", "folds": []}

    def _day_ts(d_str: str) -> int:
        return int(dt.datetime.strptime(d_str, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)

    folds: list[dict[str, Any]] = []
    oos_by_prof: dict[str, list[float]] = {p: [] for p in V3_EXEC_PROFILES}

    # Step forward 7 days at a time from day index 56 to end
    cursor = 56
    fold_i = 0
    while cursor + 7 <= len(dates):
        w_start_d = dates[max(0, cursor - 56)]
        val_start_d = dates[cursor - 14]
        te_start_d = dates[cursor]
        te_end_d = dates[min(cursor + 6, len(dates) - 1)]

        w_start_ts = _day_ts(w_start_d)
        val_start_ts = _day_ts(val_start_d)
        te_start_ts = _day_ts(te_start_d)
        te_end_ts = _day_ts(te_end_d) + 86_400_000

        ca_win = cand_a.filter((pl.col("timestamp") >= w_start_ts) & (pl.col("timestamp") < te_end_ts))
        cb_win = cand_b.filter((pl.col("timestamp") >= w_start_ts) & (pl.col("timestamp") < te_end_ts))
        pan_win = panel_df.filter((pl.col("timestamp") >= w_start_ts) & (pl.col("timestamp") < te_end_ts))

        ra = run_meta_labeling_engine(ca_win, "ENGINE_A_FADE", val_start_ts, te_start_ts, embargo_ms=43_200_000, seed=seed + fold_i)
        rb = run_meta_labeling_engine(cb_win, "ENGINE_B_TREND", val_start_ts, te_start_ts, embargo_ms=43_200_000, seed=seed + fold_i)
        rc = run_engine_c_cross_sectional_pair(pan_win, val_start_ts, te_start_ts, rebalance_hours=4, embargo_ms=43_200_000, seed=seed + fold_i)

        fold_row: dict[str, Any] = {
            "fold": fold_i,
            "train_val_window": f"{w_start_d}..{dates[cursor - 1]}",
            "oos_week": f"{te_start_d}..{te_end_d}",
        }
        for pname in V3_EXEC_PROFILES:
            w_rets = []
            for er in (ra, rb, rc):
                if er.get("status") != "ok":
                    continue
                for tr in er.get("test_trades", {}).get(pname, []):
                    w_rets.append(float(tr["weighted_net_bps"]))
                    oos_by_prof[pname].append(float(tr["weighted_net_bps"]))
            fm = compute_trade_metrics(np.asarray(w_rets, dtype=np.float64), seed=seed)
            fold_row[f"n_{pname}"] = fm["trade_count"]
            fold_row[f"wr_{pname}"] = fm["win_rate"]
            fold_row[f"avg_{pname}"] = fm["avg_net_return_bps"]
            fold_row[f"tot_{pname}"] = fm["total_net_return_bps"]
        folds.append(fold_row)
        cursor += 7
        fold_i += 1

    overall = {p: compute_trade_metrics(np.asarray(oos_by_prof[p], dtype=np.float64), seed=seed) for p in V3_EXEC_PROFILES}
    return {"mode": "weekly_walk_forward_90d", "n_folds": len(folds), "folds": folds, "overall": overall}


def _build_v3_markdown_report(out_path: Path, bundle: dict[str, Any]) -> Path:
    meta = bundle["experiment_meta"]
    contam = bundle["contamination_test"]
    engs = bundle["engines"]
    port = bundle["portfolio_30d_oos"]
    wf = bundle["weekly_walk_forward"]

    def tbl(headers: list[str], rows: list[list[Any]]) -> str:
        if not rows:
            return "_No data._\n"
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(str(x) for x in r) + " |")
        return "\n".join(lines) + "\n"

    # Engine x Profile matrix
    ep_rows = []
    for ename in ("ENGINE_A_FADE", "ENGINE_B_TREND", "ENGINE_C_PAIR"):
        er = engs.get(ename, {})
        if er.get("status") != "ok":
            ep_rows.append([ename, er.get("status", "N/A"), "-", "-", "-", "-", "-", "-"])
            continue
        for pname in ("taker_12bps", "maker_penetrate_5bps", "vip_maker_2bps"):
            pr = er["profiles"][pname]
            tr, va, te = pr["train"], pr["val"], pr["test_meta_filtered"]
            raw = pr.get("test_primary_unfiltered", {})
            verdict = "✅ PASS (CI>0)" if pr["passed_oos"] else ("🟡 POS_MEAN" if pr["positive_oos_mean"] else "❌ FAIL")
            ep_rows.append(
                [
                    ename,
                    pname,
                    verdict,
                    f"{tr['avg_net_return_bps']:+.2f} (n={tr['trade_count']})",
                    f"{va['avg_net_return_bps']:+.2f} (n={va['trade_count']})",
                    f"{te['avg_net_return_bps']:+.2f} (n={te['trade_count']}, WR={te['win_rate']*100:.0f}%, PF={te['profit_factor']:.2f})",
                    f"[{te['ci95_low_bps']:+.2f}, {te['ci95_high_bps']:+.2f}]",
                    f"毛={te.get('avg_gross_bps', 0):+.2f} | 未过滤={raw.get('avg_net_return_bps', 0):+.2f}" if raw else f"毛={te.get('avg_gross_bps', 0):+.2f}",
                ]
            )

    # Portfolio comparison
    p_rows = []
    for pname in ("taker_12bps", "maker_penetrate_5bps", "vip_maker_2bps"):
        all_c = port[pname]["all_engines_combined"]
        vg_c = port[pname]["val_gated_portfolio"]
        p_rows.append(
            [
                pname,
                f"n={all_c['trade_count']} | WR={all_c['win_rate']*100:.1f}% | 均={all_c['avg_net_return_bps']:+.2f}bps | PF={all_c['profit_factor']:.2f} | PnL=${all_c['total_pnl_usd']:+.2f} ({all_c['return_pct']:+.2f}%) | DD={all_c['max_drawdown_pct']:.2f}%",
                f"n={vg_c['trade_count']} | WR={vg_c['win_rate']*100:.1f}% | 均={vg_c['avg_net_return_bps']:+.2f}bps | PF={vg_c['profit_factor']:.2f} | PnL=${vg_c['total_pnl_usd']:+.2f} ({vg_c['return_pct']:+.2f}%) | DD={vg_c['max_drawdown_pct']:.2f}%",
            ]
        )

    # Walk-forward rows
    wf_rows = [
        [
            f"W{f['fold'] + 1}",
            f["oos_week"],
            f"n={f['n_taker_12bps']} | {f['avg_taker_12bps']:+.2f}bps (总{f['tot_taker_12bps']:+.1f})",
            f"n={f['n_maker_penetrate_5bps']} | {f['avg_maker_penetrate_5bps']:+.2f}bps (总{f['tot_maker_penetrate_5bps']:+.1f})",
            f"n={f['n_vip_maker_2bps']} | {f['avg_vip_maker_2bps']:+.2f}bps (总{f['tot_vip_maker_2bps']:+.1f})",
        ]
        for f in wf.get("folds", [])
    ]

    wf_ov = wf.get("overall", {})

    md = f"""# 7. Alpha Miner v3 — 90天 × 4主流币 × 三引擎 × Meta-Labeling × 保守穿透Maker 研究报告

> **研究跨度**: `{meta['dates'][0]}` → `{meta['dates'][-1]}`（共 **90 个完整 UTC 日**，覆盖 `{', '.join(meta['symbols'])}` 共 **{meta['panel_rows']:,}** 条 1m 多源对齐样本）
> **严格切分**: 训练集 `Days 1–45` → 验证集 `Days 46–60` → **完全未触碰跨月独立测试集 `Days 61–90`（整整 30 天，24h Embargo 隔离）**
> **多源数据**: 1m 精确主动买卖 K 线 + 5m OI/大户散户多空比 + 1m 永续溢价 + 1m 币安现货基差 + 资金费率 + Coinbase BTC-USD 现货溢价 (`available={meta['coinbase_available']}`) + 事前宏观日历
> **多币种多源未来数据污染审计**: **`PASSED={contam['passed']}`**（检查 {contam['symbols_checked']} 个币种 × {contam['features_checked_per_symbol']} 维特征，泄漏数=`{len(contam['leaked_columns'])}`）

## 7.1 三大引擎 × 三种执行模型 30日跨月样本外全景成绩单

> **执行模型说明**：
> - `taker_12bps`：市价 Taker 进出（双边 10 bps 手续费 + 2 bps 滑点 = 12 bps）
> - `maker_penetrate_5bps`：**保守穿透式 Maker 限价入场**（仅当后续 K 线严格穿透挂单价 >= 1.5 bps 才成交，否则超时撤单；Maker 2 bps 进/止盈，Taker 5 bps + 1 bps 滑点止损，真实计入逆向选择）
> - `vip_maker_2bps`：VIP 保守穿透 Maker（Maker 0.5 bps，Taker 1.5 bps + 0.5 bps 滑点）

{tbl(["引擎", "执行档位", "OOS结论", "训练集45d", "验证集15d", "独立测试集30d (Meta过滤后)", "测试集95% CI", "毛收益与Meta过滤前对照"], ep_rows)}

## 7.2 30日独立测试集组合净值汇总（三引擎合并 vs 验证集门控部署）

{tbl(["执行档位", "全三引擎等权组合 (30天OOS)", "严格验证集门控部署组合 (仅启用Val>0引擎)"], p_rows)}

## 7.3 跨季度逐周滚动 Walk-Forward 样本外验证 ({wf.get('n_folds', 0)} 周独立 OOS)

- **Taker 12 bps 汇总**: n=`{wf_ov.get('taker_12bps', {}).get('trade_count', 0)}` | WR=`{wf_ov.get('taker_12bps', {}).get('win_rate', 0)*100:.1f}%` | 均净=`{wf_ov.get('taker_12bps', {}).get('avg_net_return_bps', 0):+.2f} bps` | 95% CI=`[{wf_ov.get('taker_12bps', {}).get('ci95_low_bps', 0):+.2f}, {wf_ov.get('taker_12bps', {}).get('ci95_high_bps', 0):+.2f}]`
- **Maker 保守穿透 5 bps 汇总**: n=`{wf_ov.get('maker_penetrate_5bps', {}).get('trade_count', 0)}` | WR=`{wf_ov.get('maker_penetrate_5bps', {}).get('win_rate', 0)*100:.1f}%` | 均净=`{wf_ov.get('maker_penetrate_5bps', {}).get('avg_net_return_bps', 0):+.2f} bps` | 95% CI=`[{wf_ov.get('maker_penetrate_5bps', {}).get('ci95_low_bps', 0):+.2f}, {wf_ov.get('maker_penetrate_5bps', {}).get('ci95_high_bps', 0):+.2f}]`
- **VIP Maker 2 bps 汇总**: n=`{wf_ov.get('vip_maker_2bps', {}).get('trade_count', 0)}` | WR=`{wf_ov.get('vip_maker_2bps', {}).get('win_rate', 0)*100:.1f}%` | 均净=`{wf_ov.get('vip_maker_2bps', {}).get('avg_net_return_bps', 0):+.2f} bps` | 95% CI=`[{wf_ov.get('vip_maker_2bps', {}).get('ci95_low_bps', 0):+.2f}, {wf_ov.get('vip_maker_2bps', {}).get('ci95_high_bps', 0):+.2f}]`

{tbl(["周折", "独立OOS测试周", "Taker 12bps", "Maker穿透 5bps", "VIP Maker 2bps"], wf_rows)}
"""
    out_path.write_text(md, encoding="utf-8")
    return out_path


def run_v3_pipeline(manifest_path: str | None = None, config_path: str | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    root = Path(cfg["_project_root"])
    exp_dir = resolve_path(cfg, cfg["data"]["experiments_dir"])
    feat_dir = resolve_path(cfg, cfg["data"]["features_dir"])
    rep_dir = resolve_path(cfg, cfg["data"]["reports_dir"])
    for d in (exp_dir, feat_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    perf = PerformanceTracker()
    mf_path = Path(manifest_path) if manifest_path else exp_dir / "latest_v3_manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    dates = sorted(manifest["dates"])
    symbols = manifest["symbols"]
    seed = int(cfg["project"]["random_seed"])
    macro_events = load_macro_calendar(resolve_path(cfg, cfg["data"]["macro_calendar_path"]))

    # 1. Build 90-day x 4-symbol master strictly causal dimensionless panel
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    panel_df = build_v3_master_panel(manifest, macro_events)
    panel_pq = feat_dir / f"v3_panel_{dates[0]}_to_{dates[-1]}.parquet"
    panel_df.write_parquet(panel_pq, compression="zstd")
    perf.record("v3_1_build_90d_4sym_panel", t0, r0, rows_processed=panel_df.height, notes=f"{len(symbols)} symbols x {len(dates)} days, {panel_df.width} cols")

    # 2. Strict Multi-Symbol Future Data Contamination Audit on a 10-day real slice!
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    from src.data_engine.multisource import load_funding_rates, load_metrics_5m, load_premium_index_1m
    from src.feature_engine.v3_factors import _read_kline_zips_full

    audit_start_ms = int(dt.datetime.strptime(dates[30], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    audit_end_ms = int(dt.datetime.strptime(dates[42], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    probe_ts_ms = int(dt.datetime.strptime(dates[39], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)

    cb_df = None
    cb_info = manifest.get("coinbase_btc_5m", {})
    if cb_info.get("available") and cb_info.get("path") and Path(cb_info["path"]).exists():
        cb_df = pl.read_parquet(cb_info["path"])

    sym_audit_in: dict[str, dict[str, pl.DataFrame]] = {}
    for sym in symbols:
        k_zips = [Path(x["zip_path"]) for x in manifest["klines_1m"].get(sym, [])]
        p_zips = [Path(x["zip_path"]) for x in manifest["premium_1m"].get(sym, [])]
        s_zips = [Path(x["zip_path"]) for x in manifest["spot_1m"].get(sym, [])]
        m_zips = [Path(x["zip_path"]) for x in manifest["metrics_5m"].get(sym, []) if dates[29] <= x["date"] <= dates[43]]
        k_sub = _read_kline_zips_full(k_zips, audit_start_ms, audit_end_ms)
        if k_sub.height == 0:
            continue
        sym_audit_in[sym] = {
            "klines": k_sub,
            "metrics": load_metrics_5m(m_zips),
            "premium": load_premium_index_1m(p_zips).filter((pl.col("available_time_ms") >= audit_start_ms) & (pl.col("available_time_ms") <= audit_end_ms + 60_000)),
            "spot": _read_kline_zips_full(s_zips, audit_start_ms, audit_end_ms),
            "funding": load_funding_rates(manifest["funding"].get(sym, [])),
            "coinbase": cb_df,
        }
    # Use exact aligned timestamp present in audit slice
    common_ts = sym_audit_in[symbols[0]]["klines"]["available_time_ms"].to_numpy()
    probe_exact = int(common_ts[np.searchsorted(common_ts, probe_ts_ms, side="left")])
    contam_res = run_v3_multisymbol_contamination_audit(sym_audit_in, probe_exact, macro_events)
    if not contam_res["passed"]:
        raise RuntimeError(f"CRITICAL v3 multi-symbol leakage: {contam_res['leaked_columns'][:5]}")
    perf.record("v3_2_multisymbol_contamination_audit", t0, r0, rows_processed=len(sym_audit_in), notes=f"PASSED={contam_res['passed']}, cols={contam_res['features_checked_per_symbol']}")

    # 3. Strict 45d Train / 15d Val / 30d Cross-Month OOS Split Boundaries
    val_start_d = dates[45]
    test_start_d = dates[60]
    val_start_ts = int(dt.datetime.strptime(val_start_d, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    test_start_ts = int(dt.datetime.strptime(test_start_d, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)

    # 4. Run Three Orthogonal Engines (A: Fade, B: Trend Pullback, C: Cross-Sectional Pair)
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    cand_a = build_engine_candidates_table(panel_df, "ENGINE_A_FADE")
    cand_b = build_engine_candidates_table(panel_df, "ENGINE_B_TREND")
    res_a = run_meta_labeling_engine(cand_a, "ENGINE_A_FADE", val_start_ts, test_start_ts, seed=seed)
    res_b = run_meta_labeling_engine(cand_b, "ENGINE_B_TREND", val_start_ts, test_start_ts, seed=seed)
    res_c = run_engine_c_cross_sectional_pair(panel_df, val_start_ts, test_start_ts, rebalance_hours=4, seed=seed)

    engines_map = {
        "ENGINE_A_FADE": res_a,
        "ENGINE_B_TREND": res_b,
        "ENGINE_C_PAIR": res_c,
    }
    portfolio_30d = build_combined_v3_portfolio(engines_map, initial_capital=10_000.0, base_notional=2_000.0)
    perf.record("v3_3_three_engines_meta_and_maker", t0, r0, rows_processed=cand_a.height + cand_b.height, notes=f"candA={cand_a.height}, candB={cand_b.height}")

    # 5. Weekly Walk-Forward Rolling Validation across the 90-day span
    t0, r0 = time.perf_counter(), perf.current_rss_mb()
    wf_res = run_weekly_walk_forward(cand_a, cand_b, panel_df, dates, seed=seed)
    perf.record("v3_4_weekly_walk_forward", t0, r0, rows_processed=wf_res.get("n_folds", 0), notes=f"weeks={wf_res.get('n_folds', 0)}")

    # 6. Regime distribution & symbol price summary for dashboard
    reg_dist = {}
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE"):
        c_cnt = int(panel_df.filter(pl.col("regime_v3") == reg).height)
        reg_dist[reg] = {"count": c_cnt, "pct": round(c_cnt / max(panel_df.height, 1) * 100.0, 2)}

    # Build lightweight 1h resampled panel for ultra-fast 90-day 4-symbol charting in Streamlit
    hourly_pq = feat_dir / f"v3_hourly_{dates[0]}_to_{dates[-1]}.parquet"
    panel_1h = (
        panel_df.with_columns(((pl.col("timestamp") // 3_600_000) * 3_600_000).alias("hour_ts"))
        .group_by(["symbol", "hour_ts"])
        .agg(
            pl.col("close").last().alias("close"),
            pl.col("regime_v3").last().alias("regime_v3"),
            pl.col("perp_premium_bps").mean().alias("perp_premium_bps"),
            pl.col("spot_basis_bps").mean().alias("spot_basis_bps"),
            pl.col("cb_prem_bps").mean().alias("cb_prem_bps"),
            pl.col("oi_chg_4h_pct").last().alias("oi_chg_4h_pct"),
            pl.col("funding_rate_bps").last().alias("funding_rate_bps"),
            pl.col("rv_4h_bps").last().alias("rv_4h_bps"),
        )
        .sort(["symbol", "hour_ts"])
    )
    panel_1h.write_parquet(hourly_pq, compression="zstd")

    t_first = int(panel_df["timestamp"].min())
    t_last = int(panel_df["timestamp"].max())
    active_macro = [ev for ev in macro_events if t_first <= ev["timestamp_ms"] <= t_last]

    experiment_meta = {
        "version": "v3_90d_4sym_3engine",
        "symbols": symbols,
        "dates": dates,
        "date_span": f"{dates[0]}_to_{dates[-1]}",
        "panel_rows": panel_df.height,
        "panel_cols": panel_df.width,
        "panel_parquet": str(panel_pq),
        "hourly_parquet": str(hourly_pq),
        "train_period": f"{dates[0]}..{dates[44]} (45d)",
        "val_period": f"{dates[45]}..{dates[59]} (15d)",
        "test_period": f"{dates[60]}..{dates[-1]} (30d Cross-Month OOS)",
        "val_start_ts": val_start_ts,
        "test_start_ts": test_start_ts,
        "coinbase_available": bool(cb_info.get("available")),
        "code_version": get_code_version(root),
        "config_hash": hash_dict(cfg),
        "random_seed": seed,
    }

    bundle = {
        "experiment_meta": experiment_meta,
        "contamination_test": contam_res,
        "regime_distribution": reg_dist,
        "macro_events": active_macro,
        "engines": engines_map,
        "portfolio_30d_oos": portfolio_30d,
        "weekly_walk_forward": wf_res,
        "performance": perf.to_dict(),
    }

    rep_path = _build_v3_markdown_report(rep_dir / "07_v3_90day_4sym_report.md", bundle)
    bundle["report_path"] = str(rep_path)

    out_json = exp_dir / f"experiment_v3_{dates[0]}_to_{dates[-1]}.json"
    out_json.write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    (exp_dir / "latest_v3_experiment.json").write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    logger.info("Alpha Miner v3 complete! Report: %s", rep_path)
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Alpha Miner v3 — 90-Day x 4-Symbol 3-Engine Meta-Labeling Pipeline")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    res = run_v3_pipeline(manifest_path=args.manifest, config_path=args.config)
    m = res["experiment_meta"]
    print("\n=== Alpha Miner v3 Run Complete ===")
    print(f"Span: {m['date_span']} | Symbols: {m['symbols']} | Panel rows: {m['panel_rows']:,}")
    print(f"Contamination Audit Passed: {res['contamination_test']['passed']} ({res['contamination_test']['features_checked_per_symbol']} features x {res['contamination_test']['symbols_checked']} symbols)")
    for en in ("ENGINE_A_FADE", "ENGINE_B_TREND", "ENGINE_C_PAIR"):
        er = res["engines"][en]
        if er.get("status") != "ok":
            print(f"  {en}: {er.get('status')}")
            continue
        p12 = er["profiles"]["taker_12bps"]["test_meta_filtered"]
        p5 = er["profiles"]["maker_penetrate_5bps"]["test_meta_filtered"]
        p2 = er["profiles"]["vip_maker_2bps"]["test_meta_filtered"]
        print(
            f"  {en:15s} | 30d OOS: "
            f"Taker12={p12['avg_net_return_bps']:+.2f}bp(n={p12['trade_count']}) | "
            f"Maker5={p5['avg_net_return_bps']:+.2f}bp(n={p5['trade_count']},WR={p5['win_rate']*100:.0f}%) | "
            f"VIP2={p2['avg_net_return_bps']:+.2f}bp(n={p2['trade_count']},WR={p2['win_rate']*100:.0f}%)"
        )
    print(f"Report: {res['report_path']}")


if __name__ == "__main__":
    main()
