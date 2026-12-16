from __future__ import annotations

import datetime as dt
import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from engine.factors.factor_engine import (
    build_symbol_15m_factors,
    fuse_cross_sectional_and_news_events,
)
from engine.news_intel.intel import (
    detect_endogenous_cross_market_shocks,
    enrich_macro_post_release_surprise,
    seed_scheduled_macro_calendar,
)
from engine.registry.store import STUDIO_ROOT, StudioRegistry
from engine.strategies.swing_engines import (
    EXEC_PROFILES,
    _package_strategy_result,
    run_strategy_1_trend_pullback,
    run_strategy_3_event_crowding,
    run_strategy_macro_trend_v2,
    run_strategy_xs_lowvol_mom,
)


def run_studio_contamination_audit(
    sym_inputs: dict[str, dict[str, pl.DataFrame | None]],
    events: list[dict[str, Any]],
    probe_ts_ms: int,
) -> dict[str, Any]:
    """Strict 15-Symbol Multi-Source + 3-Layer News Future Data Contamination Audit.

    Mutates ALL future price bars, spot bars, premium bars, OI metrics, funding rates,
    AND adds violent fake future news events strictly at `timestamp > probe_ts_ms`.
    Asserts ZERO difference across all symbols and all causal factor + news-decay columns at `probe_ts_ms`!
    """
    def _build(inp, ev_list):
        frames = [
            build_symbol_15m_factors(s, d["fut"], d["spot"], d["prem"], d["fund"], d["met"], d.get("cb"))
            for s, d in inp.items()
        ]
        return fuse_cross_sectional_and_news_events(pl.concat(frames, how="vertical_relaxed"), ev_list)

    orig = _build(sym_inputs, events).filter(pl.col("timestamp") == probe_ts_ms).sort("symbol")

    def _mut(df: pl.DataFrame | None) -> pl.DataFrame | None:
        if df is None or df.height == 0:
            return df
        exprs = []
        for c in df.columns:
            if c in ("available_time_ms", "open_time_ms"):
                exprs.append(pl.col(c))
            else:
                exprs.append(
                    pl.when(pl.col("available_time_ms") > probe_ts_ms)
                    .then(pl.col(c) * 2.3 + 55.0)
                    .otherwise(pl.col(c))
                    .alias(c)
                )
        return df.select(exprs)

    mut_inp = {s: {k: _mut(v) for k, v in d.items()} for s, d in sym_inputs.items()}
    # Also inject a violent fake future news event 15m AFTER probe_ts!
    mut_events = list(events) + [
        {
            "event_id": "FAKE_FUTURE_NEWS",
            "timestamp_ms": probe_ts_ms + 900_000,
            "timestamp_utc": "2099-01-01T00:00:00Z",
            "layer": "CRYPTO_NEWS",
            "category": "SECURITY",
            "title": "Contamination Test Future Event",
            "source": "TEST",
            "impact_tier": 1,
            "surprise_score": -3.0,
            "half_life_hours": 24.0,
        }
    ]
    mut = _build(mut_inp, mut_events).filter(pl.col("timestamp") == probe_ts_ms).sort("symbol")

    leaked: list[dict[str, Any]] = []
    if orig.height != mut.height or orig.height == 0:
        return {"passed": False, "error": f"Row mismatch orig={orig.height} mut={mut.height}", "leaked_columns": []}

    for r_i in range(orig.height):
        ro = orig.row(r_i, named=True)
        rm = mut.row(r_i, named=True)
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
        "features_per_symbol": len(orig.columns),
        "leaked_columns": leaked,
    }


def run_studio_experiment(
    registry: StudioRegistry | None = None,
    manifest_path: Path | None = None,
    job_id: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute full standardized Alpha Miner Studio 180-day x Top-15 experiment and persist to SQLite."""
    reg = registry or StudioRegistry()
    mf_p = manifest_path or (STUDIO_ROOT / "storage" / "lake_manifest.json")
    if not mf_p.exists():
        raise FileNotFoundError(f"Data lake manifest not found: {mf_p}. Run scripts/sync_studio_data.py first.")
    manifest = json.loads(mf_p.read_text(encoding="utf-8"))
    symbols: list[str] = manifest["symbols"]
    dates: list[str] = manifest["dates"]
    t_start_all = time.perf_counter()

    def _prog(pct: int, msg: str):
        if job_id:
            reg.upsert_job(job_id, "RUN_EXPERIMENT", "RUNNING", pct, msg)

    _prog(5, f"Loading 180-day Parquet lake for {len(symbols)} symbols...")
    seed_scheduled_macro_calendar(reg)

    cb_df = None
    if manifest.get("coinbase_15m_parquet") and Path(manifest["coinbase_15m_parquet"]).exists():
        cb_df = pl.read_parquet(manifest["coinbase_15m_parquet"])

    sym_raw: dict[str, dict[str, pl.DataFrame | None]] = {}
    frames: list[pl.DataFrame] = []
    for sym in symbols:
        sp = manifest["symbol_parquets"][sym]
        fut = pl.read_parquet(sp["fut_15m"])
        spot = pl.read_parquet(sp["spot_15m"]) if Path(sp["spot_15m"]).exists() else None
        prem = pl.read_parquet(sp["prem_15m"]) if Path(sp["prem_15m"]).exists() else None
        fund = pl.read_parquet(sp["funding"]) if Path(sp["funding"]).exists() else None
        met = pl.read_parquet(sp["metrics_5m"]) if Path(sp["metrics_5m"]).exists() else None
        sym_raw[sym] = {"fut": fut, "spot": spot, "prem": prem, "fund": fund, "met": met, "cb": cb_df}
        frames.append(build_symbol_15m_factors(sym, fut, spot, prem, fund, met, cb_df))

    raw_panel = pl.concat(frames, how="vertical_relaxed")

    _prog(22, "Detecting 15-coin endogenous shocks & fusing 3-layer News Intelligence...")
    detect_endogenous_cross_market_shocks(raw_panel, reg)
    all_events = enrich_macro_post_release_surprise(raw_panel, reg)
    panel_df = fuse_cross_sectional_and_news_events(raw_panel, all_events)

    # Save master panel & 1h OHLCV table for instant TradingView Lightweight Charts rendering
    pq_dir = STUDIO_ROOT / "storage" / "parquet"
    panel_pq = pq_dir / "studio_master_panel_15m.parquet"
    hourly_pq = pq_dir / "studio_candles_1h.parquet"
    panel_df.write_parquet(panel_pq, compression="zstd")

    candles_1h = (
        panel_df.with_columns(((pl.col("timestamp") // 3_600_000) * 3_600_000).alias("hour_ts"))
        .group_by(["symbol", "hour_ts"])
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("quote_vol").sum().alias("volume"),
            pl.col("regime").last().alias("regime"),
            pl.col("perp_prem_bps").mean().alias("perp_prem_bps"),
            pl.col("funding_rate_bps").last().alias("funding_rate_bps"),
            pl.col("cb_prem_bps").mean().alias("cb_prem_bps"),
            pl.col("event_decay_score").last().alias("event_decay_score"),
        )
        .sort(["symbol", "hour_ts"])
    )
    candles_1h.write_parquet(hourly_pq, compression="zstd")

    # Strict 15-Symbol + 3-Layer News Future Contamination Audit (on trailing 25-day slice)
    _prog(38, "Running 15-symbol + 3-layer News Future Data Contamination Audit...")
    audit_start_ms = int(dt.datetime.strptime(dates[70], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    audit_end_ms = int(dt.datetime.strptime(dates[95], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    probe_target = int(dt.datetime.strptime(dates[88], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)

    audit_sub = {}
    for s, d in sym_raw.items():
        audit_sub[s] = {
            k: (
                v.filter((pl.col("available_time_ms") >= audit_start_ms) & (pl.col("available_time_ms") <= audit_end_ms))
                if (v is not None and v.height > 0)
                else v
            )
            for k, v in d.items()
        }
    btc_ts = audit_sub[symbols[0]]["fut"]["available_time_ms"].to_numpy()
    probe_exact = int(btc_ts[np.searchsorted(btc_ts, probe_target, side="left")])
    contam = run_studio_contamination_audit(audit_sub, all_events, probe_exact)
    if not contam["passed"]:
        raise RuntimeError(f"CRITICAL Studio leakage detected: {contam['leaked_columns'][:5]}")

    # Strict Chronological Split: First 90 days In-Sample -> Last 90 days (3 FULL UNTOUCHED MONTHS!) OOS!
    oos_split_date = dates[len(dates) // 2]
    oos_start_ts = int(dt.datetime.strptime(oos_split_date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)

    _prog(55, "Running 6h-48h strategies across 3 execution models over 180 days (90d OOS)...")
    exp_id = f"EXP_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    strategy_records: list[dict[str, Any]] = []
    by_prof_all: dict[str, list[dict[str, Any]]] = {}

    for pname, prof in EXEC_PROFILES.items():
        r_xs_rule = run_strategy_xs_lowvol_mom(panel_df, oos_start_ts, prof, rebalance_hours=48, top_k=3, hold_k=5, walk_forward_ridge=False, seed=seed)
        r_xs_wf = run_strategy_xs_lowvol_mom(panel_df, oos_start_ts, prof, rebalance_hours=48, top_k=3, hold_k=5, walk_forward_ridge=True, seed=seed)
        r_trend_v2 = run_strategy_macro_trend_v2(panel_df, oos_start_ts, prof, seed=seed)
        r_trend_v1 = run_strategy_1_trend_pullback(panel_df, oos_start_ts, prof, seed=seed)
        r_event = run_strategy_3_event_crowding(panel_df, oos_start_ts, prof, seed=seed)

        # Build "XS Market-Neutral Ensemble" (structural 50/50 diversification: Fixed LowVol+Mom prior + Rolling WF Ridge)
        xs_ens_trades = sorted(r_xs_rule["all_trades"] + r_xs_wf["all_trades"], key=lambda x: x["exit_time"])
        r_xs_ens = _package_strategy_result("PORTFOLIO_XS_ENSEMBLE", "PORTFOLIO", "48h", pname, xs_ens_trades)
        r_xs_ens["metrics"]["deployed_engines"] = ["STRAT_XS_LOWVOL_MOM", "STRAT_XS_WF_RIDGE"]

        # Build "IS-Gated Portfolio" (deploy ONLY engines with In-Sample 90d avg_net_bps > 0 and PF >= 1.05!)
        is_gated_trades = []
        deployed_names = []
        for r_eng in (r_xs_rule, r_xs_wf, r_trend_v2, r_event):
            m_is = r_eng["metrics"]["in_sample_90d"]
            if m_is["avg_net_bps"] > 0.0 and m_is["profit_factor"] >= 1.05 and m_is["trade_count"] >= 15:
                is_gated_trades.extend(r_eng["all_trades"])
                deployed_names.append(r_eng["name"])
        is_gated_trades.sort(key=lambda x: x["exit_time"])
        r_gated = _package_strategy_result("PORTFOLIO_IS_GATED", "PORTFOLIO", "12h–48h", pname, is_gated_trades)
        r_gated["metrics"]["deployed_engines"] = deployed_names

        prof_list = [r_xs_wf, r_xs_rule, r_xs_ens, r_trend_v2, r_trend_v1, r_event, r_gated]
        by_prof_all[pname] = prof_list

        for rec in prof_list:
            rec["strategy_id"] = f"{exp_id}_{rec['name']}_{pname}"
            rec["experiment_id"] = exp_id
            rec["stress_tests"] = []

    # 14-case stress test suite on Hero Execution Profile (`hybrid_taker_maker_7bps`) for core v2 engines
    _prog(80, "Running 14-case execution fee/slippage/drop stress tests...")
    hero_prof = EXEC_PROFILES["hybrid_taker_maker_7bps"]
    stress_cases = [
        ("baseline_hybrid", 1.0, 1.0, 0.0),
        ("fee_x1.25", 1.25, 1.0, 0.0),
        ("fee_x1.50", 1.50, 1.0, 0.0),
        ("fee_x2.00", 2.00, 1.0, 0.0),
        ("slip_x1.25", 1.0, 1.25, 0.0),
        ("slip_x1.50", 1.0, 1.50, 0.0),
        ("slip_x2.00", 1.0, 2.00, 0.0),
        ("fee_x1.5_slip_x1.5", 1.50, 1.50, 0.0),
        ("signal_drop_10pct", 1.0, 1.0, 0.10),
        ("signal_drop_20pct", 1.0, 1.0, 0.20),
        ("signal_drop_30pct", 1.0, 1.0, 0.30),
        ("pure_taker_12bps", 1.0, 1.0, 0.0),
        ("vip_low_cost_4bps", 1.0, 1.0, 0.0),
        ("extreme_stress_2x", 2.0, 2.0, 0.15),
    ]
    stress_by_name: dict[str, list[dict[str, Any]]] = {
        "STRAT_XS_LOWVOL_MOM": [],
        "STRAT_XS_WF_RIDGE": [],
        "STRAT_MACRO_TREND_V2": [],
    }
    for sc_name, fm, sm, dr in stress_cases:
        p_use = EXEC_PROFILES["taker_12bps"] if sc_name == "pure_taker_12bps" else (EXEC_PROFILES["vip_4bps"] if sc_name == "vip_low_cost_4bps" else hero_prof)
        st_xs1 = run_strategy_xs_lowvol_mom(panel_df, oos_start_ts, p_use, rebalance_hours=48, top_k=3, hold_k=5, fee_mult=fm, slip_mult=sm, walk_forward_ridge=False, seed=seed)
        st_xs2 = run_strategy_xs_lowvol_mom(panel_df, oos_start_ts, p_use, rebalance_hours=48, top_k=3, hold_k=5, fee_mult=fm, slip_mult=sm, walk_forward_ridge=True, seed=seed)
        st_tr2 = run_strategy_macro_trend_v2(panel_df, oos_start_ts, p_use, fee_mult=fm, slip_mult=sm, signal_drop_rate=dr, seed=seed)
        for key, st_obj in (
            ("STRAT_XS_LOWVOL_MOM", st_xs1),
            ("STRAT_XS_WF_RIDGE", st_xs2),
            ("STRAT_MACRO_TREND_V2", st_tr2),
        ):
            stress_by_name[key].append(
                {
                    "case": sc_name, "fee_mult": fm, "slip_mult": sm, "drop_rate": dr,
                    "oos_trades": st_obj["oos_trades"], "win_rate": st_obj["oos_win_rate"],
                    "avg_net_bps": st_obj["oos_avg_net_bps"], "pf": st_obj["oos_profit_factor"],
                    "return_pct": st_obj["oos_return_pct"], "max_dd_pct": st_obj["oos_max_dd_pct"],
                }
            )

    for pname, plist in by_prof_all.items():
        for rec in plist:
            if rec["name"] in stress_by_name and pname == "hybrid_taker_maker_7bps":
                rec["stress_tests"] = stress_by_name[rec["name"]]
            strategy_records.append(rec)

    reg.save_strategies(strategy_records)

    # Generate concise Studio Markdown Report
    rep_dir = STUDIO_ROOT / "storage" / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"{exp_id}_report.md"
    _write_studio_report(rep_path, exp_id, manifest, contam, oos_split_date, by_prof_all, len(all_events), time.perf_counter() - t_start_all)

    elapsed = round(time.perf_counter() - t_start_all, 2)
    exp_summary = {
        "oos_split_date": oos_split_date,
        "oos_start_ts": oos_start_ts,
        "panel_rows": panel_df.height,
        "panel_cols": panel_df.width,
        "news_events_count": len(all_events),
        "coinbase_available": cb_df is not None,
        "elapsed_seconds": elapsed,
        "passed_oos_count_hybrid": sum(1 for r in by_prof_all["hybrid_taker_maker_7bps"] if r["passed_oos"]),
        "passed_oos_count_taker": sum(1 for r in by_prof_all["taker_12bps"] if r["passed_oos"]),
        "passed_oos_count_vip": sum(1 for r in by_prof_all["vip_4bps"] if r["passed_oos"]),
    }

    reg.save_experiment(
        {
            "experiment_id": exp_id,
            "date_span": f"{dates[0]}..{dates[-1]}",
            "symbols": symbols,
            "n_days": len(dates),
            "contamination_passed": contam["passed"],
            "contamination_detail": contam,
            "summary": exp_summary,
            "panel_parquet": str(panel_pq),
            "hourly_parquet": str(hourly_pq),
            "report_path": str(rep_path),
        }
    )

    _prog(100, f"Experiment {exp_id} finished in {elapsed}s!")
    if job_id:
        reg.upsert_job(job_id, "RUN_EXPERIMENT", "DONE", 100, f"Completed {exp_id} in {elapsed}s", {"experiment_id": exp_id})

    return {"experiment_id": exp_id, "summary": exp_summary, "contamination": contam, "report_path": str(rep_path)}


def _write_studio_report(
    out_path: Path,
    exp_id: str,
    manifest: dict[str, Any],
    contam: dict[str, Any],
    oos_split_date: str,
    by_prof: dict[str, list[dict[str, Any]]],
    n_events: int,
    elapsed_s: float,
) -> None:
    lines = [
        f"# Alpha Miner Studio Phase 1 — 180天 × {len(manifest['symbols'])} 币种 × 消息面融合研究报告",
        "",
        f"> **Experiment ID**: `{exp_id}` | **Span**: `{manifest['start_date']} → {manifest['end_date']}` ({manifest['n_days']} 天)",
        f"> **严格切分**: 前 90 天训练/观察 (`< {oos_split_date}`) → **后 90 天（整整 3 个自然月）完全未知 OOS 测试 (`>= {oos_split_date}`)**",
        f"> **多源消息与防泄漏审计**: 3层事件总数=`{n_events}` | Contamination Audit=`PASSED={contam['passed']}` ({contam['symbols_checked']}币 × {contam['features_per_symbol']}维, 0 泄漏) | 耗时=`{elapsed_s:.1f}s`",
        "",
        "## 90 天跨季度未知 OOS 成绩总表（3 种执行模型对比）",
        "",
        "| 策略 | 执行模型 | 状态 | 90d样本内(bps) | 90d未知OOS笔数 | OOS胜率 | OOS毛收益 | **OOS均净(bps)** | Profit Factor | OOS累计收益(%) | 最大回撤(%) | 95% CI (bps) | 说明 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pname in ("hybrid_taker_maker_7bps", "taker_12bps", "vip_4bps"):
        for r in by_prof[pname]:
            mis = r["metrics"]["in_sample_90d"]
            lines.append(
                f"| {r['name']} | {pname} | {r['status']} | {mis['avg_net_bps']:+.2f} (n={mis['trade_count']}) | "
                f"{r['oos_trades']} | {r['oos_win_rate']*100:.1f}% | {r['metrics']['avg_gross_oos_bps']:+.2f} | "
                f"**{r['oos_avg_net_bps']:+.2f}** | {r['oos_profit_factor']:.2f} | {r['oos_return_pct']:+.2f}% | "
                f"{r['oos_max_dd_pct']:.2f}% | [{r['oos_ci95_low']:+.1f}, {r['oos_ci95_high']:+.1f}] | "
                f"{'; '.join(r['failure_reasons']) if r['failure_reasons'] else 'PASSED'} |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
