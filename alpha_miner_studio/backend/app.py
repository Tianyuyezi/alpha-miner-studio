from __future__ import annotations

import datetime as dt
import hashlib
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.blackbox.router import (
    generate_daily_actionable_signals,
    get_historical_buy_sell_chart,
    load_blackbox_summary,
    train_local_blackbox_router,
)
from engine.hft.auto_evolver import LocalHftEvolverDaemon
from engine.hft.hft_engine import load_hft_research_summary, run_hft_research_experiment
from engine.hft.live_data_sync import sync_live_1m_training_lake
from engine.hft.live_monitor import (
    close_live_hft_position,
    get_live_hft_monitor,
    live_paper_daemon,
    reset_live_hft_paper,
    tick_live_hft_paper,
)
from engine.hft.strategy_vault import ensure_vault_seeded, select_vault_strategy, toggle_vault_strategy
from engine.news_intel.intel import classify_headline, fetch_free_live_crypto_news
from engine.paper_trader.runner import PaperTradingEngine
from engine.pipeline import run_studio_experiment
from engine.registry.store import STUDIO_ROOT, StudioRegistry

app = FastAPI(title="Alpha Miner Studio API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

registry = StudioRegistry()
paper_engine = PaperTradingEngine(registry=registry, interval_seconds=60)
hft_evolver = LocalHftEvolverDaemon(retrain_hours=6)


class StatusPatch(BaseModel):
    status: str


class PaperConfigPatch(BaseModel):
    notional_usd: float | None = None
    max_positions: int | None = None
    max_dd_kill_pct: float | None = None
    daily_loss_limit_pct: float | None = None
    exec_profile: str | None = None
    enabled_strategies: list[str] | None = None
    latency_ms: int | None = None
    order_mode: str | None = None


class NewsCreateReq(BaseModel):
    timestamp_utc: str
    category: str = "MACRO_INFLATION"
    title: str
    impact_tier: int = 1
    symbols: str = "ALL"
    forecast_val: float | None = None
    actual_val: float | None = None
    surprise_score: float = 0.0
    half_life_hours: float = 18.0
    notes: str = ""


class JobStartReq(BaseModel):
    job_type: str = "RUN_EXPERIMENT"  # RUN_EXPERIMENT | REFRESH_NEWS


class BlackBoxTrainReq(BaseModel):
    confidence_threshold: float = 0.56
    rebalance_hours: int = 24


class HftRunReq(BaseModel):
    fee_oneway_bps: float | None = None
    slip_oneway_bps: float | None = None
    sl_mult: float = 0.75
    tp_mult: float = 3.2


class HftEvolverRunReq(BaseModel):
    fee_oneway_bps: float = 1.0
    slip_oneway_bps: float = 0.3
    retrain_hours: int = 6
    edge_threshold_bps: float | None = None
    max_dd_veto_pct: float = 6.0


@app.get("/api/health")
def health():
    exp = registry.get_latest_experiment()
    return {
        "status": "ok",
        "has_experiment": exp is not None,
        "latest_experiment_id": exp["experiment_id"] if exp else None,
    }


@app.get("/api/overview")
def get_overview(exec_profile: str = Query("hybrid_taker_maker_7bps")):
    exp = registry.get_latest_experiment()
    if not exp:
        return {"has_data": False}
    strats = registry.list_strategies(experiment_id=exp["experiment_id"], exec_profile=exec_profile)
    # Also fetch equity curves for all 3 execution profiles of PORTFOLIO_IS_GATED & PORTFOLIO_STUDIO_COMBINED
    all_strats = registry.list_strategies(experiment_id=exp["experiment_id"])
    curves_by_profile: dict[str, Any] = {}
    for pname in ("hybrid_taker_maker_7bps", "taker_12bps", "vip_4bps"):
        port_rec = next((s for s in all_strats if s["exec_profile"] == pname and s["name"] == "PORTFOLIO_XS_ENSEMBLE"), None)
        if not port_rec or port_rec["oos_trades"] == 0:
            port_rec = next((s for s in all_strats if s["exec_profile"] == pname and s["name"] == "STRAT_XS_WF_RIDGE"), None)
        if not port_rec or port_rec["oos_trades"] == 0:
            port_rec = next((s for s in all_strats if s["exec_profile"] == pname and s["name"] == "PORTFOLIO_IS_GATED"), None)
        if port_rec:
            det = registry.get_strategy_detail(port_rec["strategy_id"])
            curves_by_profile[pname] = {
                "name": port_rec["name"],
                "oos_trades": port_rec["oos_trades"],
                "oos_return_pct": port_rec["oos_return_pct"],
                "oos_max_dd_pct": port_rec["oos_max_dd_pct"],
                "oos_avg_net_bps": port_rec["oos_avg_net_bps"],
                "oos_profit_factor": port_rec["oos_profit_factor"],
                "equity_curve": det["equity_curve"] if det else [],
            }

    news_recent = registry.list_news_events(limit=15)
    return {
        "has_data": True,
        "experiment": exp,
        "strategies": strats,
        "all_strategies": all_strats,
        "curves_by_profile": curves_by_profile,
        "recent_news": news_recent,
    }


@app.get("/api/market/candles")
def get_market_candles(symbol: str = Query("BTCUSDT"), days: int = Query(90)):
    exp = registry.get_latest_experiment()
    if not exp or not exp.get("hourly_parquet") or not Path(exp["hourly_parquet"]).exists():
        raise HTTPException(status_code=404, detail="Hourly candles parquet not built yet.")

    df = pl.read_parquet(exp["hourly_parquet"]).filter(pl.col("symbol") == symbol).sort("hour_ts")
    if df.height == 0:
        raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found.")
    if days > 0:
        max_t = int(df["hour_ts"].max())
        df = df.filter(pl.col("hour_ts") >= max_t - days * 86_400_000)

    candles = [
        {
            "time": int(r["hour_ts"] // 1000),
            "open": round(float(r["open"]), 4),
            "high": round(float(r["high"]), 4),
            "low": round(float(r["low"]), 4),
            "close": round(float(r["close"]), 4),
            "volume": round(float(r["volume"]), 2),
            "regime": r["regime"],
            "perp_prem_bps": round(float(r["perp_prem_bps"] or 0.0), 3),
            "funding_rate_bps": round(float(r["funding_rate_bps"] or 0.0), 3),
            "cb_prem_bps": round(float(r["cb_prem_bps"] or 0.0), 3),
            "event_decay_score": round(float(r["event_decay_score"] or 0.0), 3),
        }
        for r in df.iter_rows(named=True)
    ]

    t0_ms = int(df["hour_ts"].min())
    t1_ms = int(df["hour_ts"].max())
    events = registry.list_news_events(start_ms=t0_ms, end_ms=t1_ms, limit=250)
    # Snap event timestamps to nearest candle seconds for Lightweight Charts markers
    markers = []
    for ev in reversed(events):
        if ev["symbols"] != "ALL" and symbol not in ev["symbols"]:
            continue
        ts_sec = int((int(ev["timestamp_ms"]) // 3_600_000) * 3600)
        sent = float(ev.get("surprise_score") or ev.get("sentiment") or 0.0)
        tag_map = {
            "MACRO_FED": "FOMC",
            "MACRO_INFLATION": "CPI",
            "MACRO_LABOR": "NFP",
            "SHOCK": "⚡",
            "ETF_FLOW": "ETF",
            "REGULATORY": "REG",
            "EXCHANGE": "EX",
            "SECURITY": "SEC",
        }
        short_lbl = tag_map.get(ev["category"], ev["category"][:4])
        markers.append(
            {
                "time": ts_sec,
                "position": "aboveBar" if sent < 0 else "belowBar",
                "color": "#FFB020" if ev["layer"] == "MACRO_CALENDAR" else ("#00C896" if sent >= 0 else "#FF4D6A"),
                "shape": "circle" if ev["layer"] == "MACRO_CALENDAR" else ("arrowUp" if sent >= 0 else "arrowDown"),
                "text": short_lbl,
                "event_id": ev["event_id"],
            }
        )

    return {
        "symbol": symbol,
        "available_symbols": exp["symbols"],
        "candles": candles,
        "markers": markers[-45:],
        "events": events[:100],
    }


@app.get("/api/news")
def list_news(layer: str | None = None, category: str | None = None, limit: int = 200):
    return {"events": registry.list_news_events(layer=layer, category=category, limit=limit)}


@app.post("/api/news")
def add_custom_news(req: NewsCreateReq):
    try:
        dt_obj = dt.datetime.fromisoformat(req.timestamp_utc.replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ISO timestamp_utc: {exc}")
    t_ms = int(dt_obj.timestamp() * 1000)
    cat, tier, hl, sent, syms = classify_headline(req.title)
    surprise = req.surprise_score
    if req.actual_val is not None and req.forecast_val is not None and surprise == 0.0:
        surprise = round(float(req.actual_val - req.forecast_val), 4)
    eid = "CUST_" + hashlib.sha1(f"{req.timestamp_utc}_{req.title}".encode()).hexdigest()[:12]
    ev = {
        "event_id": eid,
        "timestamp_ms": t_ms,
        "timestamp_utc": dt_obj.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "layer": "CUSTOM",
        "category": req.category or cat,
        "title": req.title,
        "source": "User_Manual_Input",
        "impact_tier": req.impact_tier or tier,
        "symbols": req.symbols or syms,
        "sentiment": sent,
        "forecast_val": req.forecast_val,
        "actual_val": req.actual_val,
        "surprise_score": surprise,
        "half_life_hours": req.half_life_hours or hl,
        "notes": req.notes,
    }
    registry.upsert_news_events([ev])
    return {"ok": True, "event": ev}


@app.get("/api/news/{event_id}/impact")
def get_event_impact(event_id: str, symbol: str = Query("BTCUSDT")):
    all_ev = registry.list_news_events(limit=1000)
    ev = next((e for e in all_ev if e["event_id"] == event_id), None)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found")
    exp = registry.get_latest_experiment()
    if not exp or not Path(exp["hourly_parquet"]).exists():
        return {"event": ev, "window": []}
    t0 = int(ev["timestamp_ms"])
    df = (
        pl.read_parquet(exp["hourly_parquet"])
        .filter((pl.col("symbol") == symbol) & (pl.col("hour_ts") >= t0 - 24 * 3_600_000) & (pl.col("hour_ts") <= t0 + 48 * 3_600_000))
        .sort("hour_ts")
    )
    if df.height == 0:
        return {"event": ev, "symbol": symbol, "window": []}
    # Compute relative return from event bar
    ts_arr = df["hour_ts"].to_numpy()
    idx_ev = int(np.searchsorted(ts_arr, t0, side="left"))
    idx_ev = min(max(idx_ev, 0), df.height - 1)
    p0 = float(df["close"][idx_ev])
    win = [
        {
            "rel_hours": round((int(r["hour_ts"]) - t0) / 3_600_000.0, 1),
            "close": round(float(r["close"]), 4),
            "ret_from_event_bps": round((float(r["close"]) - p0) / max(p0, 1e-9) * 10000.0, 2),
            "perp_prem_bps": round(float(r["perp_prem_bps"] or 0.0), 3),
            "event_decay_score": round(float(r["event_decay_score"] or 0.0), 3),
        }
        for r in df.iter_rows(named=True)
    ]
    return {"event": ev, "symbol": symbol, "window": win}


@app.get("/api/strategies")
def list_strategies(exec_profile: str | None = None):
    exp = registry.get_latest_experiment()
    if not exp:
        return {"strategies": []}
    return {"strategies": registry.list_strategies(experiment_id=exp["experiment_id"], exec_profile=exec_profile)}


@app.get("/api/strategies/{strategy_id}")
def get_strategy(strategy_id: str):
    det = registry.get_strategy_detail(strategy_id)
    if not det:
        raise HTTPException(status_code=404, detail="Strategy not found")
    return det


@app.patch("/api/strategies/{strategy_id}/status")
def patch_strategy_status(strategy_id: str, body: StatusPatch):
    try:
        ok = registry.update_strategy_status(strategy_id, body.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not ok:
        raise HTTPException(status_code=404, detail="Strategy not found")
    return {"ok": True, "strategy_id": strategy_id, "status": body.status}


@app.get("/api/backtest/trade-context")
def get_trade_context(symbol: str, entry_time: int, exit_time: int):
    exp = registry.get_latest_experiment()
    if not exp or not Path(exp["hourly_parquet"]).exists():
        raise HTTPException(status_code=404, detail="Hourly candles missing")
    # For pair trades like 'L[SOL/ETH/BTC] / S[...]', fall back to BTCUSDT
    use_sym = symbol if symbol in exp["symbols"] else "BTCUSDT"
    df = (
        pl.read_parquet(exp["hourly_parquet"])
        .filter((pl.col("symbol") == use_sym) & (pl.col("hour_ts") >= entry_time - 36 * 3_600_000) & (pl.col("hour_ts") <= exit_time + 24 * 3_600_000))
        .sort("hour_ts")
    )
    candles = [
        {
            "time": int(r["hour_ts"] // 1000),
            "open": round(float(r["open"]), 4),
            "high": round(float(r["high"]), 4),
            "low": round(float(r["low"]), 4),
            "close": round(float(r["close"]), 4),
        }
        for r in df.iter_rows(named=True)
    ]
    nearby_news = registry.list_news_events(start_ms=entry_time - 24 * 3_600_000, end_ms=exit_time + 12 * 3_600_000, limit=25)
    return {"symbol": use_sym, "candles": candles, "nearby_news": nearby_news}


@app.get("/api/data/catalog")
def get_data_catalog():
    return {"catalog": registry.list_catalog(), "experiments": registry.list_experiments()}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": registry.list_jobs()}


@app.post("/api/jobs/run")
def start_job(req: JobStartReq):
    jid = f"JOB_{uuid.uuid4().hex[:8]}"
    registry.upsert_job(jid, req.job_type, "QUEUED", 0, "Queued...")

    def _worker():
        try:
            if req.job_type == "REFRESH_NEWS":
                registry.upsert_job(jid, req.job_type, "RUNNING", 30, "Fetching free crypto RSS & Binance announcements...")
                res = fetch_free_live_crypto_news(registry)
                registry.upsert_job(jid, req.job_type, "DONE", 100, f"Fetched {res['fetched_count']} news items", res)
            else:
                res = run_studio_experiment(registry=registry, job_id=jid)
                registry.upsert_job(jid, req.job_type, "DONE", 100, f"Finished {res['experiment_id']}", res["summary"])
        except Exception as exc:
            registry.upsert_job(jid, req.job_type, "FAILED", 0, str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"ok": True, "job_id": jid}


# ---- Phase 2: Real-Time Paper Trading & Risk Control API ----
@app.get("/api/paper/state")
def paper_state():
    return paper_engine.get_state()


@app.post("/api/paper/start")
def paper_start():
    try:
        return paper_engine.start()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/paper/stop")
def paper_stop():
    return paper_engine.stop()


@app.post("/api/paper/tick")
def paper_tick():
    return paper_engine.tick_once()


@app.post("/api/paper/reset")
def paper_reset(initial_capital_usd: float = Query(10000.0)):
    return paper_engine.reset(initial_capital_usd=initial_capital_usd)


@app.post("/api/paper/close/{position_id}")
def paper_close_position(position_id: str):
    try:
        return paper_engine.manual_close(position_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.patch("/api/paper/config")
def paper_update_config(req: PaperConfigPatch):
    return paper_engine.update_config(req.model_dump(exclude_none=True))


@app.get("/api/paper/audit")
def paper_execution_audit():
    return paper_engine.get_execution_audit()


@app.get("/api/paper/l2-probe")
def paper_l2_probe(notional_usd: float = Query(2000.0), latency_ms: int = Query(250)):
    return paper_engine.probe_l2_liquidity(notional_usd=notional_usd, latency_ms=latency_ms)


@app.post("/api/paper/replay-verify")
def paper_replay_verify(steps: int = Query(10)):
    return paper_engine.run_replay_verification(steps=steps)


# ---- Daily Actionable Signals, Historical Buy/Sell Chart & Local Black-Box Model API ----
@app.get("/api/signals/daily")
def api_daily_signals(capital_usd: float = Query(10000.0), gross_exposure_pct: float = Query(20.0)):
    return generate_daily_actionable_signals(registry=registry, capital_usd=capital_usd, gross_exposure_pct=gross_exposure_pct)


@app.get("/api/signals/history-chart")
def api_history_chart(
    symbol: str = Query("BTCUSDT"),
    days: int = Query(90),
    source: str = Query("BLACKBOX_ROUTER"),
):
    try:
        return get_historical_buy_sell_chart(symbol=symbol, days=days, source=source, registry=registry)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/blackbox/summary")
def api_blackbox_summary():
    return load_blackbox_summary(registry=registry)


@app.post("/api/blackbox/train")
def api_blackbox_train(req: BlackBoxTrainReq):
    return train_local_blackbox_router(
        registry=registry,
        confidence_threshold=req.confidence_threshold,
        rebalance_hours=req.rebalance_hours,
    )


# ---- Ultra-Low-Fee High-Frequency Asymmetric-Payoff Research API ----
@app.get("/api/hft/summary")
def api_hft_summary():
    return load_hft_research_summary()


@app.post("/api/hft/run")
def api_hft_run(req: HftRunReq):
    return run_hft_research_experiment(
        fee_oneway_bps=req.fee_oneway_bps,
        slip_oneway_bps=req.slip_oneway_bps,
        sl_mult=req.sl_mult,
        tp_mult=req.tp_mult,
    )


# ---- Local 6h Auto-Evolving HFT Black-Box Engine (Champion vs Challengers Shadow Arena) ----
@app.get("/api/hft/evolver/status")
def api_hft_evolver_status():
    return hft_evolver.get_status()


@app.post("/api/hft/evolver/start")
def api_hft_evolver_start(fee_oneway_bps: float = Query(0.3), retrain_hours: int = Query(6)):
    return hft_evolver.start(fee_oneway_bps=fee_oneway_bps, retrain_hours=retrain_hours)


@app.post("/api/hft/evolver/stop")
def api_hft_evolver_stop():
    return hft_evolver.stop()


@app.post("/api/hft/evolver/run")
def api_hft_evolver_run(req: HftEvolverRunReq):
    return hft_evolver.run_now(
        fee_oneway_bps=req.fee_oneway_bps,
        slip_oneway_bps=req.slip_oneway_bps,
        retrain_hours=req.retrain_hours,
        edge_threshold_bps=req.edge_threshold_bps,
        max_dd_veto_pct=req.max_dd_veto_pct,
    )


@app.get("/api/hft/evolver/live")
def api_hft_evolver_live(symbol: str = Query("BTCUSDT"), refresh: bool = Query(False)):
    return get_live_hft_monitor(symbol=symbol, force_refresh=refresh)


@app.post("/api/hft/evolver/live-tick")
def api_hft_evolver_live_tick(
    symbol: str = Query("BTCUSDT"),
    fee_oneway_bps: float = Query(0.3),
    slip_oneway_bps: float = Query(0.2),
):
    return tick_live_hft_paper(symbol=symbol, fee_oneway_bps=fee_oneway_bps, slip_oneway_bps=slip_oneway_bps)


@app.post("/api/hft/evolver/live-close/{position_id}")
def api_hft_evolver_live_close(position_id: str, symbol: str = Query("BTCUSDT")):
    try:
        return close_live_hft_position(position_id=position_id, symbol=symbol)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/hft/evolver/live-reset")
def api_hft_evolver_live_reset(
    symbol: str = Query("BTCUSDT"),
    fee_oneway_bps: float = Query(1.0),
    slip_oneway_bps: float = Query(0.3),
):
    return reset_live_hft_paper(symbol=symbol, fee_oneway_bps=fee_oneway_bps, slip_oneway_bps=slip_oneway_bps)


@app.post("/api/hft/evolver/live-daemon/start")
def api_hft_live_daemon_start(
    symbol: str = Query("BTCUSDT"),
    fee_oneway_bps: float = Query(1.0),
    slip_oneway_bps: float = Query(0.3),
):
    live_paper_daemon.start(fee_oneway_bps=fee_oneway_bps, slip_oneway_bps=slip_oneway_bps)
    return get_live_hft_monitor(symbol=symbol, force_refresh=False)


@app.post("/api/hft/evolver/live-daemon/stop")
def api_hft_live_daemon_stop(symbol: str = Query("BTCUSDT")):
    live_paper_daemon.stop()
    return get_live_hft_monitor(symbol=symbol, force_refresh=False)


@app.post("/api/hft/evolver/sync-data")
def api_hft_sync_live_training_data():
    return sync_live_1m_training_lake()


@app.get("/api/hft/vault")
def api_hft_vault():
    return ensure_vault_seeded(refresh_rules=False)


@app.post("/api/hft/vault/select/{vault_id}")
def api_hft_vault_select(vault_id: str, symbol: str = Query("BTCUSDT")):
    try:
        select_vault_strategy(vault_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return get_live_hft_monitor(symbol=symbol, force_refresh=False)


@app.post("/api/hft/vault/toggle/{vault_id}")
def api_hft_vault_toggle(
    vault_id: str,
    enabled: bool = Query(...),
    symbol: str = Query("BTCUSDT"),
):
    try:
        toggle_vault_strategy(vault_id, enabled=enabled)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return get_live_hft_monitor(symbol=symbol, force_refresh=False)


@app.post("/api/hft/vault/refresh-5m")
def api_hft_vault_refresh_5m():
    return ensure_vault_seeded(refresh_rules=True)


# Serve built production React frontend if `frontend/dist` exists
DIST_DIR = STUDIO_ROOT / "frontend" / "dist"
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")
