from __future__ import annotations

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from engine.news_intel.intel import classify_headline, compute_causal_event_decay_series
from engine.pipeline import run_studio_contamination_audit
from engine.registry.store import StudioRegistry
from engine.strategies.swing_engines import _simulate_hybrid_swing_numba


def test_studio_01_news_classifier_and_causal_decay():
    cat, tier, hl, sent, syms = classify_headline("BlackRock spot Bitcoin ETF sees record $1.2B daily inflow as BTC surges")
    assert cat == "ETF_FLOW"
    assert tier == 1
    assert sent > 0.0
    assert "BTCUSDT" in syms

    # Causal decay test: event at T=10h MUST have 0.0 score at T=9h, peak at T=10h, half at T=22h (hl=12h)
    ts = np.arange(0, 30, dtype=np.int64) * 3_600_000
    evs = [
        {
            "timestamp_ms": 10 * 3_600_000,
            "layer": "CRYPTO_NEWS",
            "impact_tier": 1,
            "surprise_score": 2.0,
            "half_life_hours": 12.0,
        }
    ]
    dec, pre, act = compute_causal_event_decay_series(ts, evs)
    assert dec[9] == 0.0
    assert np.isclose(dec[10], 2.0, atol=1e-6)
    assert np.isclose(dec[22], 1.0, atol=1e-6)
    assert act[9] == 0.0 and act[10] == 1.0


def test_studio_02_multisymbol_and_news_contamination_zero_leakage():
    n = 800  # > 7d of 15m bars
    t0 = 1_750_000_000_000
    ts = t0 + np.arange(1, n + 1, dtype=np.int64) * 900_000
    probe_ts = int(ts[720])
    rng = np.random.default_rng(17)

    sym_inputs = {}
    for sym, bp in (("BTCUSDT", 60000.0), ("ETHUSDT", 3200.0), ("SOLUSDT", 180.0)):
        c = bp + np.cumsum(rng.normal(0.0, bp * 0.002, size=n))
        fut = pl.DataFrame(
            {
                "open_time_ms": ts - 900_000,
                "available_time_ms": ts,
                "open": c, "high": c * 1.003, "low": c * 0.997, "close": c,
                "volume": rng.uniform(50.0, 200.0, size=n),
                "quote_vol": c * rng.uniform(50.0, 200.0, size=n),
                "trade_count": rng.uniform(500.0, 2000.0, size=n),
                "taker_buy_quote_vol": c * rng.uniform(20.0, 110.0, size=n),
            }
        )
        prem = pl.DataFrame({"available_time_ms": ts, "close": rng.normal(0.0001, 0.0002, size=n)})
        fund = pl.DataFrame({"available_time_ms": np.array([ts[0], probe_ts + 900_000], dtype=np.int64), "funding_rate_bps": np.array([1.0, 9.0])})
        sym_inputs[sym] = {"fut": fut, "spot": fut, "prem": prem, "fund": fund, "met": None, "cb": None}

    past_ev = [{"timestamp_ms": int(ts[700]), "layer": "CRYPTO_NEWS", "impact_tier": 1, "surprise_score": 1.2, "half_life_hours": 12.0}]
    res = run_studio_contamination_audit(sym_inputs, past_ev, probe_ts)
    assert res["symbols_checked"] == 3
    assert res["passed"], f"Studio leakage detected: {res['leaked_columns'][:5]}"


def test_studio_03_hybrid_taker_entry_split_maker_tp():
    n = 40
    ts = 1_750_000_000_000 + np.arange(n, dtype=np.int64) * 900_000
    op = np.full(n, 100.0)
    hi = np.full(n, 100.2)
    lo = np.full(n, 99.8)
    cl = np.full(n, 100.0)
    fb = np.zeros(n)
    # Signal at bar 2 -> Taker fill at bar 3 open (100.0); TP1=100bps (+1.5bps pen => 101.015), TP2=280bps => 102.815
    hi[6] = 101.20  # Hits Leg 1 Maker TP1! Stop moves to breakeven (+70bps trail = 100.70)
    lo[7:11] = 100.80
    hi[10] = 103.00  # Hits Leg 2 Maker TP2!
    taken, ebar, xbar, xcode, gr, cost, fnd, net = _simulate_hybrid_swing_numba(
        np.array([2], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([100.0]), np.array([80.0]), np.array([50.0]), 30,
        op, hi, lo, cl, fb, ts,
        5.0, 1.0, 2.0, 5.0, 1.0, True, 4,
    )
    assert taken[0]
    assert ebar[0] == 3 and xbar[0] == 10 and xcode[0] == 1
    assert np.isclose(gr[0], 190.0)  # 0.5*(100 + 280)
    assert np.isclose(cost[0], 8.0)  # 5+1 entry + 2 Maker TP
    assert np.isclose(net[0], 182.0)


def test_studio_04_registry_and_fastapi_endpoints(tmp_path):
    from backend import app as backend_mod

    reg = StudioRegistry(db_path=tmp_path / "test_studio.db")
    backend_mod.registry = reg
    client = TestClient(backend_mod.app)

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    # Create custom macro event via POST /api/news
    r_n = client.post(
        "/api/news",
        json={
            "timestamp_utc": "2026-10-14T12:30:00Z",
            "category": "MACRO_INFLATION",
            "title": "US CPI Below Forecast",
            "forecast_val": 2.9,
            "actual_val": 2.6,
            "impact_tier": 1,
        },
    )
    assert r_n.status_code == 200
    assert np.isclose(r_n.json()["event"]["surprise_score"], -0.3)

    r_list = client.get("/api/news")
    assert len(r_list.json()["events"]) == 1


def test_studio_05_asof_staleness_guard():
    from engine.factors.factor_engine import _asof

    ts_s = np.array([1_000_000_000_000], dtype=np.int64)
    val_s = np.array([35.385], dtype=np.float64)
    # 1h later is fresh under 12h guard; 13h later MUST expire to NaN (never carry stale funding!)
    ts_q = np.array([ts_s[0] + 3_600_000, ts_s[0] + 13 * 3_600_000], dtype=np.int64)
    res = _asof(ts_q, ts_s, val_s, max_stale_ms=12 * 3_600_000)
    assert np.isclose(res[0], 35.385)
    assert np.isnan(res[1])


def test_studio_06_hysteresis_invvol_dollar_neutral():
    from engine.strategies.swing_engines import _build_hysteresis_invvol_weights

    scores = np.array([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])
    rvs = np.array([500.0, 400.0, 300.0, 200.0, 200.0, 200.0, 150.0, 120.0, 100.0])
    w, lset, sset = _build_hysteresis_invvol_weights(scores, rvs, set(), set(), top_k=3, hold_k=5)
    assert len(lset) == 3 and len(sset) == 3 and lset.isdisjoint(sset)
    # Exact dollar neutrality: sum(w) == 0.0 and gross exposure sum(|w|) == 1.0
    assert np.isclose(np.sum(w), 0.0, atol=1e-9)
    assert np.isclose(np.sum(np.abs(w)), 1.0, atol=1e-9)
    # Lower-vol coin (idx 8, rv=100) gets larger weight than higher-vol coin (idx 6, rv=150)
    assert w[8] > w[6] > 0.0


def test_studio_07_paper_trading_api_and_manual_close(tmp_path):
    from backend import app as backend_mod
    from engine.paper_trader.runner import PaperTradingEngine

    reg = StudioRegistry(db_path=tmp_path / "test_paper.db")
    eng = PaperTradingEngine(registry=reg, interval_seconds=60)
    backend_mod.registry = reg
    backend_mod.paper_engine = eng
    client = TestClient(backend_mod.app)

    st0 = client.get("/api/paper/state").json()
    assert np.isclose(st0["account"]["equity_usd"], 10000.0)
    assert st0["account"]["is_running"] is False

    # Update risk config
    st_cfg = client.patch("/api/paper/config", json={"notional_usd": 3000.0, "max_dd_kill_pct": 6.0}).json()
    assert np.isclose(st_cfg["account"]["notional_usd"], 3000.0)
    assert np.isclose(st_cfg["account"]["max_dd_kill_pct"], 6.0)

    # Run a paper tick (works cleanly in offline sandbox via local parquet fallback or live Binance public)
    st1 = client.post("/api/paper/tick").json()
    assert len(st1["snapshots"]) >= 1
    if st1["open_positions"]:
        pid = st1["open_positions"][0]["position_id"]
        st2 = client.post(f"/api/paper/close/{pid}").json()
        assert all(p["position_id"] != pid for p in st2["open_positions"])

    # Reset cleanly back to $10,000
    st_r = client.post("/api/paper/reset").json()
    assert np.isclose(st_r["account"]["equity_usd"], 10000.0)
    assert len(st_r["open_positions"]) == 0


def test_studio_08_l2_book_sweep_and_size_impact_monotonicity():
    from engine.execution.l2_simulator import build_synthetic_fallback_book, sweep_l2_book

    bk = build_synthetic_fallback_book("SOLUSDT", ref_price=150.0)
    vwap_small, qty_s, lvl_s, imp_s = sweep_l2_book(bk, "BUY", 2_000.0)
    vwap_big, qty_b, lvl_b, imp_b = sweep_l2_book(bk, "BUY", 180_000.0)
    assert vwap_big > vwap_small > bk.mid_price
    assert lvl_b > lvl_s >= 1
    assert imp_b > imp_s > 0.0
    assert np.isclose(vwap_small * qty_s, 2_000.0, rtol=1e-4)


def test_studio_09_l2_maker_fallback_not_100pct_free():
    from engine.execution.l2_simulator import build_synthetic_fallback_book, simulate_l2_execution

    bk = build_synthetic_fallback_book("DOGEUSDT", ref_price=0.15)
    # Run 40 trials with a sizeable order; must see BOTH passive maker fills AND timeout taker fallbacks!
    fills = [
        simulate_l2_execution("DOGEUSDT", "BUY", 12_000.0, 0.15, order_mode="HYBRID_MAKER_FALLBACK", latency_ms=250, live_book=bk, seed=100 + i)
        for i in range(40)
    ]
    n_maker = sum(1 for f in fills if f.maker_filled)
    n_taker = sum(1 for f in fills if not f.maker_filled)
    assert n_maker > 0 and n_taker > 0, f"Expected realistic mix of Maker & Taker fallback, got maker={n_maker}, taker={n_taker}"


def test_studio_10_replay_verification_l2_and_8h_funding_audit(tmp_path):
    from backend import app as backend_mod
    from engine.paper_trader.runner import PaperTradingEngine

    reg = StudioRegistry(db_path=tmp_path / "test_replay.db")
    eng = PaperTradingEngine(registry=reg, interval_seconds=60)
    backend_mod.registry = reg
    backend_mod.paper_engine = eng
    client = TestClient(backend_mod.app)

    # Probe 15-coin L2 liquidity
    pr = client.get("/api/paper/l2-probe?notional_usd=5000&latency_ms=250").json()
    assert pr["total_symbols"] == 15
    assert pr["avg_spread_bps"] > 0.0

    # Run 8-step (16-day) L2 + 8h funding replay verification
    st = client.post("/api/paper/replay-verify?steps=8").json()
    assert len(st["snapshots"]) == 8
    audit = st["audit"]
    assert audit["sample_mode"] == "REPLAY_VERIFY"
    assert audit["trade_orders_count"] >= 6
    assert audit["funding_settlements_count"] > 0
    assert audit["avg_spread_bps"] > 0.0


def test_studio_11_blackbox_trade_type_classification_strictly_causal():
    from engine.blackbox.router import TRADE_TYPE_ORDER, classify_trade_type_vectorized

    df = pl.DataFrame(
        {
            "is_event_active": [1.0, 0.0, 0.0, 0.0, 0.0],
            "event_decay_score": [1.4, 0.0, 0.0, 0.0, 0.0],
            "vol_exp_1h_24h": [2.0, 1.0, 1.0, 1.0, 0.9],
            "perp_prem_z_7d": [0.2, 2.1, 0.3, -0.2, 0.1],
            "funding_z_14d": [0.1, 1.8, 0.2, -0.3, 0.0],
            "ret_72h_bps": [50.0, 40.0, 320.0, -350.0, 20.0],
            "er_72h": [0.10, 0.12, 0.28, 0.30, 0.08],
        }
    )
    types = classify_trade_type_vectorized(df)
    assert list(types) == [
        "TYPE_C_HIGH_VOL_SHOCK",
        "TYPE_D_CROWDED_BASIS",
        "TYPE_A_STRONG_TREND_UP",
        "TYPE_B_STRONG_TREND_DOWN",
        "TYPE_E_LOW_VOL_CHOP",
    ]
    assert set(types) == set(TRADE_TYPE_ORDER)


def test_studio_12_blackbox_daily_signals_and_history_chart_endpoints():
    from backend import app as backend_mod

    backend_mod.registry = StudioRegistry()
    client = TestClient(backend_mod.app)

    r_bb = client.get("/api/blackbox/summary")
    assert r_bb.status_code == 200
    bb = r_bb.json()
    assert len(bb["trade_type_matrix"]) == 5
    assert len(bb["feature_importances"]) >= 5

    r_sig = client.get("/api/signals/daily?capital_usd=10000&gross_exposure_pct=20")
    assert r_sig.status_code == 200
    sig = r_sig.json()
    assert sig["buy_count"] == 3 and sig["sell_count"] == 3
    assert len(sig["signals"]) == 15
    assert len(sig["live_trading_sop"]) >= 4

    r_ch = client.get("/api/signals/history-chart?symbol=BTCUSDT&days=90&source=BLACKBOX_ROUTER")
    assert r_ch.status_code == 200
    ch = r_ch.json()
    assert len(ch["candles"]) > 500
    assert isinstance(ch["markers"], list)


def test_studio_13_hft_low_fee_asymmetric_runner_and_api():
    from backend import app as backend_mod
    from engine.hft.hft_engine import _sim_hft_asym_runner_numba

    # 1. Verify strict next-bar open[i+1] fill & conservative SL-before-TP intrabar order
    n = 20
    op = np.full(n, 100.0)
    hi = np.full(n, 100.1)
    lo = np.full(n, 99.9)
    cl = np.full(n, 100.0)
    # Bar 5 has BOTH high >= TP (+100bp) AND low <= SL (-30bp): conservative simulator MUST take SL (-30bp)!
    hi[5] = 101.20
    lo[5] = 99.60
    taken, eb, xb, xc, gr, co, nt, _, _ = _sim_hft_asym_runner_numba(
        np.array([2], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([30.0]), np.array([100.0]), np.array([50.0]), np.array([25.0]), 15,
        op, hi, lo, cl, 0.3, 0.2, 5,
    )
    assert taken[0] and eb[0] == 3 and xb[0] == 5 and xc[0] == -1
    assert np.isclose(gr[0], -30.0)
    assert np.isclose(co[0], 1.0)  # 2 * (0.3 + 0.2)
    assert np.isclose(nt[0], -31.0)

    # 2. Verify /api/hft/summary endpoint & strict fee monotonicity (0.3bp > 1.0bp > 5.0bp)
    client = TestClient(backend_mod.app)
    r = client.get("/api/hft/summary")
    assert r.status_code == 200
    data = r.json()
    assert data["zero_leakage_audit"]["passed"] is True
    assert "taker_ls_5m" in data["zero_leakage_audit"]["banned_metrics_excluded"]
    m03 = data["results_by_tier"]["fee_0.3bps"][0]["avg_net_bps"]
    m10 = data["results_by_tier"]["fee_1.0bps"][0]["avg_net_bps"]
    m50 = data["results_by_tier"]["fee_5.0bps_ref"][0]["avg_net_bps"]
    assert m03 > m10 > m50


def test_studio_14_hft_auto_evolver_fitness_veto_and_api():
    from backend import app as backend_mod
    from engine.hft.auto_evolver import compute_evolution_fitness

    # 1. Verify hard veto on negative shadow net OR drawdown > 6%
    neg = compute_evolution_fitness(np.array([-20.0, 10.0, -15.0, -10.0, 5.0, -12.0, -8.0, -5.0, -10.0]))
    assert neg["vetoed"] is True and neg["fitness"] == -999.0

    # Big drawdown > 6% (at 0.2x notional, -3500 bps = -7.0% DD) even if final avg is positive -> MUST be vetoed!
    dd_big = compute_evolution_fitness(np.array([-1800.0, -1800.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0]))
    assert dd_big["max_dd_pct"] > 6.0 and dd_big["vetoed"] is True

    # Healthy asymmetric payoff stream (low WR 40%, high payoff 2.5x, small DD) -> positive Fitness!
    healthy = compute_evolution_fitness(np.array([-25.0, -25.0, -25.0, 65.0, 70.0, -25.0, -25.0, -25.0, 75.0, 60.0]))
    assert healthy["vetoed"] is False and healthy["fitness"] > 0.0 and healthy["payoff_ratio"] >= 2.0

    # 2. Verify /api/hft/evolver/status endpoint
    client = TestClient(backend_mod.app)
    r = client.get("/api/hft/evolver/status")
    assert r.status_code == 200
    d = r.json()
    assert d["daemon"]["retrain_hours"] == 6
    assert "evolving_oos" in d["summary"] and "static_oos" in d["summary"]


def test_studio_15_hft_10dir_arena_and_live_1m_monitor():
    from backend import app as backend_mod

    client = TestClient(backend_mod.app)
    r_st = client.get("/api/hft/evolver/status")
    assert r_st.status_code == 200
    sm = r_st.json()["summary"]
    assert sm["directions_count"] == 10
    assert sm["total_features_count"] == 29
    assert len(sm["directions_60d_ranking"]) == 10

    r_lv = client.get("/api/hft/evolver/live?symbol=BTCUSDT")
    assert r_lv.status_code == 200
    lv = r_lv.json()
    assert lv["selected_symbol"] == "BTCUSDT"
    assert lv["feed_source"] in (
        "MEXC_BINANCE_1M_LIVE",
        "BINANCE_1M_LIVE",
        "LIVE_BUFFER_DEGRADED",
        "LOCAL_RING_CACHE_OFFLINE",
        "LOCAL_1M_PARQUET_FALLBACK",
    )
    assert len(lv["coin_signals"]) == 4
    assert len(lv["candles"]) >= 300
    assert len(lv["enabled_strategies"]) >= 1
    assert isinstance(lv["parallel_signals"], list) and len(lv["parallel_signals"]) >= 1
    # Strict separation: live_paper_markers ONLY holds real forward trades (0 right after reset), separate from replay_markers
    assert isinstance(lv["live_paper_markers"], list)
    assert isinstance(lv["replay_markers"], list)

    r_tk = client.post("/api/hft/evolver/live-tick?symbol=BTCUSDT&fee_oneway_bps=1.0&slip_oneway_bps=0.3")
    assert r_tk.status_code == 200
    tk = r_tk.json()
    assert tk["paper_account"]["tick_count"] >= 1
    assert isinstance(tk["tick_actions"], list) and len(tk["tick_actions"]) >= 1

    # Verify live forward daemon start & instant stop
    r_on = client.post("/api/hft/evolver/live-daemon/start?symbol=BTCUSDT&fee_oneway_bps=1.0&slip_oneway_bps=0.3")
    assert r_on.status_code == 200 and r_on.json()["live_daemon"]["is_running"] is True
    r_off = client.post("/api/hft/evolver/live-daemon/stop?symbol=BTCUSDT")
    assert r_off.status_code == 200 and r_off.json()["live_daemon"]["is_running"] is False

    r_rs = client.post("/api/hft/evolver/live-reset?symbol=BTCUSDT&fee_oneway_bps=1.0&slip_oneway_bps=0.3")
    assert r_rs.status_code == 200
    assert np.isclose(r_rs.json()["paper_account"]["equity_usd"], 10000.0)
    assert len(r_rs.json()["live_paper_markers"]) == 0


def test_studio_16_hft_strategy_vault_persistence_and_5m_selection():
    from backend import app as backend_mod

    client = TestClient(backend_mod.app)
    r_v = client.get("/api/hft/vault")
    assert r_v.status_code == 200
    v = r_v.json()
    ids = {s["vault_id"] for s in v["strategies"]}
    assert "VAULT_HFT_5M_WICK_ABSORB" in ids
    assert "VAULT_HFT_5M_XS_SNAPBACK" in ids
    assert "VAULT_HFT_10M_HIGH_VOL" in ids
    assert v["total_saved"] >= 4
    # Every saved strategy must include timestamp, strategy_name & OOS metrics
    for s in v["strategies"]:
        assert s["created_at_utc"] and s["strategy_name"] and "oos_metrics" in s

    # Select 5-minute Wick Absorb strategy and verify live forward engine switches cleanly without deleting prior strategies
    r_sel = client.post("/api/hft/vault/select/VAULT_HFT_5M_WICK_ABSORB?symbol=BTCUSDT")
    assert r_sel.status_code == 200
    lv = r_sel.json()
    assert lv["active_strategy"]["vault_id"] == "VAULT_HFT_5M_WICK_ABSORB"
    assert lv["coin_signals"][0]["strategy_id"] == "VAULT_HFT_5M_WICK_ABSORB"
    assert lv["coin_signals"][0]["max_hold_min"] == 5
    assert lv["vault"]["total_saved"] == v["total_saved"]

    # Toggle a second strategy ON & OFF via multi-strategy parallel API
    r_on = client.post("/api/hft/vault/toggle/VAULT_HFT_10M_HIGH_VOL?enabled=true&symbol=BTCUSDT")
    assert r_on.status_code == 200
    assert "VAULT_HFT_10M_HIGH_VOL" in r_on.json()["vault"]["enabled_vault_ids"]
    r_off = client.post("/api/hft/vault/toggle/VAULT_HFT_10M_HIGH_VOL?enabled=false&symbol=BTCUSDT")
    assert r_off.status_code == 200
    assert "VAULT_HFT_10M_HIGH_VOL" not in r_off.json()["vault"]["enabled_vault_ids"]


def test_studio_17_training_serving_feature_parity():
    """Verify ZERO Training-Serving Skew: identical raw 1m inputs produce <1e-6 feature diff and <1e-5 model pred diff."""
    import joblib
    from engine.hft.auto_evolver import EVOLVER_CHAMPION_PATH
    from engine.hft.feature_core import (
        BASE_19_BINANCE_FEATURES,
        HFT_SYMBOLS,
        build_feature_matrix_from_base,
        compute_1m_features_single_source,
    )
    from engine.hft.live_data_sync import _build_incremental_feature_rows

    rng = np.random.default_rng(2026)
    n = 1800
    base_ts = 1_797_000_000_000
    ts = base_ts + np.arange(n, dtype=np.int64) * 60_000

    sym_raw = {}
    for idx_s, sym in enumerate(HFT_SYMBOLS):
        rets = rng.normal(0.0, 0.0012, size=n)
        close = (1000.0 * (idx_s + 1)) * np.exp(np.cumsum(rets))
        op = np.roll(close, 1)
        op[0] = close[0]
        hi = np.maximum(op, close) * (1.0 + np.abs(rng.normal(0.0, 0.0005, size=n)))
        lo = np.minimum(op, close) * (1.0 - np.abs(rng.normal(0.0, 0.0005, size=n)))
        qv = rng.uniform(5e5, 5e6, size=n)
        tbq = qv * rng.uniform(0.3, 0.7, size=n)
        prem = rng.normal(0.5, 2.0, size=n)
        sym_raw[sym] = {
            "ts": ts,
            "open": op,
            "high": hi,
            "low": lo,
            "close": close,
            "quote_vol": qv,
            "taker_buy_quote_vol": tbq,
            "prem_bps": prem,
        }

    # Path A (Training / Parquet Lake): _build_incremental_feature_rows -> build_feature_matrix_from_base
    lake_df = _build_incremental_feature_rows(sym_raw, min_keep_ts=base_ts - 1)
    assert lake_df is not None and lake_df.height == n * len(HFT_SYMBOLS)

    # Path B (Live Serving): compute_1m_features_single_source
    live_out = compute_1m_features_single_source(sym_raw, symbols=HFT_SYMBOLS)

    art = joblib.load(EVOLVER_CHAMPION_PATH)
    assert art.get("feature_schema_version") == "BINANCE_29_V2"
    ml, ms = art["champion_models"]
    cols = art["incumbent_cols"]

    for sym in HFT_SYMBOLS:
        sdf = lake_df.filter(pl.col("symbol") == sym).sort("timestamp")
        bm_train = {f: sdf[f].to_numpy().astype(np.float64) for f in BASE_19_BINANCE_FEATURES}
        X_train = build_feature_matrix_from_base(bm_train)
        X_live = live_out[sym]["X"]

        max_feat_diff = float(np.max(np.abs(X_train - X_live)))
        assert max_feat_diff < 1e-6, f"Feature skew detected on {sym}: max diff={max_feat_diff}"

        pl_tr = ml.predict(X_train[-200:, :][:, cols])
        pl_lv = ml.predict(X_live[-200:, :][:, cols])
        ps_tr = ms.predict(X_train[-200:, :][:, cols])
        ps_lv = ms.predict(X_live[-200:, :][:, cols])
        assert float(np.max(np.abs(pl_tr - pl_lv))) < 1e-5
        assert float(np.max(np.abs(ps_tr - ps_lv))) < 1e-5
