from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.alpha_discovery.discovery import evaluate_rule_mask
from src.backtest_engine.backtest import EventDrivenBacktestEngine
from src.data_engine.cleaner import detect_timestamp_unit_and_scale, normalize_trades_dataframe
from src.feature_engine.features import compute_causal_features
from src.label_engine.labels import generate_triple_barrier_labels
from src.oracle_engine.oracle import ExecutionCostModel, OracleTradeEngine
from src.order_inference.inferrer import infer_orders, run_order_inference_sensitivity
from src.trade_engine.timeline import TradeArrays
from src.utils.schemas import DiscoveredStrategy
from src.validation.splits import (
    purged_chronological_split,
    run_future_data_contamination_test,
    verify_split_integrity,
)


def _make_synthetic_trades(
    n: int = 4000,
    start_ts: int = 1_700_000_000_000,
    dt_ms: int = 250,
    seed: int = 42,
) -> TradeArrays:
    """Strictly isolated synthetic trade generator for unit tests ONLY."""
    rng = np.random.default_rng(seed)
    ts = start_ts + np.arange(n, dtype=np.int64) * dt_ms
    tids = np.arange(1, n + 1, dtype=np.int64)
    # Deterministic wave + noise so profitable & losing opportunities exist
    t_sec = np.arange(n, dtype=np.float64) * (dt_ms / 1000.0)
    price = 50000.0 + 180.0 * np.sin(t_sec / 40.0) + np.cumsum(rng.normal(0.0, 2.0, size=n))
    price = np.maximum(price, 100.0)
    qty = rng.uniform(0.01, 0.5, size=n)
    quote = price * qty
    is_buyer_maker = rng.random(size=n) < 0.5
    return TradeArrays(
        symbol="SYNTHUSDT",
        date="2025-01-01",
        trade_id=tids,
        timestamp=ts,
        price=price,
        quantity=qty,
        quote_quantity=quote,
        is_buyer_maker=is_buyer_maker,
        is_buy=~is_buyer_maker,
    )


# 1. Active buy/sell aggressor side identification test
def test_01_aggressor_side_identification():
    raw = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "price": [100.0, 101.0, 102.0, 103.0],
            "qty": [1.0, 2.0, 1.5, 0.5],
            "quote_qty": [100.0, 202.0, 153.0, 51.5],
            "time": [1_700_000_000_000, 1_700_000_000_100, 1_700_000_000_200, 1_700_000_000_300],
            "is_buyer_maker": [True, False, True, False],
        }
    )
    clean, _ = normalize_trades_dataframe(raw, symbol="BTCUSDT")
    assert clean["aggressor_side"].to_list() == ["SELL", "BUY", "SELL", "BUY"]


# 2. Quote quantity calculation test (missing quote_qty & zero fallback)
def test_02_quote_quantity_calculation():
    raw_agg = pl.DataFrame(
        {
            "agg_trade_id": [10, 11],
            "price": [50000.0, 50100.0],
            "quantity": [0.2, 0.5],
            "first_trade_id": [1, 3],
            "last_trade_id": [2, 5],
            "transact_time": [1_700_000_000_000, 1_700_000_001_000],
            "is_buyer_maker": ["false", "true"],
        }
    )
    clean, _ = normalize_trades_dataframe(raw_agg, symbol="BTCUSDT", data_type="aggTrades")
    assert np.allclose(clean["quote_quantity"].to_numpy(), [10000.0, 25050.0])
    assert clean["aggressor_side"].to_list() == ["BUY", "SELL"]


# 3. Timestamp unit parsing test (s, ms, us, ns -> canonical ms)
def test_03_timestamp_unit_parsing():
    assert detect_timestamp_unit_and_scale(1_700_000_000) == ("s", 1000.0)
    assert detect_timestamp_unit_and_scale(1_700_000_000_000) == ("ms", 1.0)
    assert detect_timestamp_unit_and_scale(1_700_000_000_000_000) == ("us", 1e-3)
    assert detect_timestamp_unit_and_scale(1_700_000_000_000_000_000) == ("ns", 1e-6)

    # Verify microsecond spot data converts cleanly to milliseconds
    raw_us = pl.DataFrame(
        {
            "id": [1, 2],
            "price": [100.0, 100.5],
            "qty": [1.0, 1.0],
            "quote_qty": [100.0, 100.5],
            "time": [1_735_689_600_123_000, 1_735_689_601_456_000],
            "is_buyer_maker": [False, True],
        }
    )
    clean, qr = normalize_trades_dataframe(raw_us, symbol="BTCUSDT", market="spot")
    assert qr.detected_timestamp_unit == "us"
    assert clean["timestamp"].to_list() == [1_735_689_600_123, 1_735_689_601_456]


# 4. Trade ID deduplication & sorting test
def test_04_deduplication_and_sorting():
    raw = pl.DataFrame(
        {
            "id": [3, 1, 2, 2, 1],
            "price": [103.0, 101.0, 102.0, 102.0, 101.0],
            "qty": [1.0, 1.0, 1.0, 1.0, 1.0],
            "quote_qty": [103.0, 101.0, 102.0, 102.0, 101.0],
            "time": [1_700_000_000_300, 1_700_000_000_100, 1_700_000_000_200, 1_700_000_000_200, 1_700_000_000_100],
            "is_buyer_maker": [False, False, True, True, False],
        }
    )
    clean, qr = normalize_trades_dataframe(raw, symbol="BTCUSDT")
    assert clean.height == 3
    assert qr.duplicate_trade_ids_removed == 2
    assert clean["trade_id"].to_list() == [1, 2, 3]
    assert qr.non_monotonic_raw_count > 0


# 5. Rolling window boundary test (strictly (T - W, T])
def test_05_rolling_window_boundaries():
    # Place trades at exact timestamps: T=1000ms, T=2000ms, T=2100ms
    t0 = 1_700_000_000_000
    trades = TradeArrays(
        symbol="SYNTH",
        date="2025-01-01",
        trade_id=np.array([1, 2, 3, 4], dtype=np.int64),
        timestamp=np.array([t0, t0 + 1000, t0 + 2000, t0 + 2100], dtype=np.int64),
        price=np.array([100.0, 100.0, 101.0, 200.0], dtype=np.float64),
        quantity=np.array([1.0, 2.0, 3.0, 100.0], dtype=np.float64),
        quote_quantity=np.array([100.0, 200.0, 303.0, 20000.0], dtype=np.float64),
        is_buyer_maker=np.array([False, False, False, True], dtype=np.bool_),
        is_buy=np.array([True, True, True, False], dtype=np.bool_),
    )
    # Query at T = t0 + 2000 with window 1000ms: should include (t0+1000, t0+2000] = trade 3 ONLY (303.0),
    # and MUST NOT include trade 4 at t0+2100 (future!)
    feat = compute_causal_features(trades, np.array([t0 + 2000], dtype=np.int64), windows_ms=[1000])
    assert np.isclose(feat["buy_notional_1s"][0], 303.0)
    assert np.isclose(feat["sell_notional_1s"][0], 0.0)
    assert np.isclose(feat["close_price"][0], 101.0)


# 6. CVD calculation test
def test_06_cvd_calculation():
    t0 = 1_700_000_000_000
    # 10 trades over 10 seconds: buys=+1000, sells=-400 => net CVD change = +600
    ts = np.array([t0, t0 + 1000, t0 + 2000, t0 + 3000, t0 + 4000], dtype=np.int64)
    trades = TradeArrays(
        symbol="SYNTH",
        date="2025-01-01",
        trade_id=np.arange(1, 6, dtype=np.int64),
        timestamp=ts,
        price=np.full(5, 100.0),
        quantity=np.array([1.0, 5.0, 4.0, 5.0, 1.0]),
        quote_quantity=np.array([100.0, 500.0, 400.0, 500.0, 100.0]),
        is_buyer_maker=np.array([False, False, True, False, True]),
        is_buy=np.array([True, True, False, True, False]),
    )
    feat = compute_causal_features(trades, np.array([t0 + 4000], dtype=np.int64), windows_ms=[3000])
    # Trades in (t0+1000, t0+4000]: idx 2 (-400), idx 3 (+500), idx 4 (-100) => CVD change = 0
    assert np.isclose(feat["cvd_change_3s"][0], 0.0)
    feat4 = compute_causal_features(trades, np.array([t0 + 4000], dtype=np.int64), windows_ms=[4000])
    # Trades in (t0, t0+4000]: +500 - 400 + 500 - 100 = +500
    assert np.isclose(feat4["cvd_change_4s"][0], 500.0)


# 7. Buy/sell momentum & adjacent equal-window acceleration test
def test_07_buy_sell_momentum_and_acceleration():
    t0 = 1_700_000_000_000
    # Prior 5s window (t0, t0+5000]: buy=500 -> vel=100/s
    # Current 5s window (t0+5000, t0+10000]: buy=1500 -> vel=300/s
    # Accel = (300 - 100) / (100 + 1.0) = 200 / 101
    ts = np.array([t0, t0 + 2000, t0 + 7000, t0 + 10000], dtype=np.int64)
    trades = TradeArrays(
        symbol="SYNTH",
        date="2025-01-01",
        trade_id=np.arange(1, 5, dtype=np.int64),
        timestamp=ts,
        price=np.array([100.0, 100.0, 101.0, 102.0]),
        quantity=np.array([1.0, 5.0, 10.0, 5.0]),
        quote_quantity=np.array([100.0, 500.0, 1000.0, 500.0]),
        is_buyer_maker=np.array([False, False, False, False]),
        is_buy=np.array([True, True, True, True]),
    )
    feat = compute_causal_features(trades, np.array([t0 + 10000], dtype=np.int64), windows_ms=[5000])
    assert np.isclose(feat["buy_velocity_5s"][0], 300.0)
    assert np.isclose(feat["buy_acceleration_5s"][0], 200.0 / 101.0, atol=1e-6)
    assert np.isclose(feat["imbalance_5s"][0], 1.0, atol=1e-6)


# 8. Theoretical profit path (Mode A & Mode B) calculation test
def test_08_oracle_mode_a_and_b():
    t0 = 1_700_000_000_000
    # Price rises from 100 -> 102 (+200 bps) at +2s, then drops to 99 (-100 bps) at +4s
    ts = np.array([t0, t0 + 1000, t0 + 2000, t0 + 3000, t0 + 4000, t0 + 5000], dtype=np.int64)
    prices = np.array([100.0, 100.0, 102.0, 101.0, 99.0, 100.0])
    trades = TradeArrays(
        symbol="SYNTH",
        date="2025-01-01",
        trade_id=np.arange(1, 7, dtype=np.int64),
        timestamp=ts,
        price=prices,
        quantity=np.ones(6),
        quote_quantity=prices.copy(),
        is_buyer_maker=np.zeros(6, dtype=np.bool_),
        is_buy=np.ones(6, dtype=np.bool_),
    )
    cm = ExecutionCostModel(taker_fee_bps=5.0, slippage_bps=1.0, latency_ms=0, funding_rate_8h_bps=0.0)
    eng = OracleTradeEngine(trades, cm)
    cand = np.array([t0], dtype=np.int64)
    ma = eng.mode_a_fixed_holding_scan(cand, [2000, 4000])
    # At +2s: gross long = +200 bps, cost = 12 bps => net = +188 bps
    assert np.isclose(ma["long_net_matrix_bps"][0, 0], 188.0, atol=1e-4)
    # At +4s: gross short = +100 bps, cost = 12 bps => net = +88 bps
    assert np.isclose(ma["short_net_matrix_bps"][0, 1], 88.0, atol=1e-4)

    mb = eng.mode_b_optimal_exit_scan(cand, max_holding_ms=5000)
    assert np.isclose(mb["long_mfe_bps"][0], 200.0, atol=1e-4)
    assert np.isclose(mb["long_mae_bps"][0], -100.0, atol=1e-4)
    assert np.isclose(mb["long_opt_net_bps"][0], 188.0, atol=1e-4)


# 9. Dynamic Programming (Mode C) global optimal path & non-overlapping cooldown test
def test_09_dp_optimal_path_and_constraints():
    t0 = 1_700_000_000_000
    # Clear price path: 100 (0s) -> 105 (3s, +500bps) -> 105 (5s) -> 100 (8s, -476.19bps short)
    ts = t0 + np.arange(10, dtype=np.int64) * 1000
    prices = np.array([100.0, 101.0, 103.0, 105.0, 105.0, 105.0, 103.0, 101.0, 100.0, 100.0])
    trades = TradeArrays(
        symbol="SYNTH",
        date="2025-01-01",
        trade_id=np.arange(1, 11, dtype=np.int64),
        timestamp=ts,
        price=prices,
        quantity=np.ones(10),
        quote_quantity=prices.copy(),
        is_buyer_maker=np.zeros(10, dtype=np.bool_),
        is_buy=np.ones(10, dtype=np.bool_),
    )
    cm = ExecutionCostModel(taker_fee_bps=5.0, slippage_bps=1.0, latency_ms=0, funding_rate_8h_bps=0.0)
    eng = OracleTradeEngine(trades, cm)
    total_bps, o_trades, _ = eng.mode_c_global_optimal_path(
        ts, max_holding_seconds=5, cooldown_seconds=2, min_net_return_bps=0.0
    )
    assert len(o_trades) == 2
    assert o_trades[0].side == "LONG"
    assert o_trades[1].side == "SHORT"
    # Verify non-overlapping + cooldown >= 2000ms
    assert o_trades[1].entry_time - o_trades[0].exit_time >= 2000
    assert total_bps > 900.0


# 10. Fee, slippage, and funding cost calculation test
def test_10_fee_slippage_funding_costs():
    cm = ExecutionCostModel(
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=1.5,
        latency_ms=100,
        funding_rate_8h_bps=2.0,
        fee_mode="taker_taker",
    )
    assert np.isclose(cm.round_trip_fee_bps, 10.0)
    assert np.isclose(cm.round_trip_slippage_bps, 3.0)
    assert np.isclose(cm.funding_bps(8 * 3_600_000.0), 2.0)
    assert np.isclose(cm.total_cost_bps(holding_ms=4 * 3_600_000.0), 14.0)


# 11. Position concurrency & capital constraint test in Event-Driven Backtest
def test_11_backtest_position_and_latency_constraints():
    trades = _make_synthetic_trades(n=1000, dt_ms=500)
    eval_ts = trades.timestamp[::4]  # every 2s
    feat = pl.DataFrame({"timestamp": eval_ts, "always_one": np.ones(len(eval_ts))})

    strat = DiscoveredStrategy(
        strategy_id="TEST_01",
        strategy_name="always_long",
        direction="LONG",
        market_regime="ANY",
        entry_conditions=[{"feature": "always_one", "op": ">", "threshold": 0.5}],
        exit_conditions=[],
        stop_loss_bps=50.0,
        take_profit_bps=50.0,
        max_holding_seconds=20,
        training_period="",
        validation_period="",
        trade_count=0,
        win_rate=0.0,
        profit_factor=0.0,
        average_net_return_bps=0.0,
        max_drawdown=0.0,
        stability_score=0.0,
        execution_assumptions={},
    )
    cm = ExecutionCostModel(taker_fee_bps=5.0, slippage_bps=1.0, latency_ms=250, position_notional=1000.0)
    bt = EventDrivenBacktestEngine(trades, cm, initial_capital=5000.0, cooldown_seconds=5)
    res = bt.run_strategy(strat, feat)
    assert res["trade_count"] > 0

    prev_exit = -1
    for tr in res["trades"]:
        # Strict latency enforcement: entry_time >= signal_time + 250ms
        assert tr["entry_time"] >= tr["signal_time"] + 250
        # Strict non-overlapping + cooldown enforcement
        if prev_exit >= 0:
            assert tr["signal_time"] >= prev_exit + 5000
        # Strict slippage direction for LONG
        assert tr["entry_fill_price"] > tr["entry_raw_price"]
        assert tr["exit_fill_price"] < tr["exit_raw_price"]
        # Capital cap
        assert tr["position_notional"] <= 5000.0
        prev_exit = tr["exit_time"]


# 12. CRITICAL: Future Data Contamination / Leakage Test (Section 17)
def test_12_future_data_contamination_zero_leakage():
    trades = _make_synthetic_trades(n=3500, dt_ms=250, seed=7)
    probe_ts = int(trades.timestamp[2800])  # ~700s into data so full 600s causal history exists

    def dummy_signal(feat_df: pl.DataFrame) -> np.ndarray:
        conds = [
            {"feature": "imbalance_60s", "op": ">", "threshold": 0.0},
            {"feature": "buy_absorption_proxy", "op": ">=", "threshold": 0.0},
        ]
        return evaluate_rule_mask(feat_df, conds)

    res = run_future_data_contamination_test(
        trades=trades,
        probe_ts_ms=probe_ts,
        windows_ms=[100, 500, 1000, 5000, 10000, 30000, 60000, 300000, 600000],
        signal_fn=dummy_signal,
        inferred_gap_ms=10,
    )
    assert res["future_trades_mutated"] > 500
    assert res["features_checked"] > 100
    assert res["passed"], f"Future data leakage found in columns: {res['leaked_columns'][:5]}"
    assert not res["signal_leaked"]


# 13. Chronological Purged & Embargoed Split Isolation Test
def test_13_purged_embargoed_split_isolation():
    t0 = 1_700_000_000_000
    ts = t0 + np.arange(1000, dtype=np.int64) * 10_000  # 10,000 seconds
    label_end = ts + 60_000  # 60s holding horizon
    split = purged_chronological_split(ts, label_end, train_ratio=0.55, val_ratio=0.20, embargo_seconds=120)
    chk = verify_split_integrity(split, ts, label_end)
    assert chk["passed"], chk["errors"]
    assert split.purged_train_count > 0
    assert split.purged_val_count > 0
    assert np.max(label_end[split.train_indices]) < np.min(ts[split.val_indices]) - 120_000
    assert np.max(label_end[split.val_indices]) < np.min(ts[split.test_indices]) - 120_000


# 14. Backtest Reproducibility Test
def test_14_backtest_reproducibility():
    trades = _make_synthetic_trades(n=1200, dt_ms=500, seed=99)
    eval_ts = trades.timestamp[200::4]
    feat = compute_causal_features(trades, eval_ts, windows_ms=[1000, 5000, 60000])
    strat = DiscoveredStrategy(
        strategy_id="REPRO_1",
        strategy_name="imbalance_test",
        direction="LONG",
        market_regime="ANY",
        entry_conditions=[{"feature": "imbalance_5s", "op": ">", "threshold": 0.1}],
        exit_conditions=[],
        stop_loss_bps=15.0,
        take_profit_bps=20.0,
        max_holding_seconds=30,
        training_period="",
        validation_period="",
        trade_count=0,
        win_rate=0.0,
        profit_factor=0.0,
        average_net_return_bps=0.0,
        max_drawdown=0.0,
        stability_score=0.0,
        execution_assumptions={},
    )
    cm = ExecutionCostModel(taker_fee_bps=5.0, slippage_bps=1.0, latency_ms=100)
    bt1 = EventDrivenBacktestEngine(trades, cm).run_strategy(strat, feat, signal_drop_rate=0.1, seed=123)
    bt2 = EventDrivenBacktestEngine(trades, cm).run_strategy(strat, feat, signal_drop_rate=0.1, seed=123)
    assert bt1["trades"] == bt2["trades"]
    assert bt1["final_equity_usd"] == bt2["final_equity_usd"]


# 15. Extreme Market Move Retention & Handling Test
def test_15_extreme_market_move_flagged_not_deleted():
    raw = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "price": [50000.0, 50010.0, 38000.0, 49500.0],  # -24% flash crash wick & rebound
            "qty": [1.0, 1.0, 5.0, 2.0],
            "quote_qty": [50000.0, 50010.0, 190000.0, 99000.0],
            "time": [1_700_000_000_000, 1_700_000_001_000, 1_700_000_002_000, 1_700_000_003_000],
            "is_buyer_maker": [False, False, True, False],
        }
    )
    clean, qr = normalize_trades_dataframe(raw, symbol="BTCUSDT", max_price_jump_pct=10.0)
    # Must NOT delete real extreme price wick; must flag it!
    assert clean.height == 4
    assert qr.extreme_price_jump_count == 2
    assert len(qr.extreme_price_jump_samples) == 2

    # Triple barrier on extreme move handles conservatively without crashing
    ta = TradeArrays.from_polars(clean, symbol="BTCUSDT")
    cm = ExecutionCostModel(taker_fee_bps=5.0, slippage_bps=1.0, latency_ms=0)
    lbl = generate_triple_barrier_labels(ta, np.array([1_700_000_000_000], dtype=np.int64), cm, max_holding_seconds=3)
    assert lbl["long_barrier"][0] == -1  # Stop-loss triggered cleanly


# 16. Level-2 Inferred Order Clustering & Sensitivity Test
def test_16_order_inference_and_sensitivity():
    t0 = 1_700_000_000_000
    # 3 rapid BUY trades within 4ms (should cluster at 10ms), then 1 SELL trade 50ms later
    trades = TradeArrays(
        symbol="SYNTH",
        date="2025-01-01",
        trade_id=np.array([10, 11, 12, 13], dtype=np.int64),
        timestamp=np.array([t0, t0 + 2, t0 + 4, t0 + 54], dtype=np.int64),
        price=np.array([100.0, 100.1, 100.2, 100.1]),
        quantity=np.array([1.0, 2.0, 3.0, 1.0]),
        quote_quantity=np.array([100.0, 200.2, 300.6, 100.1]),
        is_buyer_maker=np.array([False, False, False, True]),
        is_buy=np.array([True, True, True, False]),
    )
    io_df = infer_orders(trades, gap_ms=10)
    assert io_df.height == 2
    assert io_df["side"].to_list() == ["BUY", "SELL"]
    assert io_df["trade_count"].to_list() == [3, 1]
    assert np.isclose(io_df["total_quantity"][0], 6.0)
    assert 0.0 <= io_df["inference_confidence"][0] <= 1.0

    sens = run_order_inference_sensitivity(trades, gaps_ms=[1, 10, 100])
    # At gap=1ms none merge (4 orders); at gap=10ms first 3 merge (2 orders)
    assert sens[0]["inferred_order_count"] == 4
    assert sens[1]["inferred_order_count"] == 2


# 17. DuckDB analytical query over Parquet test
def test_17_duckdb_parquet_query(tmp_path):
    from src.data_engine.cleaner import query_parquet_duckdb

    df = pl.DataFrame(
        {
            "trade_id": [1, 2, 3],
            "timestamp": [1_700_000_000_000, 1_700_000_001_000, 1_700_000_002_000],
            "price": [100.0, 101.0, 102.0],
            "quantity": [1.0, 2.0, 3.0],
            "quote_quantity": [100.0, 202.0, 306.0],
            "is_buyer_maker": [False, True, False],
            "aggressor_side": ["BUY", "SELL", "BUY"],
        }
    )
    pq = tmp_path / "sample.parquet"
    df.write_parquet(pq)
    out = query_parquet_duckdb(
        pq, "SELECT aggressor_side, SUM(quote_quantity) AS notional FROM {trades} GROUP BY aggressor_side ORDER BY aggressor_side"
    )
    assert out["aggressor_side"].to_list() == ["BUY", "SELL"]
    assert np.allclose(out["notional"].to_numpy(), [406.0, 202.0])


# 18. v2 Multi-Source Causal Alignment & 4-Regime Classifier Test
def test_18_v2_multisource_and_four_regimes():
    from src.feature_engine.features import build_causal_grid
    from src.market_state.regime_v2 import REGIME_V2_LABELS, attach_v2_multisource_and_regimes

    trades = _make_synthetic_trades(n=8000, dt_ms=500, seed=11)  # 4000s span
    eval_ts = trades.timestamp[2000::60]  # every 30s
    grid = build_causal_grid(trades, grid_ms=100)
    feat = compute_causal_features(trades, eval_ts, windows_ms=[1000, 10000, 60000, 300000], grid_state=grid)

    mts = np.arange(trades.start_ts, trades.end_ts, 300_000, dtype=np.int64)
    metrics_df = pl.DataFrame(
        {
            "available_time_ms": mts,
            "open_interest": np.linspace(100000.0, 105000.0, len(mts)),
            "open_interest_value": np.linspace(5e9, 5.2e9, len(mts)),
            "top_ls_account_ratio": np.full(len(mts), 1.4),
            "top_ls_position_ratio": np.full(len(mts), 1.6),
            "global_ls_account_ratio": np.full(len(mts), 1.1),
            "taker_ls_vol_ratio": np.full(len(mts), 1.2),
        }
    )
    pts = np.arange(trades.start_ts, trades.end_ts, 60_000, dtype=np.int64)
    prem_df = pl.DataFrame({"available_time_ms": pts, "premium_bps": np.sin(np.arange(len(pts))) * 3.0, "premium_high_bps": np.full(len(pts), 4.0), "premium_low_bps": np.full(len(pts), -4.0)})
    eth_df = pl.DataFrame({"available_time_ms": pts, "eth_close": 3000.0 + np.arange(len(pts)) * 0.5, "eth_quote_vol": np.full(len(pts), 1e6), "eth_taker_buy_quote_vol": np.full(len(pts), 6e5)})
    sol_df = pl.DataFrame({"available_time_ms": pts, "sol_close": 150.0 + np.arange(len(pts)) * 0.05, "sol_quote_vol": np.full(len(pts), 5e5), "sol_taker_buy_quote_vol": np.full(len(pts), 3e5)})
    fund_df = pl.DataFrame({"available_time_ms": np.array([trades.start_ts], dtype=np.int64), "funding_rate_bps": np.array([1.0])})

    # Place a scheduled macro event in the middle to verify EVENT_SHOCK & pre-window blackout
    ev_t = int(eval_ts[len(eval_ts) // 2])
    macro = [{"timestamp_ms": ev_t, "name": "TEST_CPI", "category": "MACRO", "impact": "HIGH"}]

    out = attach_v2_multisource_and_regimes(feat, grid, metrics_df, prem_df, fund_df, eth_df, sol_df, macro)
    assert "regime_v2" in out.columns
    assert set(out["regime_v2"].unique().to_list()).issubset(set(REGIME_V2_LABELS))
    # Exactly at macro release timestamp -> EVENT_SHOCK!
    ev_row = out.filter(pl.col("timestamp") == ev_t)
    assert ev_row["regime_v2"][0] == "EVENT_SHOCK"
    assert ev_row["is_macro_shock_window"][0] == 1.0
    # 5 minutes before macro release -> defensive MACRO_PRE_BLACKOUT (LOW_VOL_RANGE)
    pre_row = out.filter((pl.col("timestamp") >= ev_t - 300_000) & (pl.col("timestamp") < ev_t)).head(1)
    assert pre_row["regime_v2"][0] == "LOW_VOL_RANGE"
    assert pre_row["regime_substate"][0] == "MACRO_PRE_BLACKOUT"


# 19. CRITICAL: v2 Multi-Source Future Data Contamination Test (Trades + OI + Premium + ETH/SOL + Regime)
def test_19_v2_multisource_contamination_zero_leakage():
    from run_v2 import run_v2_multisource_contamination_audit

    trades = _make_synthetic_trades(n=4500, dt_ms=1000, seed=21)  # 4500s span
    probe_ts = int(trades.timestamp[3800])  # ~3800s in, leaving 700s of future data to violently mutate
    mts = np.arange(trades.start_ts, trades.end_ts, 300_000, dtype=np.int64)
    metrics_df = pl.DataFrame(
        {
            "available_time_ms": mts,
            "open_interest": np.linspace(100000.0, 102000.0, len(mts)),
            "open_interest_value": np.linspace(5e9, 5.1e9, len(mts)),
            "top_ls_account_ratio": np.full(len(mts), 1.3),
            "top_ls_position_ratio": np.full(len(mts), 1.5),
            "global_ls_account_ratio": np.full(len(mts), 1.1),
            "taker_ls_vol_ratio": np.full(len(mts), 1.05),
        }
    )
    pts = np.arange(trades.start_ts, trades.end_ts, 60_000, dtype=np.int64)
    prem_df = pl.DataFrame({"available_time_ms": pts, "premium_bps": np.full(len(pts), 1.5), "premium_high_bps": np.full(len(pts), 2.0), "premium_low_bps": np.full(len(pts), 1.0)})
    eth_df = pl.DataFrame({"available_time_ms": pts, "eth_close": np.full(len(pts), 3000.0), "eth_quote_vol": np.full(len(pts), 1e6), "eth_taker_buy_quote_vol": np.full(len(pts), 5e5)})
    sol_df = pl.DataFrame({"available_time_ms": pts, "sol_close": np.full(len(pts), 150.0), "sol_quote_vol": np.full(len(pts), 5e5), "sol_taker_buy_quote_vol": np.full(len(pts), 2.5e5)})
    fund_df = pl.DataFrame({"available_time_ms": np.array([trades.start_ts, probe_ts + 60_000], dtype=np.int64), "funding_rate_bps": np.array([1.0, 9.0])})

    res = run_v2_multisource_contamination_audit(
        trades=trades,
        probe_ts_ms=probe_ts,
        metrics_df=metrics_df,
        premium_df=prem_df,
        funding_df=fund_df,
        eth_df=eth_df,
        sol_df=sol_df,
        macro_events=[],
        regime_cfg={},
        windows_ms=[1000, 10000, 60000, 300000],
        inferred_gap_ms=10,
    )
    assert res["future_trades_mutated"] > 500
    assert res["passed"], f"v2 multi-source leakage: {res['leaked_columns'][:5]}"


# 20. v2 Volatility-Adaptive Dual-Cost Labeling & Multi-Regime Portfolio Backtest Test
def test_20_v2_adaptive_labels_and_portfolio_backtest():
    from src.alpha_discovery.regime_discovery import run_multiregime_event_driven_backtest
    from src.feature_engine.features import build_causal_grid
    from src.label_engine.adaptive_labels import generate_dual_cost_adaptive_labels
    from src.market_state.regime_v2 import attach_v2_multisource_and_regimes

    trades = _make_synthetic_trades(n=3000, dt_ms=500, seed=33)
    eval_ts = trades.timestamp[400::20]  # every 10s
    grid = build_causal_grid(trades, grid_ms=100)
    feat = compute_causal_features(trades, eval_ts, windows_ms=[1000, 60000, 300000], grid_state=grid)
    feat = attach_v2_multisource_and_regimes(feat, grid)

    horizons = {
        "EVENT_SHOCK": {"max_holding_seconds": 60, "tp_vol_mult": 2.0, "sl_vol_mult": 1.5, "min_tp_bps": 20.0, "min_sl_bps": 15.0, "vol_col": "realized_vol_bps_60s"},
        "UPTREND": {"max_holding_seconds": 120, "tp_vol_mult": 2.0, "sl_vol_mult": 1.5, "min_tp_bps": 25.0, "min_sl_bps": 18.0, "vol_col": "realized_vol_bps_300s"},
        "DOWNTREND": {"max_holding_seconds": 120, "tp_vol_mult": 2.0, "sl_vol_mult": 1.5, "min_tp_bps": 25.0, "min_sl_bps": 18.0, "vol_col": "realized_vol_bps_300s"},
        "LOW_VOL_RANGE": {"max_holding_seconds": 60, "tp_vol_mult": 2.0, "sl_vol_mult": 1.5, "min_tp_bps": 20.0, "min_sl_bps": 15.0, "vol_col": "realized_vol_bps_300s"},
    }
    c12 = ExecutionCostModel(taker_fee_bps=5.0, slippage_bps=1.0, latency_ms=100)
    c4 = ExecutionCostModel(taker_fee_bps=1.5, slippage_bps=0.5, latency_ms=50)
    lbl = generate_dual_cost_adaptive_labels(trades, feat, horizons, c12, c4)
    ds = feat.join(lbl, on="timestamp", how="inner")

    # VIP 4bps net return must strictly exceed 12bps net return when latency doesn't shift entry price violently
    v = ds.filter(pl.col("long_net_return_bps").is_not_nan() & pl.col("long_net_return_vip_bps").is_not_nan())
    assert v.height > 20
    assert float(v["long_net_return_vip_bps"].mean()) > float(v["long_net_return_bps"].mean())

    # Portfolio backtest respects LOW_VOL_RANGE gate (no strategy assigned -> 0 trades in LOW_VOL_RANGE)
    strats = {
        "UPTREND": {"strategy_id": "U1", "strategy_name": "u_long", "direction": "LONG", "entry_conditions": [{"feature": "imbalance_60s", "op": ">", "threshold": -1.0}]},
        "DOWNTREND": {"strategy_id": "D1", "strategy_name": "d_short", "direction": "SHORT", "entry_conditions": [{"feature": "imbalance_60s", "op": "<", "threshold": 1.0}]},
    }
    bt = run_multiregime_event_driven_backtest(trades, ds, strats, c12, int(eval_ts[0]), int(eval_ts[-1]))
    for tr in bt["trades"]:
        assert tr["regime"] in ("UPTREND", "DOWNTREND")
        assert tr["entry_time"] >= tr["signal_time"] + 100


# 21. v3 Conservative Penetrating Maker Execution Test (touch without penetration MUST NOT fill!)
def test_21_v3_maker_conservative_penetration():
    from src.alpha_discovery.v3_engines import _simulate_candidates_v3_numba

    n = 30
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 60_000
    open_p = np.full(n, 100.0)
    high_p = np.full(n, 100.2)
    low_p = np.full(n, 100.0)
    close_p = np.full(n, 100.0)
    # Signal LONG at bar 2 (close=100.0), passive_offset=0 -> limit=100.0, penetration=2.0 bps -> need low <= 99.98!
    # Case A: bar 3 only touches 99.99 (1 bps below, NOT 2 bps) -> MUST NOT FILL!
    low_p[3] = 99.99
    f1, _, _, _, _, _, _, _, _ = _simulate_candidates_v3_numba(
        np.array([2], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([50.0]), np.array([30.0]), np.array([20.0]), 15, False,
        open_p, high_p, low_p, close_p, ts,
        True, 2.0, 5.0, 1.0, 0.0, 2.0, 5, 0.0,
    )
    assert not f1[0]

    # Case B: bar 4 strictly penetrates to 99.97 -> MUST FILL at 100.0 and hit TP at bar 8 (100.60)!
    low_p[4] = 99.97
    high_p[8] = 100.60
    f2, fbar, xbar, xcode, gr, cost, net, _, _ = _simulate_candidates_v3_numba(
        np.array([2], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([50.0]), np.array([30.0]), np.array([20.0]), 15, False,
        open_p, high_p, low_p, close_p, ts,
        True, 2.0, 5.0, 1.0, 0.0, 2.0, 5, 0.0,
    )
    assert f2[0]
    assert fbar[0] == 4
    assert xbar[0] == 8
    assert xcode[0] == 1  # TAKE_PROFIT
    assert np.isclose(cost[0], 4.0)  # 2bps Maker entry + 2bps Maker TP
    assert np.isclose(net[0], 46.0)


# 22. CRITICAL: v3 Multi-Symbol Multi-Source Future Data Contamination Test
def test_22_v3_multisymbol_contamination_zero_leakage():
    from run_v3 import run_v3_multisymbol_contamination_audit

    n = 1600  # > 24h of 1m bars
    t0 = 1_700_000_000_000
    ts = t0 + np.arange(1, n + 1, dtype=np.int64) * 60_000
    probe_ts = int(ts[1480])  # > 24h causal history, 120 future bars to violently mutate
    rng = np.random.default_rng(77)

    inputs = {}
    for sym, base_p in (("BTCUSDT", 50000.0), ("ETHUSDT", 3000.0), ("SOLUSDT", 150.0)):
        c = base_p + np.cumsum(rng.normal(0.0, base_p * 0.0005, size=n))
        kl = pl.DataFrame(
            {
                "open_time_ms": ts - 60_000,
                "available_time_ms": ts,
                "open": c,
                "high": c * 1.001,
                "low": c * 0.999,
                "close": c,
                "volume": rng.uniform(10.0, 50.0, size=n),
                "quote_vol": c * rng.uniform(10.0, 50.0, size=n),
                "trade_count": rng.uniform(100.0, 500.0, size=n),
                "taker_buy_quote_vol": c * rng.uniform(4.0, 25.0, size=n),
            }
        )
        mts = ts[::5]
        met = pl.DataFrame(
            {
                "available_time_ms": mts,
                "open_interest": np.linspace(1e5, 1.1e5, len(mts)),
                "open_interest_value": np.linspace(5e9, 5.5e9, len(mts)),
                "top_ls_account_ratio": np.full(len(mts), 1.3),
                "top_ls_position_ratio": np.full(len(mts), 1.4),
                "global_ls_account_ratio": np.full(len(mts), 1.1),
                "taker_ls_vol_ratio": np.full(len(mts), 1.05),
            }
        )
        prem = pl.DataFrame({"available_time_ms": ts, "premium_bps": rng.normal(0.5, 1.5, size=n), "premium_high_bps": np.full(n, 2.0), "premium_low_bps": np.full(n, -2.0)})
        spot = kl.select(["open_time_ms", "available_time_ms", "open", "high", "low", "close", "volume", "quote_vol", "trade_count", "taker_buy_quote_vol"])
        fund = pl.DataFrame({"available_time_ms": np.array([ts[0], probe_ts + 60_000], dtype=np.int64), "funding_rate_bps": np.array([1.0, 8.0])})
        inputs[sym] = {"klines": kl, "metrics": met, "premium": prem, "spot": spot, "funding": fund, "coinbase": None}

    res = run_v3_multisymbol_contamination_audit(inputs, probe_ts, macro_events=[])
    assert res["symbols_checked"] == 3
    assert res["features_checked_per_symbol"] > 60
    assert res["passed"], f"v3 multi-symbol leakage: {res['leaked_columns'][:5]}"
