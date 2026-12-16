from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from src.alpha_discovery.discovery import evaluate_rule_mask
from src.oracle_engine.oracle import ExecutionCostModel
from src.trade_engine.timeline import TradeArrays
from src.utils.schemas import DiscoveredStrategy


@dataclass
class BacktestTradeRecord:
    trade_no: int
    strategy_id: str
    direction: str
    signal_time: int
    entry_time: int
    exit_time: int
    entry_raw_price: float
    entry_fill_price: float
    exit_raw_price: float
    exit_fill_price: float
    exit_reason: str
    holding_time_ms: int
    position_notional: float
    gross_return_bps: float
    fee_bps: float
    slippage_bps: float
    funding_bps: float
    net_return_bps: float
    net_pnl_usd: float
    equity_after_usd: float


class EventDrivenBacktestEngine:
    """Stage 9: Strictly Chronological Event-Driven Backtest Engine.

    Guarantees:
    - Processes decision events strictly in ascending timestamp order.
    - Never uses prices at or before `signal_time` for execution: fills occur at the first trade
      with `timestamp >= signal_time + latency_ms` plus conservative slippage.
    - Never assumes limit order fills (default Taker market-order approximation on trade tape).
    - Enforces `max_concurrent_positions`, capital constraints, cooldown, fees, slippage, and funding.
    - Explicitly tags trade-tape fill approximation limitations (no L2 order book depth).
    """

    FILL_LIMITATION_NOTE = (
        "Trade-tape approximation only: fills are simulated at the first observed trade at/after "
        "`event_time + latency_ms` plus conservative adverse slippage. No L2 order-book queue "
        "position or market-impact replay is modeled."
    )

    def __init__(
        self,
        trades: TradeArrays,
        cost_model: ExecutionCostModel,
        initial_capital: float = 10_000.0,
        cooldown_seconds: int = 5,
    ):
        self.trades = trades
        self.cost = cost_model
        self.initial_capital = float(initial_capital)
        self.cooldown_ms = int(cooldown_seconds * 1000)

    def run_strategy(
        self,
        strategy: DiscoveredStrategy,
        features_df: pl.DataFrame,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
        signal_drop_rate: float = 0.0,
        fill_failure_rate: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run an independent chronological event-driven backtest for a frozen DiscoveredStrategy."""
        df = features_df
        if start_ts_ms is not None:
            df = df.filter(pl.col("timestamp") >= start_ts_ms)
        if end_ts_ms is not None:
            df = df.filter(pl.col("timestamp") <= end_ts_ms)

        if df.height == 0:
            return self._empty_result(strategy)

        ts_arr = df["timestamp"].to_numpy().astype(np.int64)
        # Signals are computed strictly from causal features at each event timestamp T
        signal_mask = evaluate_rule_mask(df, strategy.entry_conditions)
        rng = np.random.default_rng(seed)

        trade_ts = self.trades.timestamp
        trade_price = self.trades.price
        n_ticks = self.trades.n_trades

        direction = strategy.direction
        tp_bps = float(strategy.take_profit_bps)
        sl_bps = float(strategy.stop_loss_bps)
        max_hold_ms = int(strategy.max_holding_seconds * 1000)

        equity = self.initial_capital
        peak_equity = equity
        max_dd_usd = 0.0
        max_dd_pct = 0.0
        total_fees_usd = 0.0
        total_slippage_usd = 0.0
        total_funding_usd = 0.0

        next_allowed_signal_ts = -10**18
        records: list[BacktestTradeRecord] = []
        equity_curve: list[dict[str, Any]] = [{"timestamp": int(ts_arr[0]), "equity_usd": equity, "drawdown_pct": 0.0}]

        signals_seen = 0
        signals_dropped = 0
        fills_failed = 0

        slip_frac = self.cost.slippage_bps / 10000.0
        fee_rt_bps = self.cost.round_trip_fee_bps

        for i in range(len(ts_arr)):
            if not signal_mask[i]:
                continue
            sig_t = int(ts_arr[i])
            # Single concurrent position + cooldown enforcement
            if sig_t < next_allowed_signal_ts:
                continue

            signals_seen += 1
            if signal_drop_rate > 0.0 and rng.random() < signal_drop_rate:
                signals_dropped += 1
                continue
            if fill_failure_rate > 0.0 and rng.random() < fill_failure_rate:
                fills_failed += 1
                continue
            if equity <= 0.0:
                break

            # Simulate order submission + latency: fill strictly at first trade >= sig_t + latency_ms
            req_entry_ts = sig_t + int(self.cost.latency_ms)
            e_idx = int(np.searchsorted(trade_ts, req_entry_ts, side="left"))
            if e_idx >= n_ticks:
                break

            t_in = int(trade_ts[e_idx])
            raw_p_in = float(trade_price[e_idx])
            if raw_p_in <= 0.0:
                continue
            if direction == "LONG":
                fill_p_in = raw_p_in * (1.0 + slip_frac)
                tp_price = raw_p_in * (1.0 + tp_bps / 10000.0)
                sl_price = raw_p_in * (1.0 - sl_bps / 10000.0)
            else:
                fill_p_in = raw_p_in * (1.0 - slip_frac)
                tp_price = raw_p_in * (1.0 - tp_bps / 10000.0)
                sl_price = raw_p_in * (1.0 + sl_bps / 10000.0)

            # Cap position notional by available capital * leverage (never infinite capital!)
            max_notional = equity * self.cost.leverage
            pos_notional = min(self.cost.position_notional, max_notional)
            if pos_notional <= 0.0:
                break

            # Step chronologically through subsequent market ticks until SL, TP, or max_hold_ms
            t_deadline = t_in + max_hold_ms
            exit_idx = -1
            exit_reason = "MAX_HOLDING"
            j = e_idx + 1
            while j < n_ticks and trade_ts[j] <= t_deadline:
                pj = float(trade_price[j])
                if direction == "LONG":
                    if pj <= sl_price:
                        exit_idx = j
                        exit_reason = "STOP_LOSS"
                        break
                    if pj >= tp_price:
                        exit_idx = j
                        exit_reason = "TAKE_PROFIT"
                        break
                else:
                    if pj >= sl_price:
                        exit_idx = j
                        exit_reason = "STOP_LOSS"
                        break
                    if pj <= tp_price:
                        exit_idx = j
                        exit_reason = "TAKE_PROFIT"
                        break
                j += 1

            # Exit fill respects exit latency!
            if exit_idx != -1:
                exit_decision_t = int(trade_ts[exit_idx])
            else:
                exit_decision_t = min(t_deadline, int(trade_ts[n_ticks - 1]))
            req_exit_ts = exit_decision_t + int(self.cost.latency_ms)
            x_idx = int(np.searchsorted(trade_ts, req_exit_ts, side="left"))
            if x_idx >= n_ticks:
                x_idx = n_ticks - 1

            t_out = int(trade_ts[x_idx])
            raw_p_out = float(trade_price[x_idx])
            if direction == "LONG":
                fill_p_out = raw_p_out * (1.0 - slip_frac)
                gross_bps = (raw_p_out - raw_p_in) / raw_p_in * 10000.0
                net_ex_fee_bps = (fill_p_out - fill_p_in) / fill_p_in * 10000.0
            else:
                fill_p_out = raw_p_out * (1.0 + slip_frac)
                gross_bps = (raw_p_in - raw_p_out) / raw_p_in * 10000.0
                net_ex_fee_bps = (fill_p_in - fill_p_out) / fill_p_in * 10000.0

            hold_ms = max(t_out - t_in, 0)
            fund_bps = self.cost.funding_bps(float(hold_ms))
            slip_bps_eff = gross_bps - net_ex_fee_bps
            net_bps = net_ex_fee_bps - fee_rt_bps - fund_bps

            net_pnl_usd = pos_notional * (net_bps / 10000.0)
            fee_usd = pos_notional * (fee_rt_bps / 10000.0)
            slip_usd = pos_notional * (abs(slip_bps_eff) / 10000.0)
            fund_usd = pos_notional * (fund_bps / 10000.0)

            equity += net_pnl_usd
            total_fees_usd += fee_usd
            total_slippage_usd += slip_usd
            total_funding_usd += fund_usd

            if equity > peak_equity:
                peak_equity = equity
            dd_usd = peak_equity - equity
            dd_pct = (dd_usd / peak_equity * 100.0) if peak_equity > 0 else 0.0
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

            rec = BacktestTradeRecord(
                trade_no=len(records) + 1,
                strategy_id=strategy.strategy_id,
                direction=direction,
                signal_time=sig_t,
                entry_time=t_in,
                exit_time=t_out,
                entry_raw_price=raw_p_in,
                entry_fill_price=fill_p_in,
                exit_raw_price=raw_p_out,
                exit_fill_price=fill_p_out,
                exit_reason=exit_reason,
                holding_time_ms=hold_ms,
                position_notional=pos_notional,
                gross_return_bps=round(gross_bps, 4),
                fee_bps=round(fee_rt_bps, 4),
                slippage_bps=round(slip_bps_eff, 4),
                funding_bps=round(fund_bps, 6),
                net_return_bps=round(net_bps, 4),
                net_pnl_usd=round(net_pnl_usd, 4),
                equity_after_usd=round(equity, 4),
            )
            records.append(rec)
            equity_curve.append(
                {"timestamp": t_out, "equity_usd": round(equity, 4), "drawdown_pct": round(dd_pct, 4)}
            )

            next_allowed_signal_ts = t_out + self.cooldown_ms

        return self._summarize(
            strategy=strategy,
            records=records,
            equity_curve=equity_curve,
            final_equity=equity,
            max_dd_usd=max_dd_usd,
            max_dd_pct=max_dd_pct,
            total_fees_usd=total_fees_usd,
            total_slippage_usd=total_slippage_usd,
            total_funding_usd=total_funding_usd,
            signals_seen=signals_seen,
            signals_dropped=signals_dropped,
            fills_failed=fills_failed,
        )

    def _empty_result(self, strategy: DiscoveredStrategy) -> dict[str, Any]:
        return self._summarize(strategy, [], [], self.initial_capital, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)

    def _summarize(
        self,
        strategy: DiscoveredStrategy,
        records: list[BacktestTradeRecord],
        equity_curve: list[dict[str, Any]],
        final_equity: float,
        max_dd_usd: float,
        max_dd_pct: float,
        total_fees_usd: float,
        total_slippage_usd: float,
        total_funding_usd: float,
        signals_seen: int,
        signals_dropped: int,
        fills_failed: int,
    ) -> dict[str, Any]:
        n = len(records)
        if n == 0:
            return {
                "strategy_id": strategy.strategy_id,
                "strategy_name": strategy.strategy_name,
                "direction": strategy.direction,
                "trade_count": 0,
                "signals_seen": signals_seen,
                "signals_dropped": signals_dropped,
                "fills_failed": fills_failed,
                "win_rate": 0.0,
                "avg_net_return_bps": 0.0,
                "total_net_return_bps": 0.0,
                "profit_factor": 0.0,
                "initial_capital_usd": self.initial_capital,
                "final_equity_usd": round(final_equity, 4),
                "total_pnl_usd": round(final_equity - self.initial_capital, 4),
                "return_pct": round((final_equity - self.initial_capital) / self.initial_capital * 100.0, 4),
                "max_drawdown_usd": round(max_dd_usd, 4),
                "max_drawdown_pct": round(max_dd_pct, 4),
                "total_fees_usd": 0.0,
                "total_slippage_usd": 0.0,
                "total_funding_usd": 0.0,
                "avg_holding_seconds": 0.0,
                "fill_limitation_note": self.FILL_LIMITATION_NOTE,
                "trades": [],
                "equity_curve": equity_curve,
            }

        net_rets = np.array([r.net_return_bps for r in records], dtype=np.float64)
        wins = net_rets[net_rets > 0.0]
        losses = net_rets[net_rets <= 0.0]
        gross_win = float(np.sum(wins)) if len(wins) else 0.0
        gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
        pf = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)

        return {
            "strategy_id": strategy.strategy_id,
            "strategy_name": strategy.strategy_name,
            "direction": strategy.direction,
            "trade_count": n,
            "signals_seen": signals_seen,
            "signals_dropped": signals_dropped,
            "fills_failed": fills_failed,
            "win_rate": round(float(len(wins) / n), 4),
            "avg_net_return_bps": round(float(np.mean(net_rets)), 4),
            "total_net_return_bps": round(float(np.sum(net_rets)), 4),
            "profit_factor": round(min(pf, 99.0), 4),
            "initial_capital_usd": self.initial_capital,
            "final_equity_usd": round(final_equity, 4),
            "total_pnl_usd": round(final_equity - self.initial_capital, 4),
            "return_pct": round((final_equity - self.initial_capital) / self.initial_capital * 100.0, 4),
            "max_drawdown_usd": round(max_dd_usd, 4),
            "max_drawdown_pct": round(max_dd_pct, 4),
            "total_fees_usd": round(total_fees_usd, 4),
            "total_slippage_usd": round(total_slippage_usd, 4),
            "total_funding_usd": round(total_funding_usd, 4),
            "avg_holding_seconds": round(float(np.mean([r.holding_time_ms for r in records])) / 1000.0, 2),
            "fill_limitation_note": self.FILL_LIMITATION_NOTE,
            "trades": [r.__dict__ for r in records],
            "equity_curve": equity_curve,
        }


def run_stress_test_suite(
    trades: TradeArrays,
    strategy: DiscoveredStrategy,
    features_df: pl.DataFrame,
    base_cost: ExecutionCostModel,
    start_ts_ms: int | None = None,
    end_ts_ms: int | None = None,
    initial_capital: float = 10_000.0,
    cooldown_seconds: int = 5,
    stress_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Section 12.2: Full execution stress test suite (fees, slippage, latency, dropped signals, fill failures)."""
    cfg = stress_cfg or {
        "fee_multipliers": [1.0, 1.25, 1.5, 2.0],
        "slippage_multipliers": [1.0, 1.25, 1.5, 2.0],
        "latencies_ms": [100, 200, 500, 1000],
        "signal_drop_rates": [0.1, 0.25],
        "fill_failure_rates": [0.1, 0.25],
    }

    rows: list[dict[str, Any]] = []

    def run_case(label: str, cm: ExecutionCostModel, drop: float = 0.0, fail: float = 0.0):
        eng = EventDrivenBacktestEngine(trades, cm, initial_capital=initial_capital, cooldown_seconds=cooldown_seconds)
        res = eng.run_strategy(
            strategy,
            features_df,
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            signal_drop_rate=drop,
            fill_failure_rate=fail,
            seed=seed,
        )
        rows.append(
            {
                "stress_case": label,
                "taker_fee_bps": cm.taker_fee_bps,
                "slippage_bps": cm.slippage_bps,
                "latency_ms": cm.latency_ms,
                "signal_drop_rate": drop,
                "fill_failure_rate": fail,
                "trade_count": res["trade_count"],
                "win_rate": res["win_rate"],
                "avg_net_return_bps": res["avg_net_return_bps"],
                "total_pnl_usd": res["total_pnl_usd"],
                "profit_factor": res["profit_factor"],
                "max_drawdown_pct": res["max_drawdown_pct"],
            }
        )

    for mult in cfg.get("fee_multipliers", [1.0, 1.25, 1.5, 2.0]):
        cm = ExecutionCostModel(
            maker_fee_bps=base_cost.maker_fee_bps * mult,
            taker_fee_bps=base_cost.taker_fee_bps * mult,
            slippage_bps=base_cost.slippage_bps,
            latency_ms=base_cost.latency_ms,
            position_notional=base_cost.position_notional,
            leverage=base_cost.leverage,
            funding_rate_8h_bps=base_cost.funding_rate_8h_bps,
            fee_mode=base_cost.fee_mode,
        )
        run_case(f"fee_x{mult:.2f}", cm)

    for mult in cfg.get("slippage_multipliers", [1.25, 1.5, 2.0]):
        if mult == 1.0:
            continue
        cm = ExecutionCostModel(
            maker_fee_bps=base_cost.maker_fee_bps,
            taker_fee_bps=base_cost.taker_fee_bps,
            slippage_bps=base_cost.slippage_bps * mult,
            latency_ms=base_cost.latency_ms,
            position_notional=base_cost.position_notional,
            leverage=base_cost.leverage,
            funding_rate_8h_bps=base_cost.funding_rate_8h_bps,
            fee_mode=base_cost.fee_mode,
        )
        run_case(f"slippage_x{mult:.2f}", cm)

    for lat in cfg.get("latencies_ms", [200, 500, 1000]):
        if lat == base_cost.latency_ms:
            continue
        cm = ExecutionCostModel(
            maker_fee_bps=base_cost.maker_fee_bps,
            taker_fee_bps=base_cost.taker_fee_bps,
            slippage_bps=base_cost.slippage_bps,
            latency_ms=int(lat),
            position_notional=base_cost.position_notional,
            leverage=base_cost.leverage,
            funding_rate_8h_bps=base_cost.funding_rate_8h_bps,
            fee_mode=base_cost.fee_mode,
        )
        run_case(f"latency_{lat}ms", cm)

    for dr in cfg.get("signal_drop_rates", [0.1, 0.25]):
        if dr > 0:
            run_case(f"signal_drop_{int(dr*100)}pct", base_cost, drop=float(dr))

    for fr in cfg.get("fill_failure_rates", [0.1, 0.25]):
        if fr > 0:
            run_case(f"fill_fail_{int(fr*100)}pct", base_cost, fail=float(fr))

    return rows
