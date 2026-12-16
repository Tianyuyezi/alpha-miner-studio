from __future__ import annotations

import concurrent.futures
import datetime as dt
import threading
import time
import uuid
from typing import Any

import numpy as np
import polars as pl
import requests

from engine.data_hub.downloader import TOP15_SYMBOLS
from engine.execution.l2_simulator import (
    build_synthetic_fallback_book,
    probe_15coin_l2_liquidity,
    simulate_l2_execution,
)
from engine.registry.store import STUDIO_ROOT, StudioRegistry
from engine.strategies.swing_engines import EXEC_PROFILES, _build_hysteresis_invvol_weights

FIXED_LOWVOL_MOM_W = np.array([-0.45, 0.30, 0.10, 0.10, 0.05], dtype=np.float64)
XS_FEATS = [
    "rel_rv_72h_bps",
    "rel_vol_adj_mom_72h",
    "rel_ret_24h_bps",
    "rel_funding_bps",
    "rel_prem_bps",
]
EIGHT_HOURS_MS = 8 * 3_600_000


def _utc_iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _latest_8h_boundary_ms(now_ms: int) -> int:
    return (now_ms // EIGHT_HOURS_MS) * EIGHT_HOURS_MS


def fetch_public_live_snapshot(symbols: list[str] | None = None, timeout: float = 4.0) -> tuple[str, dict[str, dict[str, float]]]:
    """Fetch 100% free public Binance USD-M Futures mark prices, 24h changes & live funding rates."""
    syms = set(symbols or TOP15_SYMBOLS)
    out: dict[str, dict[str, float]] = {}
    try:
        r_prem = requests.get("https://fapi.binance.com/fapi/v1/premiumIndex", timeout=timeout)
        r_24h = requests.get("https://fapi.binance.com/fapi/v1/ticker/24hr", timeout=timeout)
        if r_prem.status_code == 200 and r_24h.status_code == 200:
            t24_map = {row["symbol"]: row for row in r_24h.json() if row.get("symbol") in syms}
            for row in r_prem.json():
                sym = row.get("symbol")
                if sym not in syms:
                    continue
                mp = float(row.get("markPrice") or 0.0)
                ip = float(row.get("indexPrice") or mp or 1.0)
                fr_bps = float(row.get("lastFundingRate") or 0.0) * 10000.0
                prem_bps = (mp - ip) / max(ip, 1e-9) * 10000.0
                t24 = t24_map.get(sym, {})
                out[sym] = {
                    "mark_price": mp,
                    "index_price": ip,
                    "funding_rate_bps": round(fr_bps, 4),
                    "perp_prem_bps": round(prem_bps, 3),
                    "chg_24h_pct": round(float(t24.get("priceChangePercent") or 0.0), 2),
                    "vol_24h_usd": round(float(t24.get("quoteVolume") or 0.0), 0),
                }
            if len(out) >= 6:
                return "BINANCE_PUBLIC_LIVE", out
    except Exception:
        pass

    pq = STUDIO_ROOT / "storage" / "parquet" / "studio_master_panel_15m.parquet"
    if pq.exists():
        df = pl.read_parquet(pq)
        max_ts = int(df["timestamp"].max())
        latest = df.filter(pl.col("timestamp") == max_ts)
        for r in latest.iter_rows(named=True):
            sym = r["symbol"]
            if sym in syms:
                out[sym] = {
                    "mark_price": float(r["close"]),
                    "index_price": float(r["close"]),
                    "funding_rate_bps": round(float(r.get("funding_rate_bps") or 0.0), 4),
                    "perp_prem_bps": round(float(r.get("perp_prem_bps") or 0.0), 3),
                    "chg_24h_pct": round(float(r.get("ret_24h_bps") or 0.0) / 100.0, 2),
                    "vol_24h_usd": round(float(r.get("quote_vol") or 0.0) * 96.0, 0),
                }
    return "LOCAL_PARQUET_FALLBACK", out


def fetch_live_72h_kline_factors(
    symbols: list[str],
    live_snap: dict[str, dict[str, float]],
    timeout: float = 4.0,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Fetch fresh trailing 75h (300 x 15m) live Binance klines to compute up-to-the-minute causal factors.

    Ensures 24/7 paper trading NEVER uses stale static historical Parquet factors when online!
    Falls back cleanly to latest Parquet bar when running offline/sandboxed.
    """
    def _one_klines(sym: str) -> tuple[str, dict[str, Any] | None]:
        try:
            r = requests.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": sym, "interval": "15m", "limit": 300},
                timeout=timeout,
            )
            if r.status_code == 200 and isinstance(r.json(), list) and len(r.json()) >= 290:
                rows = r.json()
                cl = np.array([float(x[4]) for x in rows], dtype=np.float64)
                rets = np.diff(cl) / np.maximum(cl[:-1], 1e-9) * 10000.0
                ret_24h = (cl[-1] - cl[-97]) / max(cl[-97], 1e-9) * 10000.0
                ret_72h = (cl[-1] - cl[-289]) / max(cl[-289], 1e-9) * 10000.0
                rv_72h = float(np.sqrt(np.sum(rets[-288:] ** 2)))
                vol_adj_mom_72h = ret_72h / max(rv_72h, 30.0)
                er_72h = abs(ret_72h) / (float(np.sum(np.abs(rets[-288:]))) + 1e-6)
                regime = "TREND_UP" if (ret_72h > 150 and er_72h >= 0.16) else ("TREND_DOWN" if (ret_72h < -150 and er_72h >= 0.16) else "RANGE")
                return sym, {
                    "ret_24h_bps": float(ret_24h),
                    "ret_72h_bps": float(ret_72h),
                    "rv_72h_bps": rv_72h,
                    "vol_adj_mom_72h": float(vol_adj_mom_72h),
                    "regime": regime,
                    "event_decay_score": 0.0,
                }
        except Exception:
            pass
        return sym, None

    live_f: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for sym, res in ex.map(_one_klines, symbols):
            if res is not None:
                live_f[sym] = res

    if len(live_f) == len(symbols) and len(symbols) >= 6:
        return "LIVE_72H_KLINES", live_f

    # Clean fallback from latest master Parquet panel
    pq = STUDIO_ROOT / "storage" / "parquet" / "studio_master_panel_15m.parquet"
    fb: dict[str, dict[str, Any]] = {}
    if pq.exists():
        df = pl.read_parquet(pq)
        max_ts = int(df["timestamp"].max())
        latest = df.filter((pl.col("timestamp") == max_ts) & pl.col("symbol").is_in(symbols))
        for r in latest.iter_rows(named=True):
            fb[r["symbol"]] = {
                "ret_24h_bps": float(r.get("ret_24h_bps") or 0.0),
                "ret_72h_bps": float(r.get("ret_72h_bps") or 0.0),
                "rv_72h_bps": float(r.get("rv_72h_bps") or 200.0),
                "vol_adj_mom_72h": float(r.get("vol_adj_mom_72h") or 0.0),
                "regime": str(r.get("regime") or "NORMAL"),
                "event_decay_score": round(float(r.get("event_decay_score") or 0.0), 3),
            }
    return "LOCAL_PARQUET_FALLBACK", fb


class PaperTradingEngine:
    """Phase 2.5 24/7 Real-Time Paper Trading, L2 Execution Simulation, 8h Funding & Decay Audit Engine."""

    def __init__(self, registry: StudioRegistry, interval_seconds: int = 60):
        self.registry = registry
        self.interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> dict[str, Any]:
        with self._lock:
            acc = self.registry.ensure_paper_account()
            if acc["kill_switch_triggered"]:
                raise ValueError(f"风控熔断已触发 ({acc['kill_reason']})，请先重置模拟账户后再启动")
            acc["is_running"] = True
            self.registry.save_paper_account(acc)
            if self._thread is None or not self._thread.is_alive():
                self._stop_evt.clear()
                self._thread = threading.Thread(target=self._loop, daemon=True, name="paper-trader-daemon")
                self._thread.start()
        return self.tick_once()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_evt.set()
            acc = self.registry.ensure_paper_account()
            acc["is_running"] = False
            self.registry.save_paper_account(acc)
        return self.get_state()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                acc = self.registry.ensure_paper_account()
                if not acc["is_running"] or acc["kill_switch_triggered"]:
                    break
                self.tick_once()
            except Exception:
                pass
            self._stop_evt.wait(self.interval_seconds)

    def _get_latest_wf_weights(self) -> np.ndarray:
        wf_w = FIXED_LOWVOL_MOM_W.copy()
        exp = self.registry.get_latest_experiment()
        if exp:
            strats = self.registry.list_strategies(exp["experiment_id"], "hybrid_taker_maker_7bps")
            wf_rec = next((s for s in strats if s["name"] == "STRAT_XS_WF_RIDGE"), None)
            if wf_rec and wf_rec.get("metrics", {}).get("factor_weights"):
                wmap = {x["feature"]: float(x["weight"]) for x in wf_rec["metrics"]["factor_weights"]}
                raw_v = np.array([wmap.get(f, 0.0) for f in XS_FEATS], dtype=np.float64)
                norm = float(np.sum(np.abs(raw_v)))
                if norm > 1e-6:
                    wf_w = raw_v / norm
        return wf_w

    def _score_universe(
        self,
        syms: list[str],
        live_snap: dict[str, dict[str, float]],
        raw_factors: dict[str, dict[str, Any]],
        enabled_strategies: list[str],
        prev_long: set[int],
        prev_short: set[int],
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        n_s = len(syms)
        if n_s < 6:
            return np.zeros(n_s), []

        rv_vec = np.array([float(raw_factors[s]["rv_72h_bps"]) for s in syms], dtype=np.float64)
        mom_vec = np.array([float(raw_factors[s]["vol_adj_mom_72h"]) for s in syms], dtype=np.float64)
        r24_vec = np.array([float(raw_factors[s]["ret_24h_bps"]) for s in syms], dtype=np.float64)
        fnd_vec = np.array([float(live_snap[s]["funding_rate_bps"]) for s in syms], dtype=np.float64)
        prm_vec = np.array([float(live_snap[s]["perp_prem_bps"]) for s in syms], dtype=np.float64)

        x_mat = np.column_stack(
            [
                rv_vec - np.mean(rv_vec),
                mom_vec - np.mean(mom_vec),
                r24_vec - np.mean(r24_vec),
                fnd_vec - np.mean(fnd_vec),
                prm_vec - np.mean(prm_vec),
            ]
        )
        mu = np.mean(x_mat, axis=0, keepdims=True)
        sd = np.std(x_mat, axis=0, keepdims=True) + 1e-9
        x_z = np.clip((x_mat - mu) / sd, -3.5, 3.5)

        wf_w = self._get_latest_wf_weights()
        use_wf = "STRAT_XS_WF_RIDGE" in enabled_strategies
        use_rule = "STRAT_XS_LOWVOL_MOM" in enabled_strategies
        if use_wf and use_rule:
            score = 0.5 * (x_z @ wf_w) + 0.5 * (x_z @ FIXED_LOWVOL_MOM_W)
        elif use_wf:
            score = x_z @ wf_w
        elif use_rule:
            score = x_z @ FIXED_LOWVOL_MOM_W
        else:
            score = np.zeros(n_s, dtype=np.float64)

        w, long_set, short_set = _build_hysteresis_invvol_weights(score, rv_vec, prev_long, prev_short, top_k=3, hold_k=5)
        if not (use_wf or use_rule):
            w = np.zeros(n_s, dtype=np.float64)
            long_set, short_set = set(), set()

        tickers = []
        for i, s in enumerate(syms):
            q = live_snap[s]
            rf = raw_factors[s]
            tickers.append(
                {
                    "symbol": s,
                    "mark_price": q["mark_price"],
                    "chg_24h_pct": q["chg_24h_pct"],
                    "funding_rate_bps": q["funding_rate_bps"],
                    "perp_prem_bps": q["perp_prem_bps"],
                    "regime": rf.get("regime", "NORMAL"),
                    "event_decay": rf.get("event_decay_score", 0.0),
                    "alpha_score": round(float(score[i]), 3),
                    "target_side": "LONG" if i in long_set else ("SHORT" if i in short_set else "FLAT"),
                    "target_weight": round(float(w[i]), 4),
                }
            )
        tickers.sort(key=lambda r: -r["alpha_score"])
        return w, tickers

    def _settle_8h_funding_locked(
        self,
        acc: dict[str, Any],
        open_pos: list[dict[str, Any]],
        live_snap: dict[str, dict[str, float]],
        now_ms: int,
        now_utc: str,
        sample_mode: str,
        force_settlements: int = 0,
    ) -> float:
        """Settle real 8-hour UTC perpetual funding payments across open positions (00:00/08:00/16:00 UTC)."""
        last_f_ms = int(acc.get("last_funding_ms") or 0)
        cur_b = _latest_8h_boundary_ms(now_ms)
        if force_settlements > 0:
            n_settle = force_settlements
        elif last_f_ms == 0:
            acc["last_funding_ms"] = cur_b
            return 0.0
        elif cur_b > last_f_ms:
            n_settle = max(1, int((cur_b - last_f_ms) // EIGHT_HOURS_MS))
        else:
            return 0.0

        acc["last_funding_ms"] = cur_b
        if not open_pos:
            return 0.0

        tot_net_fund_usd = 0.0
        for p in open_pos:
            sym = p["symbol"]
            fr_bps = float(live_snap.get(sym, {}).get("funding_rate_bps", 0.0))
            if abs(fr_bps) < 1e-6:
                continue
            mp = float(live_snap.get(sym, {}).get("mark_price", p["mark_price"]))
            pos_notional = abs(p["qty"] * mp)
            # LONG pays positive funding; SHORT earns positive funding!
            sign_pnl = -1.0 if p["direction"] == "LONG" else 1.0
            fund_pnl_usd = round(sign_pnl * pos_notional * (fr_bps / 10000.0) * n_settle, 4)
            p["funding_accrued_usd"] = round(float(p.get("funding_accrued_usd", 0.0)) + fund_pnl_usd, 4)
            self.registry.upsert_paper_position(p)

            acc["cash_usd"] = round(acc["cash_usd"] + fund_pnl_usd, 4)
            acc["realized_pnl_usd"] = round(acc["realized_pnl_usd"] + fund_pnl_usd, 4)
            acc["total_funding_usd"] = round(float(acc.get("total_funding_usd", 0.0)) + fund_pnl_usd, 4)
            tot_net_fund_usd += fund_pnl_usd

            self.registry.insert_paper_order(
                {
                    "order_id": f"FND_{uuid.uuid4().hex[:8]}",
                    "timestamp_ms": now_ms,
                    "timestamp_utc": now_utc,
                    "symbol": sym,
                    "strategy_name": p["strategy_name"],
                    "action": "FUNDING_8H",
                    "direction": p["direction"],
                    "order_type": "PERP_FUNDING_SETTLE",
                    "price": round(mp, 6),
                    "notional_usd": round(pos_notional, 2),
                    "fee_usd": 0.0,
                    "slippage_bps": 0.0,
                    "realized_pnl_usd": fund_pnl_usd,
                    "reason": f"{n_settle}x 8h funding @ {fr_bps:+.3f}bps",
                    "signal_price": round(mp, 6),
                    "mid_price": round(mp, 6),
                    "spread_bps": 0.0,
                    "impact_bps": 0.0,
                    "impl_shortfall_bps": 0.0,
                    "levels_consumed": 0,
                    "maker_filled": False,
                    "latency_ms": 0,
                    "book_source": "FUNDING_SETTLEMENT",
                    "sample_mode": sample_mode,
                }
            )
        return round(tot_net_fund_usd, 4)

    def _execute_rebalance_step_locked(
        self,
        acc: dict[str, Any],
        syms: list[str],
        live_snap: dict[str, dict[str, float]],
        raw_factors: dict[str, dict[str, Any]],
        feed_source: str,
        factor_source: str,
        now_ms: int,
        sample_mode: str = "LIVE_FORWARD",
        force_funding_settlements: int = 0,
        use_live_l2: bool = True,
        seed_base: int | None = None,
    ) -> None:
        now_utc = _utc_iso(now_ms)
        prof = EXEC_PROFILES.get(acc["exec_profile"], EXEC_PROFILES["hybrid_taker_maker_7bps"])
        latency_ms = int(acc.get("latency_ms") or 250)
        order_mode = str(acc.get("order_mode") or "HYBRID_MAKER_FALLBACK")

        open_pos = self.registry.list_paper_positions(status="OPEN")

        # 1. Real 8h Funding Settlement check
        self._settle_8h_funding_locked(acc, open_pos, live_snap, now_ms, now_utc, sample_mode, force_settlements=force_funding_settlements)

        # 2. Mark-to-market all open positions
        total_unreal = 0.0
        for p in open_pos:
            sym = p["symbol"]
            if sym in live_snap and live_snap[sym]["mark_price"] > 0:
                mp = float(live_snap[sym]["mark_price"])
                p["mark_price"] = mp
                sign = 1.0 if p["direction"] == "LONG" else -1.0
                upnl = sign * (mp - p["entry_price"]) * p["qty"]
                ubps = sign * (mp - p["entry_price"]) / max(p["entry_price"], 1e-9) * 10000.0
                p["unrealized_pnl_usd"] = round(upnl, 4)
                p["unrealized_bps"] = round(ubps, 2)
                self.registry.upsert_paper_position(p)
            total_unreal += float(p["unrealized_pnl_usd"])

        acc["unrealized_pnl_usd"] = round(total_unreal, 2)
        acc["equity_usd"] = round(acc["cash_usd"] + total_unreal, 2)
        acc["peak_equity_usd"] = max(acc["peak_equity_usd"], acc["equity_usd"])
        dd_pct = (acc["peak_equity_usd"] - acc["equity_usd"]) / max(acc["peak_equity_usd"], 1e-9) * 100.0
        acc["max_dd_pct"] = round(max(acc["max_dd_pct"], dd_pct), 3)

        # 3. Kill-Switch Risk Control Check
        if not acc["kill_switch_triggered"] and dd_pct >= acc["max_dd_kill_pct"]:
            acc["kill_switch_triggered"] = True
            acc["is_running"] = False
            acc["kill_reason"] = f"Drawdown {dd_pct:.2f}% >= Kill Limit {acc['max_dd_kill_pct']:.2f}%"
            for idx_k, p in enumerate(open_pos):
                mp = float(live_snap.get(p["symbol"], {}).get("mark_price", p["mark_price"]))
                self._close_position_l2_locked(
                    acc, p, mp, now_ms, now_utc, "KILL_SWITCH", prof, latency_ms, "L2_TAKER_SWEEP",
                    sample_mode, use_live_l2=use_live_l2, seed=(seed_base + idx_k) if seed_base is not None else None,
                )
            open_pos = []

        # 4. Score 15-Coin Universe & Rebalance via L2 Order Book Execution Simulator
        sym_to_idx = {s: i for i, s in enumerate(syms)}
        prev_l_idx = {sym_to_idx[p["symbol"]] for p in open_pos if p["direction"] == "LONG" and p["symbol"] in sym_to_idx}
        prev_s_idx = {sym_to_idx[p["symbol"]] for p in open_pos if p["direction"] == "SHORT" and p["symbol"] in sym_to_idx}

        w_target, tickers = self._score_universe(syms, live_snap, raw_factors, acc.get("enabled_strategies", []), prev_l_idx, prev_s_idx)

        if not acc["kill_switch_triggered"] and len(syms) == len(w_target):
            gross_notional = float(acc["notional_usd"])
            target_map = {syms[i]: float(w_target[i]) for i in range(len(syms)) if abs(w_target[i]) > 1e-4}
            open_by_sym = {p["symbol"]: p for p in open_pos}

            # Close exited or flipped legs on L2 book
            for idx_c, (sym, p) in enumerate(list(open_by_sym.items())):
                tw = target_map.get(sym, 0.0)
                want_dir = "LONG" if tw > 0 else ("SHORT" if tw < 0 else "FLAT")
                if want_dir != p["direction"]:
                    mp = float(live_snap.get(sym, {}).get("mark_price", p["mark_price"]))
                    self._close_position_l2_locked(
                        acc, p, mp, now_ms, now_utc, "XS_REBALANCE_EXIT", prof, latency_ms, order_mode,
                        sample_mode, use_live_l2=use_live_l2, seed=(seed_base + 100 + idx_c) if seed_base is not None else None,
                    )
                    open_by_sym.pop(sym, None)

            # Open new target legs on L2 book
            strat_lbl = "+".join(acc.get("enabled_strategies", [])[:2]) or "STRAT_XS_WF_RIDGE"
            for idx_o, (sym, tw) in enumerate(target_map.items()):
                if sym in open_by_sym or len(open_by_sym) >= int(acc["max_positions"]):
                    continue
                mp = float(live_snap[sym]["mark_price"])
                if mp <= 0:
                    continue
                direction = "LONG" if tw > 0 else "SHORT"
                side = "BUY" if direction == "LONG" else "SELL"
                leg_notional = round(abs(tw) * gross_notional, 2)
                l2_bk = None if use_live_l2 else build_synthetic_fallback_book(sym, ref_price=mp, ts_ms=now_ms)
                fill = simulate_l2_execution(
                    symbol=sym,
                    side=side,
                    notional_usd=leg_notional,
                    signal_price=mp,
                    order_mode=order_mode,
                    latency_ms=latency_ms,
                    taker_fee_bps=prof.entry_fee_bps,
                    maker_fee_bps=prof.tp_maker_fee_bps,
                    live_book=l2_bk,
                    measure_real_latency=bool(use_live_l2 and feed_source == "BINANCE_PUBLIC_LIVE"),
                    seed=(seed_base + 200 + idx_o) if seed_base is not None else None,
                )

                acc["cash_usd"] = round(acc["cash_usd"] - fill.fee_usd, 4)
                acc["total_fees_usd"] = round(acc["total_fees_usd"] + fill.fee_usd, 4)
                acc["realized_pnl_usd"] = round(acc["realized_pnl_usd"] - fill.fee_usd, 4)

                sign = 1.0 if direction == "LONG" else -1.0
                upnl = sign * (mp - fill.fill_price) * fill.qty
                ubps = sign * (mp - fill.fill_price) / max(fill.fill_price, 1e-9) * 10000.0
                pos = {
                    "position_id": f"POS_{uuid.uuid4().hex[:8]}",
                    "symbol": sym,
                    "strategy_name": strat_lbl,
                    "direction": direction,
                    "qty": fill.qty,
                    "notional_usd": leg_notional,
                    "entry_price": fill.fill_price,
                    "mark_price": round(mp, 6),
                    "unrealized_pnl_usd": round(upnl, 4),
                    "unrealized_bps": round(ubps, 2),
                    "funding_accrued_usd": 0.0,
                    "opened_at_ms": now_ms,
                    "status": "OPEN",
                }
                self.registry.upsert_paper_position(pos)
                open_by_sym[sym] = pos
                self.registry.insert_paper_order(
                    {
                        "order_id": f"ORD_{uuid.uuid4().hex[:8]}",
                        "timestamp_ms": now_ms,
                        "timestamp_utc": now_utc,
                        "symbol": sym,
                        "strategy_name": strat_lbl,
                        "action": "OPEN",
                        "direction": direction,
                        "order_type": fill.order_type,
                        "price": fill.fill_price,
                        "notional_usd": leg_notional,
                        "fee_usd": fill.fee_usd,
                        "slippage_bps": fill.impl_shortfall_bps,
                        "realized_pnl_usd": -fill.fee_usd,
                        "reason": f"XS_W={tw:+.3f} · {fill.book_source}",
                        "signal_price": fill.signal_price,
                        "mid_price": fill.mid_price,
                        "spread_bps": fill.spread_bps,
                        "impact_bps": fill.impact_bps,
                        "impl_shortfall_bps": fill.impl_shortfall_bps,
                        "levels_consumed": fill.levels_consumed,
                        "maker_filled": fill.maker_filled,
                        "latency_ms": fill.latency_ms,
                        "book_source": fill.book_source,
                        "sample_mode": sample_mode,
                    }
                )

        # 5. Final equity snapshot
        final_open = self.registry.list_paper_positions(status="OPEN")
        final_unreal = sum(float(p["unrealized_pnl_usd"]) for p in final_open)
        acc["unrealized_pnl_usd"] = round(final_unreal, 2)
        acc["equity_usd"] = round(acc["cash_usd"] + final_unreal, 2)
        acc["peak_equity_usd"] = max(acc["peak_equity_usd"], acc["equity_usd"])
        cur_dd = (acc["peak_equity_usd"] - acc["equity_usd"]) / max(acc["peak_equity_usd"], 1e-9) * 100.0
        acc["max_dd_pct"] = round(max(acc["max_dd_pct"], cur_dd), 3)
        acc["last_feed_source"] = feed_source
        acc["factor_source"] = factor_source
        acc["sample_mode"] = sample_mode
        acc["last_tick_utc"] = now_utc
        acc["live_tickers"] = tickers
        self.registry.save_paper_account(acc)

        btc_p = float(live_snap.get("BTCUSDT", {}).get("mark_price", 0.0))
        self.registry.insert_paper_snapshot(
            {
                "ts_ms": now_ms,
                "ts_utc": now_utc,
                "equity_usd": acc["equity_usd"],
                "cash_usd": acc["cash_usd"],
                "unrealized_pnl_usd": acc["unrealized_pnl_usd"],
                "drawdown_pct": round(cur_dd, 3),
                "open_positions": len(final_open),
                "btc_price": btc_p,
                "feed_source": f"{feed_source}|{factor_source}",
            }
        )

    def tick_once(self) -> dict[str, Any]:
        """Execute one live L2-simulated mark-to-market, 8h funding check, and rebalance cycle."""
        with self._lock:
            now_ms = int(time.time() * 1000)
            acc = self.registry.ensure_paper_account()
            feed_source, live_snap = fetch_public_live_snapshot(TOP15_SYMBOLS)
            if not live_snap:
                return self.get_state()
            syms = sorted([s for s in TOP15_SYMBOLS if s in live_snap])
            factor_source, raw_factors = fetch_live_72h_kline_factors(syms, live_snap)
            syms = [s for s in syms if s in raw_factors]
            self._execute_rebalance_step_locked(
                acc, syms, live_snap, raw_factors, feed_source, factor_source, now_ms,
                sample_mode="LIVE_FORWARD", force_funding_settlements=0, use_live_l2=True,
            )
            return self.get_state()

    def run_replay_verification(self, steps: int = 10, seed: int = 42) -> dict[str, Any]:
        """Run N sequential 48h L2-simulated rebalance + 8h funding verification cycles over recent OOS bars.

        Explicitly tagged `sample_mode='REPLAY_VERIFY'` so it is NEVER conflated with pure live forward samples.
        """
        with self._lock:
            pq = STUDIO_ROOT / "storage" / "parquet" / "studio_master_panel_15m.parquet"
            if not pq.exists():
                raise FileNotFoundError("Master panel parquet missing.")
            df = pl.read_parquet(pq)
            syms = sorted([s for s in TOP15_SYMBOLS if s in df["symbol"].unique().to_list()])
            ts_cnt = df.group_by("timestamp").len().filter(pl.col("len") == len(syms)).sort("timestamp")
            all_ts = ts_cnt["timestamp"].to_numpy().astype(np.int64)
            step_ms = 48 * 3_600_000
            # Pick last `steps` non-overlapping 48h timestamps
            grid = []
            cur = int(all_ts[-1])
            for _ in range(max(2, min(steps, 30))):
                idx = int(np.searchsorted(all_ts, cur, side="right") - 1)
                if idx < 0:
                    break
                grid.append(int(all_ts[idx]))
                cur = int(all_ts[idx]) - step_ms
            grid.reverse()

            # Preserve current config across clean replay reset
            prev_acc = self.registry.ensure_paper_account()
            acc = self.registry.reset_paper_account(initial_capital_usd=10000.0)
            for k in ("notional_usd", "max_positions", "max_dd_kill_pct", "exec_profile", "enabled_strategies", "latency_ms", "order_mode"):
                acc[k] = prev_acc.get(k, acc.get(k))
            self.registry.save_paper_account(acc)

            sub = df.filter(pl.col("timestamp").is_in(grid)).sort(["timestamp", "symbol"])
            for step_idx, t_ms in enumerate(grid):
                t_df = sub.filter(pl.col("timestamp") == t_ms)
                live_snap: dict[str, dict[str, float]] = {}
                raw_factors: dict[str, dict[str, Any]] = {}
                for r in t_df.iter_rows(named=True):
                    sym = r["symbol"]
                    live_snap[sym] = {
                        "mark_price": float(r["close"]),
                        "index_price": float(r["close"]),
                        "funding_rate_bps": round(float(r.get("funding_rate_bps") or 0.0), 4),
                        "perp_prem_bps": round(float(r.get("perp_prem_bps") or 0.0), 3),
                        "chg_24h_pct": round(float(r.get("ret_24h_bps") or 0.0) / 100.0, 2),
                        "vol_24h_usd": round(float(r.get("quote_vol") or 0.0) * 96.0, 0),
                    }
                    raw_factors[sym] = {
                        "ret_24h_bps": float(r.get("ret_24h_bps") or 0.0),
                        "ret_72h_bps": float(r.get("ret_72h_bps") or 0.0),
                        "rv_72h_bps": float(r.get("rv_72h_bps") or 200.0),
                        "vol_adj_mom_72h": float(r.get("vol_adj_mom_72h") or 0.0),
                        "regime": str(r.get("regime") or "NORMAL"),
                        "event_decay_score": round(float(r.get("event_decay_score") or 0.0), 3),
                    }
                acc = self.registry.ensure_paper_account()
                # 6 settlements per 48h after initial open
                n_fund = 6 if step_idx > 0 else 0
                self._execute_rebalance_step_locked(
                    acc, syms, live_snap, raw_factors,
                    feed_source="HISTORICAL_48H_REPLAY",
                    factor_source="HISTORICAL_15M_CAUSAL",
                    now_ms=t_ms,
                    sample_mode="REPLAY_VERIFY",
                    force_funding_settlements=n_fund,
                    use_live_l2=False,
                    seed_base=seed + step_idx * 1000,
                )
            return self.get_state()

    def _close_position_l2_locked(
        self,
        acc: dict[str, Any],
        pos: dict[str, Any],
        mark_price: float,
        now_ms: int,
        now_utc: str,
        reason: str,
        prof: Any,
        latency_ms: int,
        order_mode: str,
        sample_mode: str,
        use_live_l2: bool = True,
        seed: int | None = None,
    ) -> None:
        close_side = "SELL" if pos["direction"] == "LONG" else "BUY"
        est_notional = abs(pos["qty"] * mark_price)
        l2_bk = None if use_live_l2 else build_synthetic_fallback_book(pos["symbol"], ref_price=mark_price, ts_ms=now_ms)
        fill = simulate_l2_execution(
            symbol=pos["symbol"],
            side=close_side,
            notional_usd=est_notional,
            signal_price=mark_price,
            order_mode=order_mode,
            latency_ms=latency_ms,
            taker_fee_bps=prof.sl_taker_fee_bps,
            maker_fee_bps=prof.tp_maker_fee_bps,
            live_book=l2_bk,
            measure_real_latency=False,
            seed=seed,
        )

        sign = 1.0 if pos["direction"] == "LONG" else -1.0
        gross_pnl = sign * (fill.fill_price - pos["entry_price"]) * pos["qty"]
        net_pnl = round(gross_pnl - fill.fee_usd, 4)

        acc["cash_usd"] = round(acc["cash_usd"] + net_pnl, 4)
        acc["realized_pnl_usd"] = round(acc["realized_pnl_usd"] + net_pnl, 4)
        acc["total_fees_usd"] = round(acc["total_fees_usd"] + fill.fee_usd, 4)

        pos["mark_price"] = round(mark_price, 6)
        pos["exit_price"] = fill.fill_price
        pos["closed_at_ms"] = now_ms
        pos["realized_pnl_usd"] = round(net_pnl + float(pos.get("funding_accrued_usd", 0.0)), 4)
        pos["unrealized_pnl_usd"] = 0.0
        pos["status"] = "CLOSED"
        pos["exit_reason"] = reason
        self.registry.upsert_paper_position(pos)

        self.registry.insert_paper_order(
            {
                "order_id": f"ORD_{uuid.uuid4().hex[:8]}",
                "timestamp_ms": now_ms,
                "timestamp_utc": now_utc,
                "symbol": pos["symbol"],
                "strategy_name": pos["strategy_name"],
                "action": "KILL_SWITCH" if reason == "KILL_SWITCH" else "CLOSE",
                "direction": pos["direction"],
                "order_type": fill.order_type,
                "price": fill.fill_price,
                "notional_usd": round(est_notional, 2),
                "fee_usd": fill.fee_usd,
                "slippage_bps": fill.impl_shortfall_bps,
                "realized_pnl_usd": net_pnl,
                "reason": f"{reason} · {fill.book_source}",
                "signal_price": fill.signal_price,
                "mid_price": fill.mid_price,
                "spread_bps": fill.spread_bps,
                "impact_bps": fill.impact_bps,
                "impl_shortfall_bps": fill.impl_shortfall_bps,
                "levels_consumed": fill.levels_consumed,
                "maker_filled": fill.maker_filled,
                "latency_ms": fill.latency_ms,
                "book_source": fill.book_source,
                "sample_mode": sample_mode,
            }
        )

    def manual_close(self, position_id: str) -> dict[str, Any]:
        with self._lock:
            acc = self.registry.ensure_paper_account()
            open_pos = self.registry.list_paper_positions(status="OPEN")
            pos = next((p for p in open_pos if p["position_id"] == position_id), None)
            if not pos:
                raise KeyError(f"Open position {position_id} not found")
            prof = EXEC_PROFILES.get(acc["exec_profile"], EXEC_PROFILES["hybrid_taker_maker_7bps"])
            now_ms = int(time.time() * 1000)
            self._close_position_l2_locked(
                acc, pos, float(pos["mark_price"]), now_ms, _utc_iso(now_ms), "MANUAL_CLOSE",
                prof, int(acc.get("latency_ms") or 250), "L2_TAKER_SWEEP", str(acc.get("sample_mode") or "LIVE_FORWARD"),
                use_live_l2=True,
            )
            rem = self.registry.list_paper_positions(status="OPEN")
            acc["unrealized_pnl_usd"] = round(sum(float(p["unrealized_pnl_usd"]) for p in rem), 2)
            acc["equity_usd"] = round(acc["cash_usd"] + acc["unrealized_pnl_usd"], 2)
            self.registry.save_paper_account(acc)
        return self.get_state()

    def update_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            acc = self.registry.ensure_paper_account()
            for key in (
                "notional_usd", "max_positions", "max_dd_kill_pct", "daily_loss_limit_pct",
                "exec_profile", "enabled_strategies", "latency_ms", "order_mode",
            ):
                if key in cfg and cfg[key] is not None:
                    acc[key] = cfg[key]
            self.registry.save_paper_account(acc)
        return self.get_state()

    def reset(self, initial_capital_usd: float = 10000.0) -> dict[str, Any]:
        with self._lock:
            self._stop_evt.set()
            self.registry.reset_paper_account(initial_capital_usd=initial_capital_usd)
        return self.get_state()

    def get_execution_audit(self) -> dict[str, Any]:
        """Compute L2 execution quality, slippage variance, Maker fill rate & strategy decay diagnostics."""
        acc = self.registry.ensure_paper_account()
        orders = self.registry.list_paper_orders(limit=500)
        closed = self.registry.list_paper_positions(status="CLOSED")

        trade_orders = [o for o in orders if o["action"] in ("OPEN", "CLOSE", "KILL_SWITCH")]
        funding_orders = [o for o in orders if o["action"] == "FUNDING_8H"]

        avg_spread = round(float(np.mean([float(o.get("spread_bps") or 0.0) for o in trade_orders])), 3) if trade_orders else 0.0
        avg_impact = round(float(np.mean([float(o.get("impact_bps") or 0.0) for o in trade_orders])), 3) if trade_orders else 0.0
        avg_sf = round(float(np.mean([float(o.get("impl_shortfall_bps") or 0.0) for o in trade_orders])), 3) if trade_orders else 0.0
        avg_lvls = round(float(np.mean([float(o.get("levels_consumed") or 1) for o in trade_orders])), 2) if trade_orders else 0.0
        maker_rate = round(float(np.mean([1.0 if o.get("maker_filled") else 0.0 for o in trade_orders])) * 100.0, 1) if trade_orders else 0.0
        live_book_orders = sum(1 for o in trade_orders if o.get("book_source") == "BINANCE_L2_LIVE")

        closed_bps = [
            (float(p["realized_pnl_usd"]) / max(float(p["notional_usd"]), 1e-9)) * 10000.0
            for p in closed
            if float(p.get("notional_usd") or 0.0) > 0
        ]
        realized_avg_bps = round(float(np.mean(closed_bps)), 2) if closed_bps else 0.0
        realized_wr = round(float(np.mean([1.0 if x > 0 else 0.0 for x in closed_bps])) * 100.0, 1) if closed_bps else 0.0

        # Pull backtest expected benchmark from latest experiment (`PORTFOLIO_XS_ENSEMBLE`)
        bt_expected_bps = 33.01
        exp = self.registry.get_latest_experiment()
        if exp:
            strats = self.registry.list_strategies(exp["experiment_id"], acc.get("exec_profile", "hybrid_taker_maker_7bps"))
            ens = next((s for s in strats if s["name"] == "PORTFOLIO_XS_ENSEMBLE"), None)
            if ens:
                bt_expected_bps = float(ens["oos_avg_net_bps"])

        assumed_oneway_slip = 1.0
        n_closed = len(closed_bps)
        target_samples = 30
        if n_closed < 10:
            decay_status = "COLLECTING_SAMPLES"
            decay_note = f"当前已平仓样本 {n_closed}/{target_samples} 笔（不足统计检验下限），请持续收集真实盘口样本。"
        elif avg_sf > assumed_oneway_slip * 2.5:
            decay_status = "COST_DRIFT_WARN"
            decay_note = f"实测盘口冲击滑点 ({avg_sf:+.2f}bp) 显著高于回测假设 ({assumed_oneway_slip:.1f}bp)，建议调小单笔名义或提高 Maker 挂单占比。"
        elif realized_avg_bps < -15.0:
            decay_status = "DECAY_ALERT"
            decay_note = f"前向实测单腿均净 ({realized_avg_bps:+.2f}bp) 显著低于回测预期 ({bt_expected_bps:+.2f}bp)，触发策略衰减告警！"
        else:
            decay_status = "HEALTHY"
            decay_note = f"执行滑点 ({avg_sf:+.2f}bp) 与前向收益 ({realized_avg_bps:+.2f}bp) 处于预期区间。"

        return {
            "sample_mode": acc.get("sample_mode", "LIVE_FORWARD"),
            "order_mode": acc.get("order_mode", "HYBRID_MAKER_FALLBACK"),
            "latency_ms": int(acc.get("latency_ms") or 250),
            "trade_orders_count": len(trade_orders),
            "funding_settlements_count": len(funding_orders),
            "live_l2_orders_count": live_book_orders,
            "closed_samples_count": n_closed,
            "target_samples": target_samples,
            "avg_spread_bps": avg_spread,
            "avg_impact_bps": avg_impact,
            "avg_impl_shortfall_bps": avg_sf,
            "assumed_slippage_bps": assumed_oneway_slip,
            "avg_levels_consumed": avg_lvls,
            "maker_fill_rate_pct": maker_rate,
            "total_funding_usd": round(float(acc.get("total_funding_usd") or 0.0), 4),
            "total_fees_usd": round(float(acc.get("total_fees_usd") or 0.0), 4),
            "backtest_expected_avg_net_bps": round(bt_expected_bps, 2),
            "realized_closed_avg_bps": realized_avg_bps,
            "realized_win_rate_pct": realized_wr,
            "decay_status": decay_status,
            "decay_note": decay_note,
        }

    def probe_l2_liquidity(self, notional_usd: float = 2000.0, latency_ms: int = 250) -> dict[str, Any]:
        _, snap = fetch_public_live_snapshot(TOP15_SYMBOLS)
        refs = {s: float(q["mark_price"]) for s, q in snap.items()}
        return probe_15coin_l2_liquidity(TOP15_SYMBOLS, ref_prices=refs, notional_usd=notional_usd, latency_ms=latency_ms)

    def get_state(self) -> dict[str, Any]:
        acc = self.registry.ensure_paper_account()
        return {
            "account": acc,
            "open_positions": self.registry.list_paper_positions(status="OPEN"),
            "closed_positions": self.registry.list_paper_positions(status="CLOSED")[:50],
            "orders": self.registry.list_paper_orders(limit=120),
            "snapshots": self.registry.list_paper_snapshots(limit=300),
            "audit": self.get_execution_audit(),
        }
