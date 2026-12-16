from __future__ import annotations

import concurrent.futures
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import requests

from engine.data_hub.downloader import TOP15_SYMBOLS

# Conservative liquidity tiers used ONLY when live Binance L2 API is unreachable (offline/sandbox fallback).
# Every fallback fill is explicitly tagged `book_source="SYNTHETIC_FALLBACK_BOOK"` so it is never confused with live L2.
_TIER_PROFILES: dict[str, tuple[float, float, float]] = {
    # (half_spread_bps, top_level_usd, step_bps)
    "BTCUSDT": (0.4, 120_000.0, 0.5),
    "ETHUSDT": (0.6, 85_000.0, 0.7),
    "SOLUSDT": (1.0, 45_000.0, 1.0),
    "BNBUSDT": (1.0, 40_000.0, 1.0),
    "XRPUSDT": (1.2, 35_000.0, 1.2),
    "DOGEUSDT": (1.3, 30_000.0, 1.3),
    "ADAUSDT": (1.5, 22_000.0, 1.5),
    "AVAXUSDT": (1.6, 20_000.0, 1.6),
    "LINKUSDT": (1.6, 20_000.0, 1.6),
    "SUIUSDT": (1.8, 18_000.0, 1.8),
    "TONUSDT": (2.0, 15_000.0, 2.0),
    "DOTUSDT": (1.8, 16_000.0, 1.8),
    "LTCUSDT": (1.6, 18_000.0, 1.6),
    "UNIUSDT": (1.8, 16_000.0, 1.8),
    "NEARUSDT": (2.0, 14_000.0, 2.0),
}


@dataclass
class L2BookSnapshot:
    symbol: str
    timestamp_ms: int
    bids: list[tuple[float, float]]  # [(price, qty), ...] descending
    asks: list[tuple[float, float]]  # [(price, qty), ...] ascending
    book_source: str  # BINANCE_L2_LIVE | SYNTHETIC_FALLBACK_BOOK

    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def mid_price(self) -> float:
        if self.best_bid > 0 and self.best_ask > 0:
            return 0.5 * (self.best_bid + self.best_ask)
        return self.best_ask or self.best_bid

    @property
    def spread_bps(self) -> float:
        m = self.mid_price
        if m <= 0:
            return 0.0
        return (self.best_ask - self.best_bid) / m * 10000.0

    def top_depth_usd(self, levels: int = 5) -> tuple[float, float]:
        bid_usd = sum(p * q for p, q in self.bids[:levels])
        ask_usd = sum(p * q for p, q in self.asks[:levels])
        return round(bid_usd, 2), round(ask_usd, 2)


@dataclass
class L2FillResult:
    symbol: str
    direction: str          # LONG (buy asks) | SHORT (sell bids)
    order_mode: str         # L2_TAKER_SWEEP | HYBRID_MAKER_FALLBACK
    order_type: str         # L2_TAKER_SWEEP | L2_MAKER_PASSIVE | L2_MAKER_TIMEOUT_TAKER
    book_source: str        # BINANCE_L2_LIVE | SYNTHETIC_FALLBACK_BOOK
    signal_price: float
    mid_price: float
    fill_price: float
    notional_usd: float
    qty: float
    spread_bps: float
    impact_bps: float       # L2 sweep cost relative to mid_price
    latency_drift_bps: float
    impl_shortfall_bps: float  # total signed adverse deviation vs signal_price
    fee_bps: float
    fee_usd: float
    levels_consumed: int
    maker_filled: bool
    latency_ms: int
    top5_depth_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_synthetic_fallback_book(symbol: str, ref_price: float, ts_ms: int | None = None, volatility_mult: float = 1.0) -> L2BookSnapshot:
    """Build a conservative 20-level synthetic L2 book when live Binance depth API is unreachable."""
    now_ms = ts_ms or int(time.time() * 1000)
    half_sp, top_usd, step_bp = _TIER_PROFILES.get(symbol, (2.0, 15_000.0, 2.0))
    half_sp *= max(volatility_mult, 0.8)
    step_bp *= max(volatility_mult, 0.8)
    ref = max(float(ref_price), 1e-6)

    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for lvl in range(20):
        off_bp = half_sp + lvl * step_bp
        bp = ref * (1.0 - off_bp / 10000.0)
        ap = ref * (1.0 + off_bp / 10000.0)
        # Depth grows slightly deeper into the book
        lvl_usd = top_usd * (1.0 + 0.35 * lvl)
        bids.append((round(bp, 8), lvl_usd / max(bp, 1e-9)))
        asks.append((round(ap, 8), lvl_usd / max(ap, 1e-9)))
    return L2BookSnapshot(
        symbol=symbol,
        timestamp_ms=now_ms,
        bids=bids,
        asks=asks,
        book_source="SYNTHETIC_FALLBACK_BOOK",
    )


def fetch_binance_l2_depth(
    symbol: str,
    ref_price: float = 0.0,
    limit: int = 20,
    timeout: float = 3.5,
) -> L2BookSnapshot:
    """Fetch real Binance USD-M Futures Top-20 L2 order book (100% free public endpoint, no API key)."""
    now_ms = int(time.time() * 1000)
    try:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/depth",
            params={"symbol": symbol, "limit": limit},
            timeout=timeout,
        )
        if r.status_code == 200:
            data = r.json()
            raw_bids = data.get("bids") or []
            raw_asks = data.get("asks") or []
            if raw_bids and raw_asks:
                bids = [(float(p), float(q)) for p, q in raw_bids if float(q) > 0]
                asks = [(float(p), float(q)) for p, q in raw_asks if float(q) > 0]
                bids.sort(key=lambda x: -x[0])
                asks.sort(key=lambda x: x[0])
                return L2BookSnapshot(
                    symbol=symbol,
                    timestamp_ms=int(data.get("T") or now_ms),
                    bids=bids,
                    asks=asks,
                    book_source="BINANCE_L2_LIVE",
                )
    except Exception:
        pass
    return build_synthetic_fallback_book(symbol, ref_price=max(ref_price, 1.0), ts_ms=now_ms)


def sweep_l2_book(
    book: L2BookSnapshot,
    side: str,  # "BUY" (walks asks) | "SELL" (walks bids)
    notional_usd: float,
) -> tuple[float, float, int, float]:
    """Walk real L2 order book levels until `notional_usd` is filled.

    Returns: `(vwap_price, qty_filled, levels_consumed, impact_vs_mid_bps)`.
    """
    levels = book.asks if side == "BUY" else book.bids
    if not levels or notional_usd <= 0:
        m = book.mid_price
        return m, (notional_usd / m if m > 0 else 0.0), 0, 0.0

    rem_usd = float(notional_usd)
    tot_qty = 0.0
    tot_usd = 0.0
    consumed = 0

    for price, qty in levels:
        if rem_usd <= 1e-9:
            break
        lvl_usd = price * qty
        take_usd = min(rem_usd, lvl_usd)
        take_qty = take_usd / max(price, 1e-9)
        tot_usd += take_usd
        tot_qty += take_qty
        rem_usd -= take_usd
        consumed += 1

    # If order exceeds entire Top-20 book depth, penalize residual conservatively at worst level +/- 15 bps
    if rem_usd > 1e-6:
        worst_p = levels[-1][0]
        pen_p = worst_p * (1.0015 if side == "BUY" else 0.9985)
        tot_usd += rem_usd
        tot_qty += rem_usd / max(pen_p, 1e-9)
        consumed = len(levels) + 1

    vwap = tot_usd / max(tot_qty, 1e-12)
    mid = book.mid_price
    sign = 1.0 if side == "BUY" else -1.0
    impact_bps = sign * (vwap - mid) / max(mid, 1e-9) * 10000.0
    return vwap, tot_qty, consumed, max(impact_bps, 0.0)


def simulate_l2_execution(
    symbol: str,
    side: str,  # "BUY" | "SELL"
    notional_usd: float,
    signal_price: float,
    order_mode: str = "HYBRID_MAKER_FALLBACK",  # L2_TAKER_SWEEP | HYBRID_MAKER_FALLBACK
    latency_ms: int = 250,
    taker_fee_bps: float = 5.0,
    maker_fee_bps: float = 2.0,
    live_book: L2BookSnapshot | None = None,
    measure_real_latency: bool = False,
    seed: int | None = None,
) -> L2FillResult:
    """Realistic L2 Order Book Execution Simulator (with latency drift & Maker-to-Taker fallback).

    - Never assumes passive Maker orders fill with 100% certainty!
    - In `BINANCE_L2_LIVE` mode with `measure_real_latency=True`: sleeps `latency_ms`, fetches a second real
      post-latency L2 snapshot, and checks whether passive Maker quote was crossed or must fall back to Taker sweep.
    - In fast/fallback mode: applies a conservative latency adverse-drift model proportional to `sqrt(latency_ms)`
      and a spread/depth-aware Maker fill probability (so thin books or large orders realistically trigger Taker fallback).
    """
    book0 = live_book or fetch_binance_l2_depth(symbol, ref_price=signal_price)
    book_exec = book0
    measured_drift_bps = 0.0

    # Real post-latency second snapshot when live & requested
    if measure_real_latency and book0.book_source == "BINANCE_L2_LIVE" and latency_ms > 0:
        time.sleep(min(latency_ms, 1500) / 1000.0)
        book_exec = fetch_binance_l2_depth(symbol, ref_price=signal_price)
        sign = 1.0 if side == "BUY" else -1.0
        measured_drift_bps = sign * (book_exec.mid_price - book0.mid_price) / max(book0.mid_price, 1e-9) * 10000.0
    elif latency_ms > 0:
        # Conservative deterministic latency adverse-drift proxy: ~0.35 bps at 250ms, ~0.70 bps at 1000ms
        measured_drift_bps = round(0.35 * np.sqrt(latency_ms / 250.0), 3)

    bid5, ask5 = book_exec.top_depth_usd(5)
    relevant_depth5 = ask5 if side == "BUY" else bid5
    mid = book_exec.mid_price
    spread_bps = book_exec.spread_bps
    sign = 1.0 if side == "BUY" else -1.0
    sig_p = signal_price if signal_price > 0 else mid

    # Evaluate Maker passive fill vs Taker fallback
    maker_filled = False
    if order_mode == "HYBRID_MAKER_FALLBACK":
        # Queue/size realism: small orders vs top-1 depth have higher passive fill chance, never 100%
        top1_usd = (book_exec.bids[0][0] * book_exec.bids[0][1]) if side == "BUY" else (book_exec.asks[0][0] * book_exec.asks[0][1])
        size_ratio = notional_usd / max(top1_usd, 1.0)
        # If real post-latency book crossed our initial passive quote -> genuine live passive fill!
        if measure_real_latency and book0.book_source == "BINANCE_L2_LIVE":
            limit_p = book0.best_bid if side == "BUY" else book0.best_ask
            crossed = (book_exec.best_ask <= limit_p) if side == "BUY" else (book_exec.best_bid >= limit_p)
            maker_filled = bool(crossed and size_ratio <= 0.5)
        else:
            # Conservative calibrated passive fill probability: ~68% for small orders on deep books, drops sharply with size & latency
            p_fill = float(np.clip(0.72 - 0.35 * min(size_ratio, 1.5) - 0.08 * (latency_ms / 1000.0), 0.15, 0.78))
            rng = np.random.default_rng(seed if seed is not None else int(time.time_ns() % (2**31 - 1)))
            maker_filled = bool(rng.random() < p_fill)

    if maker_filled:
        # Passive fill at best bid (BUY) / best ask (SELL) — saves half-spread, pays maker fee
        fill_p = book_exec.best_bid if side == "BUY" else book_exec.best_ask
        qty = notional_usd / max(fill_p, 1e-9)
        fee_bps = maker_fee_bps
        impact_bps = sign * (fill_p - mid) / max(mid, 1e-9) * 10000.0  # negative = earned half-spread!
        levels_consumed = 1
        order_type = "L2_MAKER_PASSIVE"
        impl_sf = sign * (fill_p - sig_p) / max(sig_p, 1e-9) * 10000.0
    else:
        # Taker sweep across real L2 book + latency drift
        vwap, qty, levels_consumed, sweep_imp = sweep_l2_book(book_exec, side, notional_usd)
        # Apply latency drift only when we didn't already measure a real post-latency book
        if not (measure_real_latency and book0.book_source == "BINANCE_L2_LIVE"):
            vwap = vwap * (1.0 + sign * (measured_drift_bps / 10000.0))
            qty = notional_usd / max(vwap, 1e-9)
        fill_p = vwap
        fee_bps = taker_fee_bps
        impact_bps = sweep_imp
        order_type = "L2_MAKER_TIMEOUT_TAKER" if order_mode == "HYBRID_MAKER_FALLBACK" else "L2_TAKER_SWEEP"
        impl_sf = sign * (fill_p - sig_p) / max(sig_p, 1e-9) * 10000.0

    fee_usd = round(notional_usd * (fee_bps / 10000.0), 4)
    return L2FillResult(
        symbol=symbol,
        direction="LONG" if side == "BUY" else "SHORT",
        order_mode=order_mode,
        order_type=order_type,
        book_source=book_exec.book_source,
        signal_price=round(sig_p, 6),
        mid_price=round(mid, 6),
        fill_price=round(fill_p, 6),
        notional_usd=round(notional_usd, 2),
        qty=float(qty),
        spread_bps=round(spread_bps, 3),
        impact_bps=round(impact_bps, 3),
        latency_drift_bps=round(measured_drift_bps, 3),
        impl_shortfall_bps=round(impl_sf, 3),
        fee_bps=round(fee_bps, 3),
        fee_usd=fee_usd,
        levels_consumed=int(levels_consumed),
        maker_filled=maker_filled,
        latency_ms=int(latency_ms),
        top5_depth_usd=round(relevant_depth5, 2),
    )


def probe_15coin_l2_liquidity(
    symbols: list[str] | None = None,
    ref_prices: dict[str, float] | None = None,
    notional_usd: float = 2000.0,
    latency_ms: int = 250,
) -> dict[str, Any]:
    """Probe Top-15 perpetuals' L2 order book spread, Top-5/Top-20 depth, and real sweep slippage at `notional_usd`."""
    syms = symbols or TOP15_SYMBOLS
    refs = ref_prices or {}

    def _one(sym: str) -> dict[str, Any]:
        bk = fetch_binance_l2_depth(sym, ref_price=refs.get(sym, 100.0), limit=20, timeout=3.0)
        b5, a5 = bk.top_depth_usd(5)
        b20, a20 = bk.top_depth_usd(20)
        vwap_b, _, lvls_b, imp_b = sweep_l2_book(bk, "BUY", notional_usd)
        vwap_s, _, lvls_s, imp_s = sweep_l2_book(bk, "SELL", notional_usd)
        lat_drift = round(0.35 * np.sqrt(max(latency_ms, 0) / 250.0), 3)
        avg_imp = round(0.5 * (imp_b + imp_s), 3)
        rt_taker_bps = round(2.0 * (5.0 + avg_imp + lat_drift), 2)
        rt_hybrid_bps = round((5.0 + avg_imp + lat_drift) + (2.0 + 0.35 * avg_imp), 2)
        return {
            "symbol": sym,
            "book_source": bk.book_source,
            "mid_price": round(bk.mid_price, 6),
            "spread_bps": round(bk.spread_bps, 3),
            "top5_depth_usd": round(0.5 * (b5 + a5), 0),
            "top20_depth_usd": round(0.5 * (b20 + a20), 0),
            "buy_impact_bps": round(imp_b, 3),
            "sell_impact_bps": round(imp_s, 3),
            "avg_impact_bps": avg_imp,
            "levels_consumed": max(lvls_b, lvls_s),
            "latency_drift_bps": lat_drift,
            "est_rt_taker_bps": rt_taker_bps,
            "est_rt_hybrid_bps": rt_hybrid_bps,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_one, syms))
    rows.sort(key=lambda r: r["avg_impact_bps"])
    live_cnt = sum(1 for r in rows if r["book_source"] == "BINANCE_L2_LIVE")
    return {
        "notional_usd": notional_usd,
        "latency_ms": latency_ms,
        "live_books_count": live_cnt,
        "total_symbols": len(rows),
        "avg_spread_bps": round(float(np.mean([r["spread_bps"] for r in rows])), 3) if rows else 0.0,
        "avg_impact_bps": round(float(np.mean([r["avg_impact_bps"] for r in rows])), 3) if rows else 0.0,
        "rows": rows,
    }
