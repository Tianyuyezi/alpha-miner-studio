from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import threading
import time
import uuid
from typing import Any

import joblib
import numpy as np
import polars as pl
import requests

from engine.hft.auto_evolver import (
    ALL_30_FEATURES,
    BASE_1M_FEATURES,
    EVOLVER_CHAMPION_PATH,
    EVOLVER_DIR,
    EXIT_PROFILES,
    run_60d_auto_evolution_experiment,
)
from engine.hft.hft_engine import BANNED_LEAKY_COLS
from engine.hft.live_data_sync import (
    fetch_mexc_live_tickers,
    get_active_1m_training_parquet,
)
from engine.hft.strategy_vault import (
    ensure_vault_seeded,
    get_active_vault_strategy,
)

HFT_LIVE_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
LIVE_PAPER_STATE_PATH = EVOLVER_DIR / "live_hft_paper.json"

_LIVE_BUNDLE_LOCK = threading.Lock()
_LIVE_BUNDLE_CACHE: dict[str, Any] = {"fetched_at": 0.0, "data": None}
_PAPER_LOCK = threading.Lock()


def _utc_str(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def _utc_iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.zeros_like(arr, dtype=np.float64)
    out[w - 1 :] = cs[w:] - cs[:-w]
    for i in range(min(w - 1, len(arr))):
        out[i] = cs[i + 1]
    return out


def _rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    s1 = _rolling_sum(arr, w)
    s2 = _rolling_sum(arr * arr, w)
    cnt = np.minimum(np.arange(1, len(arr) + 1, dtype=np.float64), float(w))
    mean = s1 / cnt
    var = np.maximum(s2 / cnt - mean * mean, 0.0)
    return np.sqrt(var)


def _rolling_z(arr: np.ndarray, w: int) -> np.ndarray:
    s1 = _rolling_sum(arr, w)
    cnt = np.minimum(np.arange(1, len(arr) + 1, dtype=np.float64), float(w))
    mean = s1 / cnt
    std = _rolling_std(arr, w)
    return np.clip((arr - mean) / np.maximum(std, 1e-6), -6.0, 6.0)


def _rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    return pl.Series("v", arr).rolling_max(window_size=w, min_samples=1).to_numpy().astype(np.float64)


def _rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pl.Series("v", arr).rolling_min(window_size=w, min_samples=1).to_numpy().astype(np.float64)


def _compute_30_features_from_1m_bars(
    sym_bars: dict[str, dict[str, np.ndarray]],
    cb_btc_map: dict[int, float] | None = None,
) -> dict[str, dict[str, Any]]:
    ret60_map: dict[str, np.ndarray] = {}
    ts_common_len = min(len(v["ts"]) for v in sym_bars.values())
    for sym, d in sym_bars.items():
        cl = d["close"][-ts_common_len:]
        ret60 = np.zeros(ts_common_len, dtype=np.float64)
        ret60[60:] = (cl[60:] / np.maximum(cl[:-60], 1e-9) - 1.0) * 10000.0
        ret60_map[sym] = ret60
    mkt_avg_60m = np.mean(np.vstack(list(ret60_map.values())), axis=0)

    out: dict[str, dict[str, Any]] = {}
    for sym, raw in sym_bars.items():
        n = ts_common_len
        ts = raw["ts"][-n:]
        op = raw["open"][-n:]
        hi = raw["high"][-n:]
        lo = raw["low"][-n:]
        cl = raw["close"][-n:]
        qvol = raw["quote_vol"][-n:]
        tb_qvol = raw["taker_buy_quote_vol"][-n:]
        prem_bps = raw["prem_bps"][-n:]

        ret1 = np.zeros(n, dtype=np.float64)
        ret1[1:] = (cl[1:] / np.maximum(cl[:-1], 1e-9) - 1.0) * 10000.0
        ret5 = np.zeros(n, dtype=np.float64)
        ret5[5:] = (cl[5:] / np.maximum(cl[:-5], 1e-9) - 1.0) * 10000.0
        ret15 = np.zeros(n, dtype=np.float64)
        ret15[15:] = (cl[15:] / np.maximum(cl[:-15], 1e-9) - 1.0) * 10000.0
        ret60 = ret60_map[sym]
        ret240 = np.zeros(n, dtype=np.float64)
        if n > 240:
            ret240[240:] = (cl[240:] / np.maximum(cl[:-240], 1e-9) - 1.0) * 10000.0

        rv15 = _rolling_std(ret1, 15) * np.sqrt(15.0)
        rv60 = _rolling_std(ret1, 60) * np.sqrt(60.0)
        rv24h = _rolling_std(ret1, min(1440, max(120, n - 1))) * np.sqrt(60.0)
        vol_exp_15m_24h = np.clip((rv15 * 2.0) / np.maximum(rv24h, 5.0), 0.1, 8.0)

        rv_min = _rolling_min(rv60, min(1440, n))
        rv_max = _rolling_max(rv60, min(1440, n))
        rv_rank_7d = np.clip((rv60 - rv_min) / np.maximum(rv_max - rv_min, 1e-6), 0.0, 1.0)

        abs_r1 = np.abs(ret1)
        er_15m = np.clip(np.abs(ret15) / np.maximum(_rolling_sum(abs_r1, 15), 1e-6), 0.0, 1.0)
        er_60m = np.clip(np.abs(ret60) / np.maximum(_rolling_sum(abs_r1, 60), 1e-6), 0.0, 1.0)

        net_buy = 2.0 * tb_qvol - qvol
        imb_5m = np.clip(_rolling_sum(net_buy, 5) / np.maximum(_rolling_sum(qvol, 5), 1.0), -1.0, 1.0)
        imb_15m = np.clip(_rolling_sum(net_buy, 15) / np.maximum(_rolling_sum(qvol, 15), 1.0), -1.0, 1.0)
        imb_60m = np.clip(_rolling_sum(net_buy, 60) / np.maximum(_rolling_sum(qvol, 60), 1.0), -1.0, 1.0)

        ret15_vn = np.clip(ret15 / np.maximum(rv15, 5.0), -8.0, 8.0)
        ret60_vn = np.clip(ret60 / np.maximum(rv60, 10.0), -8.0, 8.0)
        ret4h_vn = np.clip(ret240 / np.maximum(rv60 * 2.0, 15.0), -8.0, 8.0)

        cvd_div_15m = np.clip(_rolling_z(imb_15m, 120) - ret15_vn, -8.0, 8.0)
        cvd_div_60m = np.clip(_rolling_z(imb_60m, 240) - ret60_vn, -8.0, 8.0)
        perp_prem_z = _rolling_z(prem_bps, min(1440, max(120, n - 1)))

        cb_prem_bps = np.zeros(n, dtype=np.float64)
        if cb_btc_map:
            btc_cl = sym_bars["BTCUSDT"]["close"][-n:]
            btc_ts = sym_bars["BTCUSDT"]["ts"][-n:]
            last_cb = 0.0
            for idx_i in range(n):
                sec = int(btc_ts[idx_i] // 1000)
                if sec in cb_btc_map:
                    last_cb = cb_btc_map[sec]
                if last_cb > 0.0 and btc_cl[idx_i] > 0.0:
                    cb_prem_bps[idx_i] = (last_cb - btc_cl[idx_i]) / btc_cl[idx_i] * 10000.0
        cb_prem_z = _rolling_z(cb_prem_bps, min(720, max(60, n - 1))) if np.any(cb_prem_bps != 0.0) else np.zeros(n, dtype=np.float64)

        rel_ret_60m = ret60 - mkt_avg_60m
        hi24 = _rolling_max(hi, min(1440, n))
        lo24 = _rolling_min(lo, min(1440, n))
        dist_hi = np.clip(((cl - hi24) / np.maximum(cl, 1e-9) * 10000.0) / np.maximum(rv60, 10.0), -10.0, 0.0)
        dist_lo = np.clip(((cl - lo24) / np.maximum(cl, 1e-9) * 10000.0) / np.maximum(rv60, 10.0), 0.0, 10.0)

        b_map = {
            "ret_5m_bps": ret5, "ret_15m_vol_norm": ret15_vn, "ret_60m_vol_norm": ret60_vn, "ret_4h_vol_norm": ret4h_vn,
            "rv_15m_bps": rv15, "rv_60m_bps": rv60, "vol_exp_15m_24h": vol_exp_15m_24h, "rv_rank_7d": rv_rank_7d,
            "er_15m": er_15m, "er_60m": er_60m, "imbalance_5m": imb_5m, "imbalance_15m": imb_15m,
            "cvd_div_15m": cvd_div_15m, "cvd_div_60m": cvd_div_60m, "perp_premium_z_24h": perp_prem_z,
            "cb_prem_z_24h": cb_prem_z, "mkt_avg_ret_60m_bps": mkt_avg_60m, "rel_ret_60m_bps": rel_ret_60m,
            "dist_hi_24h_norm": dist_hi, "dist_lo_24h_norm": dist_lo,
        }
        eng = [
            b_map["ret_15m_vol_norm"] - 0.5 * b_map["ret_60m_vol_norm"],
            b_map["imbalance_5m"] * b_map["vol_exp_15m_24h"],
            b_map["cvd_div_60m"] * (1.0 - np.clip(b_map["er_60m"], 0.0, 1.0)),
            b_map["cb_prem_z_24h"] - b_map["perp_premium_z_24h"],
            b_map["vol_exp_15m_24h"] * b_map["er_15m"] * np.sign(b_map["ret_5m_bps"]),
            b_map["rel_ret_60m_bps"] - 0.5 * b_map["mkt_avg_ret_60m_bps"],
            b_map["dist_hi_24h_norm"] + b_map["dist_lo_24h_norm"],
            b_map["rv_15m_bps"] / np.maximum(b_map["rv_60m_bps"] * 0.5, 5.0),
            b_map["imbalance_5m"] * b_map["imbalance_15m"],
            b_map["perp_premium_z_24h"] * b_map["ret_60m_vol_norm"],
        ]
        X = np.column_stack(
            [np.clip(np.nan_to_num(b_map[f], nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0) for f in BASE_1M_FEATURES]
            + [np.clip(np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0) for c in eng]
        )
        wick_asym = ((np.minimum(op, cl) - lo) - (hi - np.maximum(op, cl))) / np.maximum(cl, 1e-9) * 10000.0
        out[sym] = {
            "ts": ts, "open": op, "high": hi, "low": lo, "close": cl,
            "ret_5m_bps": ret5, "rv_15m_bps": rv15, "rv_60m_bps": rv60, "er_60m": er_60m,
            "wick_asym": wick_asym, "ret_15m_bps": ret15, "imbalance_5m": imb_5m,
            "cvd_div_60m": cvd_div_60m, "perp_premium_z_24h": perp_prem_z, "cb_prem_z_24h": cb_prem_z,
            "X": X,
        }
    return out


def _fetch_one_binance_symbol(sym: str, limit: int = 1000, timeout: float = 5.0) -> tuple[str, dict[str, np.ndarray] | None]:
    try:
        r_k = requests.get(
            "https://fapi.binance.com/fapi/v1/klines",
            params={"symbol": sym, "interval": "1m", "limit": limit},
            timeout=timeout,
        )
        if r_k.status_code != 200:
            return sym, None
        rows = r_k.json()
        if not rows or len(rows) < 250:
            return sym, None
        ts = np.array([int(r[0]) for r in rows], dtype=np.int64)
        op = np.array([float(r[1]) for r in rows], dtype=np.float64)
        hi = np.array([float(r[2]) for r in rows], dtype=np.float64)
        lo = np.array([float(r[3]) for r in rows], dtype=np.float64)
        cl = np.array([float(r[4]) for r in rows], dtype=np.float64)
        qvol = np.array([float(r[7]) for r in rows], dtype=np.float64)
        tb_qvol = np.array([float(r[10]) for r in rows], dtype=np.float64)

        prem_bps = np.zeros(len(ts), dtype=np.float64)
        try:
            r_p = requests.get(
                "https://fapi.binance.com/fapi/v1/premiumIndexKlines",
                params={"symbol": sym, "interval": "1m", "limit": limit},
                timeout=timeout,
            )
            if r_p.status_code == 200:
                pmap = {int(p[0]): float(p[4]) * 10000.0 for p in r_p.json()}
                prem_bps = np.array([pmap.get(int(t), 0.0) for t in ts], dtype=np.float64)
        except Exception:
            pass

        return sym, {
            "ts": ts, "open": op, "high": hi, "low": lo, "close": cl,
            "quote_vol": qvol, "taker_buy_quote_vol": tb_qvol, "prem_bps": prem_bps,
        }
    except Exception:
        return sym, None


def _fetch_coinbase_btc_1m(timeout: float = 3.5) -> dict[int, float]:
    try:
        r = requests.get(
            "https://api.exchange.coinbase.com/products/BTC-USD/candles",
            params={"granularity": 60},
            timeout=timeout,
        )
        if r.status_code != 200:
            return {}
        return {int(row[0]): float(row[4]) for row in r.json()}
    except Exception:
        return {}


def _load_fallback_parquet_bundle(tail_bars: int = 480) -> dict[str, Any]:
    use_cols = ["timestamp", "symbol", "open", "high", "low", "close"] + BASE_1M_FEATURES
    assert BANNED_LEAKY_COLS.isdisjoint(set(use_cols))
    src = get_active_1m_training_parquet()
    df = pl.read_parquet(src, columns=use_cols).sort(["symbol", "timestamp"])
    out: dict[str, dict[str, Any]] = {}
    for sym in HFT_LIVE_SYMBOLS:
        sdf = df.filter(pl.col("symbol") == sym).tail(tail_bars)
        ts = sdf["timestamp"].to_numpy().astype(np.int64)
        op = sdf["open"].to_numpy().astype(np.float64)
        hi = sdf["high"].to_numpy().astype(np.float64)
        lo = sdf["low"].to_numpy().astype(np.float64)
        cl = sdf["close"].to_numpy().astype(np.float64)
        b_map = {
            f: np.clip(np.nan_to_num(sdf[f].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0)
            for f in BASE_1M_FEATURES
        }
        eng = [
            b_map["ret_15m_vol_norm"] - 0.5 * b_map["ret_60m_vol_norm"],
            b_map["imbalance_5m"] * b_map["vol_exp_15m_24h"],
            b_map["cvd_div_60m"] * (1.0 - np.clip(b_map["er_60m"], 0.0, 1.0)),
            b_map["cb_prem_z_24h"] - b_map["perp_premium_z_24h"],
            b_map["vol_exp_15m_24h"] * b_map["er_15m"] * np.sign(b_map["ret_5m_bps"]),
            b_map["rel_ret_60m_bps"] - 0.5 * b_map["mkt_avg_ret_60m_bps"],
            b_map["dist_hi_24h_norm"] + b_map["dist_lo_24h_norm"],
            b_map["rv_15m_bps"] / np.maximum(b_map["rv_60m_bps"] * 0.5, 5.0),
            b_map["imbalance_5m"] * b_map["imbalance_15m"],
            b_map["perp_premium_z_24h"] * b_map["ret_60m_vol_norm"],
        ]
        X = np.column_stack([b_map[f] for f in BASE_1M_FEATURES] + [np.clip(c, -5000.0, 5000.0) for c in eng])
        ret15 = np.zeros(len(cl), dtype=np.float64)
        if len(cl) > 15:
            ret15[15:] = (cl[15:] / np.maximum(cl[:-15], 1e-9) - 1.0) * 10000.0
        wick_asym = ((np.minimum(op, cl) - lo) - (hi - np.maximum(op, cl))) / np.maximum(cl, 1e-9) * 10000.0
        out[sym] = {
            "ts": ts, "open": op, "high": hi, "low": lo, "close": cl,
            "ret_5m_bps": b_map["ret_5m_bps"], "rv_15m_bps": b_map["rv_15m_bps"],
            "rv_60m_bps": b_map["rv_60m_bps"], "er_60m": b_map["er_60m"],
            "wick_asym": wick_asym, "ret_15m_bps": ret15, "imbalance_5m": b_map["imbalance_5m"],
            "cvd_div_60m": b_map["cvd_div_60m"], "perp_premium_z_24h": b_map["perp_premium_z_24h"],
            "cb_prem_z_24h": b_map["cb_prem_z_24h"], "X": X,
        }
    latest_ts = max(int(v["ts"][-1]) for v in out.values())
    return {
        "feed_source": "LOCAL_1M_PARQUET_FALLBACK",
        "is_live_exchange": False,
        "mexc_live_ok": False,
        "mexc_tickers": {},
        "feed_note": "离线回退模式（加载本地最新 1m 训练库末端）；联网运行即自动切换为币安+抹茶实时行情。",
        "latest_bar_ms": latest_ts,
        "latest_bar_utc": _utc_iso(latest_ts),
        "symbols": out,
    }


def fetch_live_1m_bundle(force_refresh: bool = False) -> dict[str, Any]:
    """Fetch live 1m Binance Futures + MEXC real-time bid1/ask1/spread + Coinbase BTC-USD candles (cached 10s)."""
    with _LIVE_BUNDLE_LOCK:
        now = time.time()
        if (not force_refresh) and _LIVE_BUNDLE_CACHE["data"] is not None and (now - _LIVE_BUNDLE_CACHE["fetched_at"]) < 10.0:
            return _LIVE_BUNDLE_CACHE["data"]

    sym_bars: dict[str, dict[str, np.ndarray]] = {}
    cb_map: dict[int, float] = {}
    mexc_tk: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_fetch_one_binance_symbol, s): s for s in HFT_LIVE_SYMBOLS}
        cb_fut = pool.submit(_fetch_coinbase_btc_1m)
        mexc_fut = pool.submit(fetch_mexc_live_tickers, 6.0)
        for fut, sym in futs.items():
            _, res = fut.result()
            if res is not None:
                sym_bars[sym] = res
        cb_map = cb_fut.result()
        mexc_tk = mexc_fut.result()

    if len(sym_bars) == len(HFT_LIVE_SYMBOLS):
        computed = _compute_30_features_from_1m_bars(sym_bars, cb_btc_map=cb_map)
        latest_ts = max(int(v["ts"][-1]) for v in computed.values())
        mexc_ok = len(mexc_tk) > 0
        bundle = {
            "feed_source": "MEXC_BINANCE_1M_LIVE" if mexc_ok else "BINANCE_1M_LIVE",
            "is_live_exchange": True,
            "mexc_live_ok": mexc_ok,
            "mexc_tickers": mexc_tk,
            "feed_note": (
                f"已接入 抹茶(MEXC) 实时盘口({len(mexc_tk)}币) + 币安 1m 实盘K线 + Coinbase 现货溢价（示范模拟验收模式，按抹茶真实盘口价 + 1.0bp API 费率前向记账，绝不混入事后回放）。"
                if mexc_ok
                else "已接入币安 USDT-M 永续实盘实时 1 分钟行情 + 永续溢价 + Coinbase 现货溢价（示范模拟验收模式，按 1.0bp API 费率前向记账，绝不混入事后回放）。"
            ),
            "latest_bar_ms": latest_ts,
            "latest_bar_utc": _utc_iso(latest_ts),
            "symbols": computed,
        }
    else:
        bundle = _load_fallback_parquet_bundle(tail_bars=480)

    with _LIVE_BUNDLE_LOCK:
        _LIVE_BUNDLE_CACHE["fetched_at"] = time.time()
        _LIVE_BUNDLE_CACHE["data"] = bundle
    return bundle


def _load_champion_artifact(artifact_path: str = "") -> dict[str, Any]:
    from pathlib import Path
    from engine.registry.store import STUDIO_ROOT
    target = EVOLVER_CHAMPION_PATH
    if artifact_path:
        p = Path(artifact_path)
        if p.exists():
            target = p
        elif (STUDIO_ROOT / p).exists():
            target = STUDIO_ROOT / p
        elif "storage/" in artifact_path:
            cand = STUDIO_ROOT / "storage" / artifact_path.split("storage/", 1)[1]
            if cand.exists():
                target = cand
    if not target.exists():
        run_60d_auto_evolution_experiment()
        target = EVOLVER_CHAMPION_PATH
    art = joblib.load(target)
    if "exit_profile" not in art:
        art["exit_profile"] = "std_asym"
    if "edge_threshold_bps" not in art:
        art["edge_threshold_bps"] = 15.6
    if "incumbent_cols" not in art:
        art["incumbent_cols"] = np.arange(len(ALL_30_FEATURES), dtype=np.int64)
    return art


def _default_paper_state(fee_oneway_bps: float = 1.0, slip_oneway_bps: float = 0.3) -> dict[str, Any]:
    return {
        "initial_capital_usd": 10_000.0,
        "cash_pnl_usd": 0.0,
        "notional_per_trade": 2_000.0,
        "fee_oneway_bps": fee_oneway_bps,
        "slip_oneway_bps": slip_oneway_bps,
        "open_positions": [],
        "closed_trades": [],
        "audit_log": [],
        "cooldown_until_ms": {},
        "last_tick_utc": "",
        "tick_count": 0,
        "started_utc": _utc_iso(int(time.time() * 1000)),
    }


def _load_paper_state() -> dict[str, Any]:
    EVOLVER_DIR.mkdir(parents=True, exist_ok=True)
    if not LIVE_PAPER_STATE_PATH.exists():
        st = _default_paper_state()
        LIVE_PAPER_STATE_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        return st
    st = json.loads(LIVE_PAPER_STATE_PATH.read_text(encoding="utf-8"))
    st.setdefault("audit_log", [])
    st.setdefault("started_utc", "")
    return st


def _save_paper_state(st: dict[str, Any]) -> None:
    EVOLVER_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_PAPER_STATE_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def _compute_sl_tp_bps(rv60_bps: float, exit_profile: str) -> tuple[float, float, float, float]:
    sl_m, tp_m, arm_m, tr_m = EXIT_PROFILES.get(exit_profile, EXIT_PROFILES["std_asym"])
    rv = max(float(rv60_bps), 20.0)
    sl_b = float(np.clip(sl_m * rv, 16.0, 95.0))
    tp_b = float(np.clip(tp_m * sl_b, 55.0, 360.0))
    arm_b = float(np.clip(arm_m * sl_b, 24.0, 145.0))
    tr_b = float(np.clip(tr_m * sl_b, 14.0, 85.0))
    return sl_b, tp_b, arm_b, tr_b


def _evaluate_coin_signals(
    bundle: dict[str, Any],
    vault_strat: dict[str, Any],
    art: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Evaluate the currently selected Vault Strategy (5m Wick Absorb / 5m XS Snapback / 10m High-Vol / 2h ML Champion)."""
    ekind = str(vault_strat.get("engine_kind", "ML_CHAMPION_JOBLIB"))
    v_id = str(vault_strat.get("vault_id", ""))
    v_name = str(vault_strat.get("strategy_name", art.get("version_id", "")))
    params = vault_strat.get("params", {})
    mexc_tks = bundle.get("mexc_tickers", {})

    ml, ms = art["champion_models"]
    cols = art["incumbent_cols"]
    edge_thr = float(art["edge_threshold_bps"])
    exit_prof = str(art["exit_profile"])

    # Compute 4-coin cross-sectional 5m average return for XS_SNAPBACK
    min_len = min(len(bundle["symbols"][s]["ret_5m_bps"]) for s in HFT_LIVE_SYMBOLS)
    mkt_r5 = np.mean([bundle["symbols"][s]["ret_5m_bps"][-min_len:] for s in HFT_LIVE_SYMBOLS], axis=0)

    signals: list[dict[str, Any]] = []
    preds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for sym in HFT_LIVE_SYMBOLS:
        sd = bundle["symbols"][sym]
        X_sub = sd["X"][:, cols]
        pl_arr = np.clip(ml.predict(X_sub), -60.0, 60.0)
        ps_arr = np.clip(ms.predict(X_sub), -60.0, 60.0)
        preds_map[sym] = (pl_arr, ps_arr)

        eval_idx = -2 if (bundle.get("is_live_exchange") and len(pl_arr) >= 2) else -1
        bin_px = float(sd["close"][-1])
        mtk = mexc_tks.get(sym)
        live_px = float(mtk["last"]) if mtk else bin_px
        bid1 = float(mtk["bid1"]) if mtk else bin_px
        ask1 = float(mtk["ask1"]) if mtk else bin_px
        spread_bps = float(mtk["spread_bps"]) if mtk else 0.0
        mexc_bin_basis_bps = round((live_px - bin_px) / max(bin_px, 1e-9) * 10000.0, 2) if mtk else 0.0

        rv15 = max(float(sd["rv_15m_bps"][eval_idx]), 3.0)
        rv60 = float(sd["rv_60m_bps"][eval_idx])
        er60 = float(sd["er_60m"][eval_idx])
        r5 = float(sd["ret_5m_bps"][eval_idx])
        wa = float(sd["wick_asym"][eval_idx])
        r5_z = r5 / max(rv15 / np.sqrt(3.0), 3.0)
        rel5_z = (r5 - float(mkt_r5[eval_idx])) / max(rv15 / np.sqrt(3.0), 2.0)

        if ekind in ("RULE_5M_WICK_ABSORB", "RULE_10M_HIGH_VOL"):
            max_hold = int(params.get("hold_min", 5))
            min_r5 = float(params.get("min_r5_bps", 25.0))
            min_z = float(params.get("min_z", 2.2))
            min_w = float(params.get("min_wick_bps", 5.0))
            min_rv60 = float(params.get("min_rv60_bps", 35.0))
            max_er60 = float(params.get("max_er60", 0.40))
            sl_b = float(np.clip(float(params.get("catastrophe_sl_mult", 4.0)) * rv15, 40.0, 180.0))
            tp_b = 999.0  # Timed 5m/10m exit
            arm_b, tr_b = 999.0, 999.0
            regime_ok = (rv60 >= min_rv60) and (er60 <= max_er60)
            if regime_ok and r5_z <= -min_z and r5 <= -min_r5 and wa >= min_w:
                action = "BUY"
                el, es, pred_edge = abs(r5) * 0.15, 0.0, round(abs(r5) * 0.15, 2)
            elif regime_ok and r5_z >= min_z and r5 >= min_r5 and wa <= -min_w:
                action = "SELL"
                el, es, pred_edge = 0.0, abs(r5) * 0.15, round(abs(r5) * 0.15, 2)
            else:
                action = "WAIT"
                el = round(max(-r5_z, 0.0), 2)
                es = round(max(r5_z, 0.0), 2)
                pred_edge = round(abs(r5_z), 2)
            metric_line = f"5m涨跌 {r5:+.1f}bp(z={r5_z:+.2f}) · 影线 {wa:+.1f}bp · rv60={rv60:.0f} er={er60:.2f}"
            thr_disp = min_z
        elif ekind == "RULE_5M_XS_SNAPBACK":
            max_hold = int(params.get("hold_min", 5))
            min_rz = float(params.get("min_rel_z", 2.2))
            sl_b = float(np.clip(float(params.get("catastrophe_sl_mult", 4.0)) * rv15, 40.0, 180.0))
            tp_b, arm_b, tr_b = 999.0, 999.0, 999.0
            if rel5_z <= -min_rz:
                action = "BUY"
            elif rel5_z >= min_rz:
                action = "SELL"
            else:
                action = "WAIT"
            el = round(max(-rel5_z, 0.0), 2)
            es = round(max(rel5_z, 0.0), 2)
            pred_edge = round(abs(rel5_z), 2)
            metric_line = f"相对大盘5m Z={rel5_z:+.2f} (触发±{min_rz}) · 5m涨跌 {r5:+.1f}bp"
            thr_disp = min_rz
        else:
            max_hold = int(params.get("hold_min", 120))
            el = float(pl_arr[eval_idx])
            es = float(ps_arr[eval_idx])
            sl_b, tp_b, arm_b, tr_b = _compute_sl_tp_bps(rv60, exit_prof)
            if el >= edge_thr and el > es:
                action = "BUY"
                pred_edge = el
            elif es >= edge_thr and es > el:
                action = "SELL"
                pred_edge = es
            else:
                action = "WAIT"
                pred_edge = max(el, es)
            metric_line = f"预测毛收益 多 {el:+.1f} · 空 {es:+.1f} bp (门槛 {edge_thr})"
            thr_disp = edge_thr

        exec_px = ask1 if action == "BUY" else (bid1 if action == "SELL" else live_px)
        sl_price = exec_px * (1.0 - sl_b / 10000.0) if action != "SELL" else exec_px * (1.0 + sl_b / 10000.0)
        tp_price = exec_px * (1.0 + tp_b / 10000.0) if action != "SELL" else exec_px * (1.0 - tp_b / 10000.0)

        signals.append(
            {
                "symbol": sym,
                "bar_ms": int(sd["ts"][eval_idx]),
                "bar_utc": _utc_str(int(sd["ts"][eval_idx])),
                "live_price": round(live_px, 4),
                "binance_price": round(bin_px, 4),
                "mexc_live": bool(mtk is not None),
                "mexc_bid1": round(bid1, 4),
                "mexc_ask1": round(ask1, 4),
                "mexc_spread_bps": round(spread_bps, 3),
                "mexc_funding_bps": float(mtk["funding_bps"]) if mtk else 0.0,
                "mexc_bin_basis_bps": mexc_bin_basis_bps,
                "chg_15m_bps": round(float(sd["ret_15m_bps"][-1]), 1),
                "rv_60m_bps": round(rv60, 1),
                "pred_long_bps": round(el, 2),
                "pred_short_bps": round(es, 2),
                "pred_edge_bps": round(pred_edge, 2),
                "edge_threshold_bps": round(thr_disp, 2),
                "metric_line": metric_line,
                "action": action,
                "strategy_id": v_id,
                "strategy_name": v_name,
                "engine_kind": ekind,
                "max_hold_min": max_hold,
                "active_champion": str(art["version_id"]),
                "exit_profile": f"TIME_{max_hold}M" if ekind.startswith("RULE_") else exit_prof,
                "sl_bps": round(sl_b, 1),
                "tp_bps": round(tp_b, 1),
                "trail_arm_bps": round(arm_b, 1),
                "trail_dist_bps": round(tr_b, 1),
                "sl_price": round(sl_price, 4),
                "tp_price": round(tp_price, 4),
                "imbalance_5m": round(float(sd["imbalance_5m"][eval_idx]), 3),
                "cvd_div_60m": round(float(sd["cvd_div_60m"][eval_idx]), 2),
                "perp_premium_z_24h": round(float(sd["perp_premium_z_24h"][eval_idx]), 2),
                "cb_prem_z_24h": round(float(sd["cb_prem_z_24h"][eval_idx]), 2),
            }
        )
    return signals, preds_map


def _build_candles_and_separated_markers(
    sym: str,
    bundle: dict[str, Any],
    art: dict[str, Any],
    preds_map: dict[str, tuple[np.ndarray, np.ndarray]],
    paper_state: dict[str, Any],
    window_bars: int = 360,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (candles, REAL_FORWARD_paper_markers, optional_replay_markers, optional_replay_fills).

    STRICT SEPARATION: `live_paper_markers` ONLY contains genuine forward trades executed by the live paper engine!
    """
    sd = bundle["symbols"][sym]
    pl_arr, ps_arr = preds_map[sym]
    n = len(sd["ts"])
    start_i = max(0, n - window_bars)
    min_sec = int(sd["ts"][start_i] // 1000)

    candles = [
        {
            "time": int(sd["ts"][i] // 1000),
            "open": round(float(sd["open"][i]), 4),
            "high": round(float(sd["high"][i]), 4),
            "low": round(float(sd["low"][i]), 4),
            "close": round(float(sd["close"][i]), 4),
        }
        for i in range(start_i, n)
    ]

    # 1. REAL FORWARD PAPER MARKERS (ONLY actual forward opens & closes for this symbol!)
    live_paper_markers: list[dict[str, Any]] = []
    for pos in paper_state.get("open_positions", []):
        if pos.get("symbol") != sym:
            continue
        t_sec = int(pos["entry_time"] // 1000)
        if t_sec >= min_sec:
            is_buy = pos["side"] == "BUY"
            live_paper_markers.append(
                {
                    "time": t_sec,
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#00c853" if is_buy else "#ff5252",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"实盘模拟{'买' if is_buy else '卖'} @{pos['entry_price']}",
                }
            )
    for tr in paper_state.get("closed_trades", []):
        if tr.get("symbol") != sym:
            continue
        en_ms = int(tr.get("entry_time", 0))
        ex_ms = int(tr.get("exit_time", 0))
        is_buy = tr["side"] == "BUY"
        if en_ms // 1000 >= min_sec:
            live_paper_markers.append(
                {
                    "time": int(en_ms // 1000),
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#00c853" if is_buy else "#ff5252",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"模拟{'买' if is_buy else '卖'}",
                }
            )
        if ex_ms // 1000 >= min_sec:
            live_paper_markers.append(
                {
                    "time": int(ex_ms // 1000),
                    "position": "aboveBar" if is_buy else "belowBar",
                    "color": "#38bdf8" if float(tr["net_bps"]) > 0 else "#f59e0b",
                    "shape": "circle",
                    "text": f"平 {float(tr['net_bps']):+.1f}bp",
                }
            )
    live_paper_markers.sort(key=lambda m: m["time"])

    # 2. OPTIONAL RETROSPECTIVE 6H REFERENCE REPLAY (clearly separated, OFF by default in UI!)
    edge_thr = float(art["edge_threshold_bps"])
    exit_prof = str(art["exit_profile"])
    fee_rt = 2.0 * (float(art.get("fee_oneway_bps", 1.0)) + float(art.get("slip_oneway_bps", 0.3)))
    replay_markers: list[dict[str, Any]] = []
    replay_fills: list[dict[str, Any]] = []
    busy_until = -1
    for i in range(start_i, n - 1, 5):
        if i <= busy_until:
            continue
        el, es = float(pl_arr[i]), float(ps_arr[i])
        side = 1 if (el >= edge_thr and el > es) else (-1 if (es >= edge_thr and es > el) else 0)
        if side == 0:
            continue
        pred_b = el if side == 1 else es
        fill_i = i + 1
        ep = float(sd["open"][fill_i])
        sl_b, tp_b, arm_b, tr_b = _compute_sl_tp_bps(float(sd["rv_60m_bps"][i]), exit_prof)
        stop_b = -sl_b
        armed = False
        peak_b = 0.0
        end_i = min(fill_i + 120, n - 1)
        x_i = end_i
        x_reason = "OPEN_REF" if end_i == n - 1 else "TIME_120M"
        gross_b = 0.0
        for b in range(fill_i, end_i + 1):
            if side == 1:
                fav = (sd["high"][b] - ep) / ep * 10000.0
                adv = (sd["low"][b] - ep) / ep * 10000.0
                cls_r = (sd["close"][b] - ep) / ep * 10000.0
            else:
                fav = (ep - sd["low"][b]) / ep * 10000.0
                adv = (ep - sd["high"][b]) / ep * 10000.0
                cls_r = (ep - sd["close"][b]) / ep * 10000.0
            if adv <= stop_b:
                gross_b = stop_b
                x_i = b
                x_reason = "TRAIL_WIN" if (armed and stop_b > 0.0) else "TIGHT_SL"
                break
            if fav >= tp_b:
                gross_b = tp_b
                x_i = b
                x_reason = "WIDE_TP"
                break
            if fav > peak_b:
                peak_b = fav
            if (not armed) and peak_b >= arm_b:
                armed = True
            if armed:
                stop_b = max(stop_b, peak_b - tr_b)
            if b == end_i:
                gross_b = cls_r
                x_i = b
        net_b = gross_b - fee_rt
        replay_markers.append(
            {
                "time": int(sd["ts"][fill_i] // 1000),
                "position": "belowBar" if side == 1 else "aboveBar",
                "color": "#64748b",
                "shape": "arrowUp" if side == 1 else "arrowDown",
                "text": f"[回放]{'买' if side == 1 else '卖'} +{pred_b:.0f}",
            }
        )
        if x_reason != "OPEN_REF":
            replay_markers.append(
                {
                    "time": int(sd["ts"][x_i] // 1000),
                    "position": "aboveBar" if side == 1 else "belowBar",
                    "color": "#94a3b8",
                    "shape": "circle",
                    "text": f"[回放平]{net_b:+.0f}bp",
                }
            )
        replay_fills.append(
            {
                "symbol": sym,
                "side": "BUY" if side == 1 else "SELL",
                "entry_utc": _utc_str(int(sd["ts"][fill_i])),
                "exit_utc": "参考未平" if x_reason == "OPEN_REF" else _utc_str(int(sd["ts"][x_i])),
                "entry_price": round(ep, 4),
                "exit_price": round(float(sd["close"][x_i]), 4),
                "pred_edge_bps": round(pred_b, 2),
                "net_bps": round(net_b, 2),
                "exit_reason": x_reason,
                "holding_min": int(x_i - fill_i),
            }
        )
        busy_until = x_i + 15

    replay_markers.sort(key=lambda m: m["time"])
    return candles, live_paper_markers, replay_markers, replay_fills[::-1]


def _mark_paper_state_to_live(st: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    unrl_total = 0.0
    enriched_open: list[dict[str, Any]] = []
    notional = float(st.get("notional_per_trade", 2000.0))
    rt_cost = 2.0 * (float(st.get("fee_oneway_bps", 1.0)) + float(st.get("slip_oneway_bps", 0.3)))
    mexc_tks = bundle.get("mexc_tickers", {})

    for pos in st.get("open_positions", []):
        sym = pos["symbol"]
        mtk = mexc_tks.get(sym)
        sd = bundle["symbols"].get(sym)
        # Mark-to-market using real MEXC bid1 (for BUY exit) / ask1 (for SELL exit) when available!
        if mtk is not None:
            live_px = float(mtk["bid1"]) if pos["side"] == "BUY" else float(mtk["ask1"])
        elif sd is not None:
            live_px = float(sd["close"][-1])
        else:
            live_px = float(pos["entry_price"])
        bar_ms = int(sd["ts"][-1]) if sd is not None else int(pos["entry_time"])
        ep = float(pos["entry_price"])
        gross_b = (live_px - ep) / ep * 10000.0 if pos["side"] == "BUY" else (ep - live_px) / ep * 10000.0
        net_b = gross_b - rt_cost
        unrl_usd = notional * (net_b / 10000.0)
        unrl_total += unrl_usd
        enriched_open.append(
            {
                **pos,
                "live_price": round(live_px, 4),
                "unrealized_bps": round(net_b, 2),
                "unrealized_usd": round(unrl_usd, 2),
                "holding_min": max(0, int((bar_ms - int(pos["entry_time"])) // 60_000)),
            }
        )

    init_cap = float(st.get("initial_capital_usd", 10_000.0))
    realized = float(st.get("cash_pnl_usd", 0.0))
    equity = init_cap + realized + unrl_total
    return {
        "initial_capital_usd": round(init_cap, 2),
        "equity_usd": round(equity, 2),
        "realized_pnl_usd": round(realized, 2),
        "unrealized_pnl_usd": round(unrl_total, 2),
        "return_pct": round((equity - init_cap) / init_cap * 100.0, 2),
        "notional_per_trade": notional,
        "fee_oneway_bps": float(st.get("fee_oneway_bps", 1.0)),
        "slip_oneway_bps": float(st.get("slip_oneway_bps", 0.3)),
        "open_count": len(enriched_open),
        "closed_count": len(st.get("closed_trades", [])),
        "last_tick_utc": st.get("last_tick_utc", ""),
        "started_utc": st.get("started_utc", ""),
        "tick_count": int(st.get("tick_count", 0)),
        "open_positions": enriched_open,
        "closed_trades": st.get("closed_trades", [])[-50:][::-1],
        "audit_log": st.get("audit_log", [])[-25:][::-1],
    }


def tick_live_hft_paper(
    symbol: str = "BTCUSDT",
    fee_oneway_bps: float = 1.0,
    slip_oneway_bps: float = 0.3,
) -> dict[str, Any]:
    """Execute ONE forward real-time paper matching cycle using the currently selected Vault Strategy."""
    bundle = fetch_live_1m_bundle(force_refresh=True)
    vault_strat = get_active_vault_strategy()
    art = _load_champion_artifact(vault_strat.get("artifact_path", ""))
    coin_signals, _ = _evaluate_coin_signals(bundle, vault_strat, art)
    sig_by_sym = {s["symbol"]: s for s in coin_signals}

    with _PAPER_LOCK:
        st = _load_paper_state()
        st["fee_oneway_bps"] = fee_oneway_bps
        st["slip_oneway_bps"] = slip_oneway_bps
        notional = float(st.get("notional_per_trade", 2000.0))
        rt_cost = 2.0 * (fee_oneway_bps + slip_oneway_bps)

        still_open: list[dict[str, Any]] = []
        actions_log: list[str] = []

        # 1. Evaluate open forward positions against latest 1m high/low + live MEXC exit bid/ask
        for pos in st.get("open_positions", []):
            sym = pos["symbol"]
            sd = bundle["symbols"][sym]
            sig = sig_by_sym[sym]
            bar_ms = int(sd["ts"][-1])
            hi_p = float(sd["high"][-1])
            lo_p = float(sd["low"][-1])
            exit_book_p = float(sig["mexc_bid1"]) if pos["side"] == "BUY" else float(sig["mexc_ask1"])
            ep = float(pos["entry_price"])
            side = pos["side"]

            if side == "BUY":
                fav = (max(hi_p, exit_book_p) - ep) / ep * 10000.0
                adv = (min(lo_p, exit_book_p) - ep) / ep * 10000.0
                cls_r = (exit_book_p - ep) / ep * 10000.0
            else:
                fav = (ep - min(lo_p, exit_book_p)) / ep * 10000.0
                adv = (ep - max(hi_p, exit_book_p)) / ep * 10000.0
                cls_r = (ep - exit_book_p) / ep * 10000.0

            stop_b = float(pos["stop_bps"])
            tp_b = float(pos["tp_bps"])
            arm_b = float(pos["trail_arm_bps"])
            tr_b = float(pos["trail_dist_bps"])
            max_hold_m = int(pos.get("max_hold_min", 120))
            peak_b = max(float(pos.get("peak_bps", 0.0)), fav)
            armed = bool(pos.get("trail_armed", False)) or (peak_b >= arm_b)
            if armed:
                stop_b = max(stop_b, peak_b - tr_b)

            hold_min = max(0, int((bar_ms - int(pos["entry_time"])) // 60_000))
            close_reason = None
            gross_b = cls_r
            if adv <= stop_b:
                gross_b = stop_b
                close_reason = "TRAIL_WIN" if (armed and stop_b > 0.0) else "TIGHT_SL"
            elif fav >= tp_b:
                gross_b = tp_b
                close_reason = "WIDE_TP"
            elif hold_min >= max_hold_m:
                gross_b = cls_r
                close_reason = f"TIME_{max_hold_m}M"

            if close_reason is not None:
                net_b = gross_b - rt_cost
                pnl_usd = notional * (net_b / 10000.0)
                st["cash_pnl_usd"] = round(float(st.get("cash_pnl_usd", 0.0)) + pnl_usd, 4)
                st["closed_trades"].append(
                    {
                        "trade_id": pos["position_id"],
                        "strategy_id": pos.get("strategy_id", vault_strat["vault_id"]),
                        "strategy_name": pos.get("strategy_name", pos.get("champion", "")),
                        "champion": pos["champion"],
                        "symbol": sym,
                        "side": side,
                        "entry_time": pos["entry_time"],
                        "exit_time": bar_ms,
                        "entry_utc": pos["entry_utc"],
                        "exit_utc": _utc_str(bar_ms),
                        "entry_price": pos["entry_price"],
                        "exit_price": round(exit_book_p, 4),
                        "holding_min": hold_min,
                        "gross_bps": round(gross_b, 2),
                        "cost_bps": round(rt_cost, 2),
                        "net_bps": round(net_b, 2),
                        "pnl_usd": round(pnl_usd, 2),
                        "exit_reason": close_reason,
                        "venue": pos.get("venue", "MEXC_LIVE_SIM"),
                        "feed_source": bundle["feed_source"],
                    }
                )
                cd_min = 1 if max_hold_m <= 10 else 15
                st["cooldown_until_ms"][sym] = bar_ms + cd_min * 60_000
                actions_log.append(f"前向平仓 {sym} {side} ({close_reason}, {net_b:+.1f}bp, ${pnl_usd:+.2f})")
            else:
                pos["peak_bps"] = round(peak_b, 2)
                pos["trail_armed"] = armed
                pos["stop_bps"] = round(stop_b, 2)
                still_open.append(pos)

        st["open_positions"] = still_open
        open_syms = {p["symbol"] for p in still_open}

        # 2. Open new forward simulated positions at live MEXC ask1 (BUY) / bid1 (SELL)
        for sym in HFT_LIVE_SYMBOLS:
            if sym in open_syms:
                continue
            sig = sig_by_sym[sym]
            if sig["action"] not in ("BUY", "SELL"):
                continue
            bar_ms = int(sig["bar_ms"])
            if bar_ms <= int(st.get("cooldown_until_ms", {}).get(sym, -1)):
                continue

            exec_px = float(sig["mexc_ask1"]) if sig["action"] == "BUY" else float(sig["mexc_bid1"])
            venue = "MEXC_LIVE_BOOK_SIM" if sig["mexc_live"] else ("BINANCE_LIVE_SIM" if bundle["is_live_exchange"] else "PARQUET_FALLBACK_SIM")
            pid = f"FWD_{uuid.uuid4().hex[:8]}"
            st["open_positions"].append(
                {
                    "position_id": pid,
                    "strategy_id": sig["strategy_id"],
                    "strategy_name": sig["strategy_name"],
                    "champion": sig["active_champion"],
                    "max_hold_min": sig["max_hold_min"],
                    "symbol": sym,
                    "side": sig["action"],
                    "entry_time": bar_ms,
                    "entry_utc": sig["bar_utc"],
                    "entry_price": round(exec_px, 4),
                    "spread_bps": sig["mexc_spread_bps"],
                    "sl_bps": sig["sl_bps"],
                    "tp_bps": sig["tp_bps"],
                    "stop_bps": -float(sig["sl_bps"]),
                    "trail_arm_bps": sig["trail_arm_bps"],
                    "trail_dist_bps": sig["trail_dist_bps"],
                    "sl_price": sig["sl_price"],
                    "tp_price": sig["tp_price"],
                    "peak_bps": 0.0,
                    "trail_armed": False,
                    "pred_edge_bps": sig["pred_edge_bps"],
                    "venue": venue,
                    "feed_source": bundle["feed_source"],
                }
            )
            actions_log.append(f"前向开仓 [{sig['strategy_name']}] {sym} {sig['action']} @ {exec_px:.4f}")

        now_iso = _utc_iso(int(time.time() * 1000))
        st["last_tick_utc"] = now_iso
        st["tick_count"] = int(st.get("tick_count", 0)) + 1
        top_sig = max(coin_signals, key=lambda c: c["pred_edge_bps"])
        st["audit_log"].append(
            {
                "ts_utc": now_iso.replace("T", " "),
                "bar_utc": bundle["latest_bar_utc"][11:16],
                "strategy_id": vault_strat["vault_id"],
                "strategy_name": vault_strat["strategy_name"],
                "feed": bundle["feed_source"],
                "top_signal": f"{top_sig['symbol']} · {top_sig['metric_line']}",
                "result": " | ".join(actions_log) if actions_log else "巡检通过：无达标信号，空仓等待",
            }
        )
        st["audit_log"] = st["audit_log"][-60:]
        _save_paper_state(st)

    res = get_live_hft_monitor(symbol=symbol, force_refresh=False)
    res["tick_actions"] = actions_log or [f"前向实时巡检完成 [{vault_strat['strategy_name']}]：当前 4 币种暂无达标信号，空仓等待"]
    return res


def close_live_hft_position(position_id: str, symbol: str = "BTCUSDT") -> dict[str, Any]:
    bundle = fetch_live_1m_bundle(force_refresh=False)
    mexc_tks = bundle.get("mexc_tickers", {})
    with _PAPER_LOCK:
        st = _load_paper_state()
        found = None
        rest = []
        for p in st.get("open_positions", []):
            if p["position_id"] == position_id:
                found = p
            else:
                rest.append(p)
        if found is None:
            raise KeyError(f"Position {position_id} not found")
        sym = found["symbol"]
        mtk = mexc_tks.get(sym)
        sd = bundle["symbols"][sym]
        cl_p = (float(mtk["bid1"]) if found["side"] == "BUY" else float(mtk["ask1"])) if mtk else float(sd["close"][-1])
        bar_ms = int(sd["ts"][-1])
        ep = float(found["entry_price"])
        gross_b = (cl_p - ep) / ep * 10000.0 if found["side"] == "BUY" else (ep - cl_p) / ep * 10000.0
        rt_cost = 2.0 * (float(st.get("fee_oneway_bps", 1.0)) + float(st.get("slip_oneway_bps", 0.3)))
        net_b = gross_b - rt_cost
        notional = float(st.get("notional_per_trade", 2000.0))
        pnl_usd = notional * (net_b / 10000.0)
        st["open_positions"] = rest
        st["cash_pnl_usd"] = round(float(st.get("cash_pnl_usd", 0.0)) + pnl_usd, 4)
        st["closed_trades"].append(
            {
                "trade_id": found["position_id"],
                "strategy_id": found.get("strategy_id", ""),
                "strategy_name": found.get("strategy_name", found.get("champion", "")),
                "champion": found["champion"],
                "symbol": sym,
                "side": found["side"],
                "entry_time": found["entry_time"],
                "exit_time": bar_ms,
                "entry_utc": found["entry_utc"],
                "exit_utc": _utc_str(bar_ms),
                "entry_price": found["entry_price"],
                "exit_price": round(cl_p, 4),
                "holding_min": max(0, int((bar_ms - int(found["entry_time"])) // 60_000)),
                "gross_bps": round(gross_b, 2),
                "cost_bps": round(rt_cost, 2),
                "net_bps": round(net_b, 2),
                "pnl_usd": round(pnl_usd, 2),
                "exit_reason": "MANUAL_CLOSE",
                "venue": found.get("venue", "MEXC_LIVE_SIM"),
                "feed_source": bundle["feed_source"],
            }
        )
        _save_paper_state(st)
    return get_live_hft_monitor(symbol=symbol, force_refresh=False)


def reset_live_hft_paper(symbol: str = "BTCUSDT", fee_oneway_bps: float = 1.0, slip_oneway_bps: float = 0.3) -> dict[str, Any]:
    with _PAPER_LOCK:
        _save_paper_state(_default_paper_state(fee_oneway_bps=fee_oneway_bps, slip_oneway_bps=slip_oneway_bps))
    return get_live_hft_monitor(symbol=symbol, force_refresh=False)


class LiveHftPaperDaemon:
    """24/7 Forward Live Paper Trading Daemon (ticks every 60s on live MEXC + Binance 1m market data)."""

    def __init__(self, interval_sec: int = 60):
        self.interval_sec = interval_sec
        self.is_running = False
        self.fee_oneway_bps = 1.0
        self.slip_oneway_bps = 0.3
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def status(self) -> dict[str, Any]:
        return {
            "is_running": self.is_running,
            "interval_sec": self.interval_sec,
            "fee_oneway_bps": self.fee_oneway_bps,
            "slip_oneway_bps": self.slip_oneway_bps,
        }

    def start(self, fee_oneway_bps: float = 1.0, slip_oneway_bps: float = 0.3) -> dict[str, Any]:
        self.fee_oneway_bps = fee_oneway_bps
        self.slip_oneway_bps = slip_oneway_bps
        self.is_running = True
        self._stop_evt.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, daemon=True, name="hft-forward-live-paper")
            self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.is_running = False
        self._stop_evt.set()
        return self.status()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            if not self.is_running:
                break
            try:
                tick_live_hft_paper(
                    symbol="BTCUSDT",
                    fee_oneway_bps=self.fee_oneway_bps,
                    slip_oneway_bps=self.slip_oneway_bps,
                )
            except Exception:
                pass
            self._stop_evt.wait(self.interval_sec)


live_paper_daemon = LiveHftPaperDaemon(interval_sec=60)


def get_live_hft_monitor(symbol: str = "BTCUSDT", force_refresh: bool = False) -> dict[str, Any]:
    """Return live 1m candlesticks, STRICTLY SEPARATED real forward paper markers vs optional 6h replay reference,
    4-coin MEXC + Binance live signals for the currently selected Vault Strategy, and live 24/7 forward paper daemon status."""
    use_sym = symbol if symbol in HFT_LIVE_SYMBOLS else "BTCUSDT"
    bundle = fetch_live_1m_bundle(force_refresh=force_refresh)
    vault_data = ensure_vault_seeded(refresh_rules=False)
    vault_strat = get_active_vault_strategy()
    art = _load_champion_artifact(vault_strat.get("artifact_path", ""))
    coin_signals, preds_map = _evaluate_coin_signals(bundle, vault_strat, art)

    with _PAPER_LOCK:
        st = _load_paper_state()
        paper_view = _mark_paper_state_to_live(st, bundle)
        candles, live_paper_markers, replay_markers, replay_fills = _build_candles_and_separated_markers(
            use_sym, bundle, art, preds_map, st, window_bars=360
        )

    return {
        "selected_symbol": use_sym,
        "available_symbols": HFT_LIVE_SYMBOLS,
        "feed_source": bundle["feed_source"],
        "is_live_exchange": bundle["is_live_exchange"],
        "mexc_live_ok": bundle.get("mexc_live_ok", False),
        "feed_note": bundle["feed_note"],
        "latest_bar_ms": bundle["latest_bar_ms"],
        "latest_bar_utc": bundle["latest_bar_utc"],
        "active_strategy": vault_strat,
        "vault": vault_data,
        "active_champion": str(art["version_id"]),
        "source_direction": str(art.get("source_direction", "")),
        "exit_profile": str(art["exit_profile"]),
        "edge_threshold_bps": float(art["edge_threshold_bps"]),
        "training_data_latest_utc": str(art.get("training_data_latest_utc", "")),
        "uses_realtime_lake": bool(art.get("uses_realtime_lake", False)),
        "live_daemon": live_paper_daemon.status(),
        "coin_signals": coin_signals,
        "candles": candles,
        "markers": live_paper_markers,
        "live_paper_markers": live_paper_markers,
        "replay_markers": replay_markers,
        "replay_fills": replay_fills,
        "window_fills": replay_fills,
        "paper_account": paper_view,
    }
