from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
import requests

from engine.hft.auto_evolver import (
    ALL_29_FEATURES_LIST,
    BASE_1M_FEATURES,
    EVOLVER_CHAMPION_PATH,
    EVOLVER_DIR,
    EXIT_PROFILES,
    run_60d_auto_evolution_experiment,
)
from engine.hft.feature_core import (
    HFT_SYMBOLS,
    build_feature_matrix_from_base,
    compute_1m_features_single_source,
)
from engine.hft.hft_engine import BANNED_LEAKY_COLS
from engine.hft.live_data_sync import (
    fetch_binance_1m_range,
    fetch_mexc_live_tickers,
    get_active_1m_training_parquet,
    load_raw_ring_cache,
    save_raw_ring_cache,
)
from engine.hft.strategy_vault import (
    ensure_vault_seeded,
    get_active_vault_strategy,
    get_enabled_vault_strategies,
)
from engine.registry.store import STUDIO_ROOT

HFT_LIVE_SYMBOLS = HFT_SYMBOLS
LIVE_PAPER_STATE_PATH = EVOLVER_DIR / "live_hft_paper.json"
RING_MAX_BARS = 11_520  # ~8 days of 1m bars -> exact 7-day (10,080-bar) rv_rank_7d parity!
RING_STALE_LIMIT_MS = 240_000  # 4 minutes: stale live buffer NEVER opens new positions

_LIVE_BUNDLE_LOCK = threading.Lock()
_LIVE_BUNDLE_CACHE: dict[str, Any] = {"fetched_at": 0.0, "data": None}
_RING_LOCK = threading.Lock()
_RING_STATE: dict[str, Any] = {
    "raw": None,
    "last_cache_save_ts": 0.0,
    "last_fetch_latency_ms": 0.0,
    "last_mexc_tickers": {},
    "consecutive_failures": 0,
    "last_error": "",
}
_PAPER_LOCK = threading.Lock()


def _utc_str(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def _utc_iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _merge_symbol_bars(
    base: dict[str, np.ndarray] | None,
    inc: dict[str, np.ndarray],
    max_bars: int = RING_MAX_BARS,
) -> dict[str, np.ndarray]:
    """Merge incremental 1m bars into ring buffer by available_time_ms (close_time + 1), keeping latest max_bars."""
    fields = ("open", "high", "low", "close", "quote_vol", "taker_buy_quote_vol", "prem_bps")
    if base is None or len(base["ts"]) == 0:
        k = min(len(inc["ts"]), max_bars)
        return {"ts": inc["ts"][-k:].copy(), **{f: inc[f][-k:].copy() for f in fields}}

    by_ts: dict[int, tuple[float, ...]] = {}
    b_ts = base["ts"]
    b_cols = [base[f] for f in fields]
    for i in range(len(b_ts)):
        by_ts[int(b_ts[i])] = tuple(float(c[i]) for c in b_cols)

    i_ts = inc["ts"]
    i_cols = [inc[f] for f in fields]
    for i in range(len(i_ts)):
        by_ts[int(i_ts[i])] = tuple(float(c[i]) for c in i_cols)

    sorted_ts = sorted(by_ts.keys())[-max_bars:]
    out: dict[str, np.ndarray] = {"ts": np.array(sorted_ts, dtype=np.int64)}
    mat = np.array([by_ts[t] for t in sorted_ts], dtype=np.float64)
    for fi, f in enumerate(fields):
        out[f] = mat[:, fi].copy()
    return out


def _fetch_binance_tail_incremental(sym: str, limit: int = 8, timeout: float = 8.0) -> tuple[str, dict[str, np.ndarray] | None]:
    """Ultra-lightweight incremental pull: ONLY `limit=8` 1m klines + `limit=8` premiumIndexKlines (~200x smaller than limit=1000!)."""
    sess = requests.Session()
    k_rows = None
    for attempt in range(2):
        try:
            r_k = sess.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": sym, "interval": "1m", "limit": limit},
                timeout=timeout,
            )
            if r_k.status_code == 200:
                k_rows = r_k.json()
                break
        except Exception:
            if attempt == 0:
                time.sleep(0.25)
    if not k_rows:
        return sym, None

    pmap: dict[int, float] = {}
    for attempt in range(2):
        try:
            r_p = sess.get(
                "https://fapi.binance.com/fapi/v1/premiumIndexKlines",
                params={"symbol": sym, "interval": "1m", "limit": limit},
                timeout=timeout,
            )
            if r_p.status_code == 200:
                for p in r_p.json():
                    pmap[int(p[6]) + 1] = float(p[4]) * 10000.0
                break
        except Exception:
            if attempt == 0:
                time.sleep(0.2)

    # Normalize timestamps strictly to available_time_ms = close_time_ms + 1 (exact parity with v3_factors.py!)
    ts = np.array([int(r[6]) + 1 for r in k_rows], dtype=np.int64)
    return sym, {
        "ts": ts,
        "open": np.array([float(r[1]) for r in k_rows], dtype=np.float64),
        "high": np.array([float(r[2]) for r in k_rows], dtype=np.float64),
        "low": np.array([float(r[3]) for r in k_rows], dtype=np.float64),
        "close": np.array([float(r[4]) for r in k_rows], dtype=np.float64),
        "quote_vol": np.array([float(r[7]) for r in k_rows], dtype=np.float64),
        "taker_buy_quote_vol": np.array([float(r[10]) for r in k_rows], dtype=np.float64),
        "prem_bps": np.array([pmap.get(int(t), 0.0) for t in ts], dtype=np.float64),
    }


def _bootstrap_or_update_ring_buffer() -> tuple[dict[str, dict[str, np.ndarray]] | None, dict[str, dict[str, Any]], float, bool, str]:
    """Maintain a warm 7-day in-memory raw 1m ring buffer and incrementally top up ONLY the latest bars!

    Returns: (raw_ring_or_None, mexc_tickers, fetch_latency_ms, is_fresh_live_tick, note_err)
    """
    t0 = time.perf_counter()
    now_ms = int(time.time() * 1000)

    with _RING_LOCK:
        cur_raw = _RING_STATE["raw"]
        if cur_raw is None:
            cached = load_raw_ring_cache()
            if cached is not None:
                _RING_STATE["raw"] = cached
                cur_raw = cached

    # Decide fetch strategy:
    # 1. No raw buffer at all -> full 8-day bootstrap
    # 2. Raw buffer exists, gap > 6 minutes -> fast paginated catch-up from last_ts - 2m to now
    # 3. Raw buffer is hot (gap <= 6 minutes) -> ultra-light limit=8 incremental pull (< 0.3s!)
    inc_bars: dict[str, dict[str, np.ndarray]] = {}
    mexc_tk: dict[str, dict[str, Any]] = {}
    mode = "INCREMENTAL_TAIL"

    if cur_raw is None:
        mode = "BOOTSTRAP_8D"
        start_ms = now_ms - 8 * 86_400_000
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            futs = {pool.submit(fetch_binance_1m_range, s, start_ms, now_ms, 10.0): s for s in HFT_LIVE_SYMBOLS}
            mexc_fut = pool.submit(fetch_mexc_live_tickers, 8.0)
            for fut, sym in futs.items():
                res = fut.result()
                if res is not None:
                    inc_bars[sym] = res
            mexc_tk = mexc_fut.result()
    else:
        min_last_ts = min(int(cur_raw[s]["ts"][-1]) for s in HFT_LIVE_SYMBOLS)
        gap_ms = now_ms - min_last_ts
        if gap_ms > 6 * 60_000:
            mode = "CATCHUP_GAP"
            start_ms = min_last_ts - 180_000
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                futs = {pool.submit(fetch_binance_1m_range, s, start_ms, now_ms, 10.0): s for s in HFT_LIVE_SYMBOLS}
                mexc_fut = pool.submit(fetch_mexc_live_tickers, 8.0)
                for fut, sym in futs.items():
                    res = fut.result()
                    if res is not None:
                        inc_bars[sym] = res
                mexc_tk = mexc_fut.result()
        else:
            mode = "INCREMENTAL_TAIL"
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                futs = {pool.submit(_fetch_binance_tail_incremental, s, 8, 8.0): s for s in HFT_LIVE_SYMBOLS}
                mexc_fut = pool.submit(fetch_mexc_live_tickers, 6.0)
                for fut, sym in futs.items():
                    _, res = fut.result()
                    if res is not None:
                        inc_bars[sym] = res
                mexc_tk = mexc_fut.result()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    with _RING_LOCK:
        _RING_STATE["last_fetch_latency_ms"] = latency_ms
        if mexc_tk:
            _RING_STATE["last_mexc_tickers"] = mexc_tk
        elif _RING_STATE["last_mexc_tickers"]:
            mexc_tk = dict(_RING_STATE["last_mexc_tickers"])

        if len(inc_bars) == len(HFT_LIVE_SYMBOLS):
            merged: dict[str, dict[str, np.ndarray]] = {}
            for s in HFT_LIVE_SYMBOLS:
                prev_s = _RING_STATE["raw"][s] if _RING_STATE["raw"] is not None else None
                merged[s] = _merge_symbol_bars(prev_s, inc_bars[s], max_bars=RING_MAX_BARS)
            _RING_STATE["raw"] = merged
            _RING_STATE["consecutive_failures"] = 0
            _RING_STATE["last_error"] = ""
            # Periodically persist raw ring buffer every 30 minutes (or on bootstrap/catchup)
            if mode in ("BOOTSTRAP_8D", "CATCHUP_GAP") or (time.time() - _RING_STATE["last_cache_save_ts"] > 1800.0):
                try:
                    save_raw_ring_cache(merged, max_bars=RING_MAX_BARS)
                    _RING_STATE["last_cache_save_ts"] = time.time()
                except Exception:
                    pass
            return merged, mexc_tk, latency_ms, True, ""

        # Partial or full network failure: NEVER destroy the existing live ring buffer!
        _RING_STATE["consecutive_failures"] = int(_RING_STATE.get("consecutive_failures", 0)) + 1
        err_msg = f"{mode} 仅收到 {len(inc_bars)}/4 币安行情，保留内存环形缓冲"
        _RING_STATE["last_error"] = err_msg
        return _RING_STATE["raw"], mexc_tk, latency_ms, False, err_msg


def _load_fallback_parquet_bundle(tail_bars: int = 480) -> dict[str, Any]:
    """Offline-only preview bundle using Single Source of Truth `build_feature_matrix_from_base`."""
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
        b_map = {f: sdf[f].to_numpy().astype(np.float64) for f in BASE_1M_FEATURES}
        X = build_feature_matrix_from_base(b_map)
        ret15 = np.zeros(len(cl), dtype=np.float64)
        if len(cl) > 15:
            ret15[15:] = (cl[15:] / np.maximum(cl[:-15], 1e-9) - 1.0) * 10000.0
        wick_asym = ((np.minimum(op, cl) - lo) - (hi - np.maximum(op, cl))) / np.maximum(cl, 1e-9) * 10000.0
        out[sym] = {
            "ts": ts,
            "open": op,
            "high": hi,
            "low": lo,
            "close": cl,
            "ret_5m_bps": b_map["ret_5m_bps"],
            "ret_15m_bps": ret15,
            "rv_15m_bps": b_map["rv_15m_bps"],
            "rv_60m_bps": b_map["rv_60m_bps"],
            "er_60m": b_map["er_60m"],
            "wick_asym": wick_asym,
            "imbalance_5m": b_map["imbalance_5m"],
            "cvd_div_60m": b_map["cvd_div_60m"],
            "perp_premium_z_24h": b_map["perp_premium_z_24h"],
            "cb_prem_z_24h": np.zeros(len(cl), dtype=np.float64),
            "X": X,
        }
    latest_ts = max(int(v["ts"][-1]) for v in out.values())
    return {
        "feed_source": "LOCAL_1M_PARQUET_FALLBACK",
        "is_live_exchange": False,
        "is_fresh": False,
        "feed_health": "OFFLINE_PARQUET",
        "fetch_latency_ms": 0.0,
        "ring_buffer_bars": tail_bars,
        "mexc_live_ok": False,
        "mexc_tickers": {},
        "feed_note": "离线回退模式（加载本地 1m 训练库末端）；联网启动即自动切换为 7 日增量环形缓冲实盘行情。",
        "latest_bar_ms": latest_ts,
        "latest_bar_utc": _utc_iso(latest_ts),
        "symbols": out,
    }


def fetch_live_1m_bundle(force_refresh: bool = False) -> dict[str, Any]:
    """Fetch/update 7-day incremental 1m ring buffer + MEXC live bid1/ask1/spread (cached 8s for UI polls).

    NEVER silently replaces a live buffer with stale yesterday Parquet on a transient timeout!
    """
    with _LIVE_BUNDLE_LOCK:
        now = time.time()
        if (not force_refresh) and _LIVE_BUNDLE_CACHE["data"] is not None and (now - _LIVE_BUNDLE_CACHE["fetched_at"]) < 8.0:
            return _LIVE_BUNDLE_CACHE["data"]

    raw_ring, mexc_tk, latency_ms, live_tick_ok, err_msg = _bootstrap_or_update_ring_buffer()

    if raw_ring is not None and len(raw_ring) == len(HFT_LIVE_SYMBOLS):
        computed = compute_1m_features_single_source(raw_ring, symbols=HFT_LIVE_SYMBOLS)
        if len(computed) == len(HFT_LIVE_SYMBOLS):
            latest_ts = max(int(v["ts"][-1]) for v in computed.values())
            bar_count = min(len(v["ts"]) for v in computed.values())
            now_ms = int(time.time() * 1000)
            age_ms = max(0, now_ms - latest_ts)
            is_fresh = live_tick_ok and (age_ms <= RING_STALE_LIMIT_MS)
            mexc_ok = len(mexc_tk) > 0
            if is_fresh:
                feed_source = "MEXC_BINANCE_1M_LIVE" if mexc_ok else "BINANCE_1M_LIVE"
                feed_health = "LIVE_OK"
                feed_note = (
                    f"已接入 抹茶(MEXC) 实时盘口({len(mexc_tk)}币) + 币安 7日增量环形缓冲({bar_count:,}根 · {latency_ms:.0f}ms) · 17维纯币安特征核(100%训推一致)。"
                    if mexc_ok
                    else f"已接入币安 USDT-M 7日增量环形缓冲({bar_count:,}根 · {latency_ms:.0f}ms) · 17维纯币安特征核(100%训推一致)。"
                )
            elif age_ms <= 900_000:
                feed_source = "LIVE_BUFFER_DEGRADED"
                feed_health = "DEGRADED_RETRY"
                feed_note = f"网络瞬断（{err_msg}），保留 7日内存环形缓冲（延迟 {age_ms // 1000}s），本轮跳过新开仓等待下分钟自动恢复。"
            else:
                feed_source = "LOCAL_RING_CACHE_OFFLINE"
                feed_health = "OFFLINE_CACHE"
                feed_note = f"当前离线（{err_msg or '无法连接币安/抹茶'}），展示本地 8日原始缓存末端（最新 {_utc_iso(latest_ts)}）；联网即无缝接续。"

            bundle = {
                "feed_source": feed_source,
                "is_live_exchange": bool(is_fresh or age_ms <= 900_000),
                "is_fresh": is_fresh,
                "feed_health": feed_health,
                "fetch_latency_ms": latency_ms,
                "ring_buffer_bars": bar_count,
                "mexc_live_ok": mexc_ok,
                "mexc_tickers": mexc_tk,
                "feed_note": feed_note,
                "latest_bar_ms": latest_ts,
                "latest_bar_utc": _utc_iso(latest_ts),
                "symbols": computed,
            }
            with _LIVE_BUNDLE_LOCK:
                _LIVE_BUNDLE_CACHE["fetched_at"] = time.time()
                _LIVE_BUNDLE_CACHE["data"] = bundle
            return bundle

    bundle = _load_fallback_parquet_bundle(tail_bars=480)
    with _LIVE_BUNDLE_LOCK:
        _LIVE_BUNDLE_CACHE["fetched_at"] = time.time()
        _LIVE_BUNDLE_CACHE["data"] = bundle
    return bundle


def _load_champion_artifact(artifact_path: str = "") -> dict[str, Any]:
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
        art["incumbent_cols"] = np.arange(len(ALL_29_FEATURES_LIST), dtype=np.int64)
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
    st.setdefault("cooldown_until_ms", {})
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
    art: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Evaluate ONE Vault Strategy across all 4 symbols on the last completed 1m bar (zero lookahead)."""
    ekind = str(vault_strat.get("engine_kind", "ML_CHAMPION_JOBLIB"))
    v_id = str(vault_strat.get("vault_id", ""))
    v_name = str(vault_strat.get("strategy_name", ""))
    params = vault_strat.get("params", {})
    mexc_tks = bundle.get("mexc_tickers", {})

    if art is None and ekind == "ML_CHAMPION_JOBLIB":
        art = _load_champion_artifact(vault_strat.get("artifact_path", ""))
    elif art is None:
        art = _load_champion_artifact("")

    ml, ms = art["champion_models"]
    cols = np.asarray(art["incumbent_cols"], dtype=np.int64)
    edge_thr = float(art["edge_threshold_bps"])
    exit_prof = str(art["exit_profile"])
    art_ver = str(art.get("version_id", v_id))
    art_n_feats = len(art.get("features", ALL_29_FEATURES_LIST))

    # Compute 4-coin cross-sectional 5m average return for XS_SNAPBACK
    min_len = min(len(bundle["symbols"][s]["ret_5m_bps"]) for s in HFT_LIVE_SYMBOLS)
    mkt_r5 = np.mean([bundle["symbols"][s]["ret_5m_bps"][-min_len:] for s in HFT_LIVE_SYMBOLS], axis=0)

    signals: list[dict[str, Any]] = []
    preds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for sym in HFT_LIVE_SYMBOLS:
        sd = bundle["symbols"][sym]
        X_full = sd["X"]
        n_bars = len(sd["ts"])
        # Compute ML predictions only when schema matches (29 features) or safe subset
        if X_full.shape[1] >= int(np.max(cols)) + 1 and (art_n_feats == X_full.shape[1] or ekind != "ML_CHAMPION_JOBLIB"):
            # Only run ML inference over trailing 420 bars for ultra-fast <5ms live tick!
            tail_n = min(n_bars, 420)
            X_sub = X_full[-tail_n:, :][:, cols]
            pl_tail = np.clip(ml.predict(X_sub), -60.0, 60.0)
            ps_tail = np.clip(ms.predict(X_sub), -60.0, 60.0)
            pl_arr = np.zeros(n_bars, dtype=np.float64)
            ps_arr = np.zeros(n_bars, dtype=np.float64)
            pl_arr[-tail_n:] = pl_tail
            ps_arr[-tail_n:] = ps_tail
        else:
            pl_arr = np.zeros(n_bars, dtype=np.float64)
            ps_arr = np.zeros(n_bars, dtype=np.float64)
        preds_map[sym] = (pl_arr, ps_arr)

        # Evaluate strictly on last COMPLETED 1m bar (-2 when live bar is still forming, -1 offline)
        eval_idx = -2 if (bundle.get("is_fresh") and n_bars >= 2) else -1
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
            tp_b, arm_b, tr_b = 999.0, 999.0, 999.0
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
            metric_line = f"预测毛收益 多 {el:+.1f} · 空 {es:+.1f} bp (门槛 {edge_thr:.1f})"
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
                "strategy_name": v_name or art_ver,
                "engine_kind": ekind,
                "max_hold_min": max_hold,
                "active_champion": art_ver,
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
                "cb_prem_z_24h": 0.0,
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
    """Return (candles, REAL_FORWARD_paper_markers, optional_replay_markers, optional_replay_fills)."""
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

    live_paper_markers: list[dict[str, Any]] = []
    for pos in paper_state.get("open_positions", []):
        if pos.get("symbol") != sym:
            continue
        t_sec = int(pos["entry_time"] // 1000)
        if t_sec >= min_sec:
            is_buy = pos["side"] == "BUY"
            stag = str(pos.get("strategy_id", ""))[-10:]
            live_paper_markers.append(
                {
                    "time": t_sec,
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#00c853" if is_buy else "#ff5252",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"模拟{'买' if is_buy else '卖'}[{stag}] @{pos['entry_price']}",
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


def _mark_paper_state_to_live(
    st: dict[str, Any],
    bundle: dict[str, Any],
    enabled_strats: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    unrl_total = 0.0
    enriched_open: list[dict[str, Any]] = []
    notional = float(st.get("notional_per_trade", 2000.0))
    rt_cost = 2.0 * (float(st.get("fee_oneway_bps", 1.0)) + float(st.get("slip_oneway_bps", 0.3)))
    mexc_tks = bundle.get("mexc_tickers", {})

    # Per-strategy PnL breakdown
    strat_map: dict[str, dict[str, Any]] = {}
    for es in enabled_strats or []:
        strat_map[es["vault_id"]] = {
            "strategy_id": es["vault_id"],
            "strategy_name": es["strategy_name"],
            "holding_label": es.get("holding_label", ""),
            "is_enabled": True,
            "open_count": 0,
            "closed_count": 0,
            "wins": 0,
            "realized_pnl_usd": 0.0,
            "unrealized_pnl_usd": 0.0,
        }

    for pos in st.get("open_positions", []):
        sym = pos["symbol"]
        mtk = mexc_tks.get(sym)
        sd = bundle["symbols"].get(sym)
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
        sid = str(pos.get("strategy_id", "UNKNOWN"))
        if sid not in strat_map:
            strat_map[sid] = {
                "strategy_id": sid,
                "strategy_name": pos.get("strategy_name", sid),
                "holding_label": f"{pos.get('max_hold_min', 120)}m",
                "is_enabled": False,
                "open_count": 0,
                "closed_count": 0,
                "wins": 0,
                "realized_pnl_usd": 0.0,
                "unrealized_pnl_usd": 0.0,
            }
        strat_map[sid]["open_count"] += 1
        strat_map[sid]["unrealized_pnl_usd"] += unrl_usd

        enriched_open.append(
            {
                **pos,
                "live_price": round(live_px, 4),
                "unrealized_bps": round(net_b, 2),
                "unrealized_usd": round(unrl_usd, 2),
                "holding_min": max(0, int((bar_ms - int(pos["entry_time"])) // 60_000)),
            }
        )

    for tr in st.get("closed_trades", []):
        sid = str(tr.get("strategy_id", "UNKNOWN"))
        if sid not in strat_map:
            strat_map[sid] = {
                "strategy_id": sid,
                "strategy_name": tr.get("strategy_name", sid),
                "holding_label": "",
                "is_enabled": False,
                "open_count": 0,
                "closed_count": 0,
                "wins": 0,
                "realized_pnl_usd": 0.0,
                "unrealized_pnl_usd": 0.0,
            }
        strat_map[sid]["closed_count"] += 1
        if float(tr.get("net_bps", 0.0)) > 0:
            strat_map[sid]["wins"] += 1
        strat_map[sid]["realized_pnl_usd"] += float(tr.get("pnl_usd", 0.0))

    per_strategy_summary: list[dict[str, Any]] = []
    for rec in strat_map.values():
        cc = rec["closed_count"]
        per_strategy_summary.append(
            {
                "strategy_id": rec["strategy_id"],
                "strategy_name": rec["strategy_name"],
                "holding_label": rec["holding_label"],
                "is_enabled": rec["is_enabled"],
                "open_count": rec["open_count"],
                "closed_count": cc,
                "win_rate_pct": round(rec["wins"] / cc * 100.0, 1) if cc > 0 else 0.0,
                "realized_pnl_usd": round(rec["realized_pnl_usd"], 2),
                "unrealized_pnl_usd": round(rec["unrealized_pnl_usd"], 2),
                "total_pnl_usd": round(rec["realized_pnl_usd"] + rec["unrealized_pnl_usd"], 2),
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
        "per_strategy_summary": per_strategy_summary,
        "open_positions": enriched_open,
        "closed_trades": st.get("closed_trades", [])[-60:][::-1],
        "audit_log": st.get("audit_log", [])[-30:][::-1],
    }


def tick_live_hft_paper(
    symbol: str = "BTCUSDT",
    fee_oneway_bps: float = 1.0,
    slip_oneway_bps: float = 0.3,
) -> dict[str, Any]:
    """Execute ONE forward real-time paper matching cycle across ALL enabled Vault Strategies in parallel!

    - Tracks independent positions & cooldowns per `(strategy_id, symbol)` so 5m & 2h strategies run side-by-side.
    - NEVER silently evaluates stale fallback Parquet as live signals when live exchange feed is transiently degraded.
    """
    bundle = fetch_live_1m_bundle(force_refresh=True)
    enabled_strats = get_enabled_vault_strategies()

    # Evaluate every enabled strategy in parallel on the shared live feature bundle
    all_eval: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for vs in enabled_strats:
        art = _load_champion_artifact(vs.get("artifact_path", "")) if vs.get("engine_kind") == "ML_CHAMPION_JOBLIB" else None
        sigs, _ = _evaluate_coin_signals(bundle, vs, art)
        all_eval.append((vs, sigs))

    # Build quick lookup for live MEXC book prices per symbol
    ref_sig_by_sym: dict[str, dict[str, Any]] = {}
    if all_eval:
        for s in all_eval[0][1]:
            ref_sig_by_sym[s["symbol"]] = s

    # Guard: if exchange feed is transiently degraded/stale while in live mode, skip opening new trades!
    allow_new_opens = bool(bundle.get("is_fresh")) or (bundle.get("feed_health") == "OFFLINE_PARQUET")

    with _PAPER_LOCK:
        st = _load_paper_state()
        st["fee_oneway_bps"] = fee_oneway_bps
        st["slip_oneway_bps"] = slip_oneway_bps
        notional = float(st.get("notional_per_trade", 2000.0))
        rt_cost = 2.0 * (fee_oneway_bps + slip_oneway_bps)

        still_open: list[dict[str, Any]] = []
        actions_log: list[str] = []

        # 1. Evaluate ALL open forward positions (across all strategies) against latest bar & MEXC exit book
        for pos in st.get("open_positions", []):
            sym = pos["symbol"]
            sd = bundle["symbols"][sym]
            ref_sig = ref_sig_by_sym.get(sym, {})
            bar_ms = int(sd["ts"][-1])
            hi_p = float(sd["high"][-1])
            lo_p = float(sd["low"][-1])
            exit_book_p = (
                float(ref_sig["mexc_bid1"]) if pos["side"] == "BUY" else float(ref_sig["mexc_ask1"])
            ) if ref_sig else float(sd["close"][-1])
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
                pos_sid = str(pos.get("strategy_id", ""))
                st["closed_trades"].append(
                    {
                        "trade_id": pos["position_id"],
                        "strategy_id": pos_sid,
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
                cd_key = f"{pos_sid}:{sym}" if pos_sid else sym
                st["cooldown_until_ms"][cd_key] = bar_ms + cd_min * 60_000
                actions_log.append(f"前向平仓 [{pos.get('strategy_name', pos_sid)}] {sym} {side} ({close_reason}, {net_b:+.1f}bp, ${pnl_usd:+.2f})")
            else:
                pos["peak_bps"] = round(peak_b, 2)
                pos["trail_armed"] = armed
                pos["stop_bps"] = round(stop_b, 2)
                still_open.append(pos)

        st["open_positions"] = still_open
        open_keys = {(str(p.get("strategy_id", "")), p["symbol"]) for p in still_open}

        # 2. Open new forward simulated positions independently per (strategy_id, symbol)
        if allow_new_opens:
            for vs, sigs in all_eval:
                sid = str(vs["vault_id"])
                for sig in sigs:
                    sym = sig["symbol"]
                    if (sid, sym) in open_keys:
                        continue
                    if sig["action"] not in ("BUY", "SELL"):
                        continue
                    bar_ms = int(sig["bar_ms"])
                    cd_key = f"{sid}:{sym}"
                    if bar_ms <= int(st.get("cooldown_until_ms", {}).get(cd_key, -1)):
                        continue

                    exec_px = float(sig["mexc_ask1"]) if sig["action"] == "BUY" else float(sig["mexc_bid1"])
                    venue = "MEXC_LIVE_BOOK_SIM" if sig["mexc_live"] else ("BINANCE_LIVE_SIM" if bundle["is_live_exchange"] else "PARQUET_FALLBACK_SIM")
                    pid = f"FWD_{uuid.uuid4().hex[:8]}"
                    st["open_positions"].append(
                        {
                            "position_id": pid,
                            "strategy_id": sid,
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
                    open_keys.add((sid, sym))
                    actions_log.append(f"前向开仓 [{sig['strategy_name']}] {sym} {sig['action']} @ {exec_px:.4f}")
        else:
            actions_log.append("网络瞬断/缓存延迟，本轮跳过新开仓（保留7日实盘缓冲）")

        now_iso = _utc_iso(int(time.time() * 1000))
        st["last_tick_utc"] = now_iso
        st["tick_count"] = int(st.get("tick_count", 0)) + 1

        # Build concise multi-strategy summary for audit log
        top_parts: list[str] = []
        for vs, sigs in all_eval:
            best_c = max(sigs, key=lambda c: c["pred_edge_bps"])
            short_lbl = vs.get("holding_label", "") or vs["vault_id"][-10:]
            top_parts.append(f"[{short_lbl}] {best_c['symbol']} {best_c['metric_line']}")
        enabled_names = " + ".join(vs["strategy_name"] for vs in enabled_strats)

        st["audit_log"].append(
            {
                "ts_utc": now_iso.replace("T", " "),
                "bar_utc": bundle["latest_bar_utc"][11:16],
                "strategy_id": ",".join(vs["vault_id"] for vs in enabled_strats),
                "strategy_name": f"并行 {len(enabled_strats)} 套 · {enabled_names}",
                "feed": f"{bundle['feed_source']} ({bundle.get('fetch_latency_ms', 0):.0f}ms)",
                "top_signal": " | ".join(top_parts[:2]),
                "result": " | ".join(actions_log) if actions_log else f"并行巡检 {len(enabled_strats)} 套策略通过：无达标信号，空仓等待",
            }
        )
        st["audit_log"] = st["audit_log"][-60:]
        _save_paper_state(st)

    res = get_live_hft_monitor(symbol=symbol, force_refresh=False)
    res["tick_actions"] = actions_log or [f"前向并行巡检完成 ({len(enabled_strats)} 套策略)：当前 4 币种暂无达标信号，空仓等待"]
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
    """24/7 Forward Live Paper Trading Daemon (ticks every 60s on 7-day incremental ring buffer across ALL enabled strategies)."""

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
    """Return live 1m candlesticks, multi-strategy parallel signals, ring-buffer health, and forward paper ledger."""
    use_sym = symbol if symbol in HFT_LIVE_SYMBOLS else "BTCUSDT"
    bundle = fetch_live_1m_bundle(force_refresh=force_refresh)
    vault_data = ensure_vault_seeded(refresh_rules=False)
    vault_strat = get_active_vault_strategy()
    enabled_strats = get_enabled_vault_strategies()

    art = _load_champion_artifact(vault_strat.get("artifact_path", ""))
    coin_signals, preds_map = _evaluate_coin_signals(bundle, vault_strat, art)

    # Also summarize every enabled strategy's top current signal for multi-strategy monitoring
    parallel_signals: list[dict[str, Any]] = []
    for vs in enabled_strats:
        if vs["vault_id"] == vault_strat["vault_id"]:
            vs_sigs = coin_signals
        else:
            vs_art = _load_champion_artifact(vs.get("artifact_path", "")) if vs.get("engine_kind") == "ML_CHAMPION_JOBLIB" else art
            vs_sigs, _ = _evaluate_coin_signals(bundle, vs, vs_art)
        top_c = max(vs_sigs, key=lambda c: c["pred_edge_bps"])
        trig_list = [f"{c['symbol']}:{c['action']}" for c in vs_sigs if c["action"] in ("BUY", "SELL")]
        parallel_signals.append(
            {
                "vault_id": vs["vault_id"],
                "strategy_name": vs["strategy_name"],
                "holding_label": vs.get("holding_label", ""),
                "engine_kind": vs.get("engine_kind", ""),
                "top_symbol": top_c["symbol"],
                "top_metric_line": top_c["metric_line"],
                "triggered": trig_list,
                "status_text": f"触发 {', '.join(trig_list)}" if trig_list else "监控中 · 暂无达标",
            }
        )

    with _PAPER_LOCK:
        st = _load_paper_state()
        paper_view = _mark_paper_state_to_live(st, bundle, enabled_strats=enabled_strats)
        candles, live_paper_markers, replay_markers, replay_fills = _build_candles_and_separated_markers(
            use_sym, bundle, art, preds_map, st, window_bars=360
        )

    return {
        "selected_symbol": use_sym,
        "available_symbols": HFT_LIVE_SYMBOLS,
        "feed_source": bundle["feed_source"],
        "is_live_exchange": bundle["is_live_exchange"],
        "is_fresh": bundle.get("is_fresh", False),
        "feed_health": bundle.get("feed_health", "UNKNOWN"),
        "fetch_latency_ms": bundle.get("fetch_latency_ms", 0.0),
        "ring_buffer_bars": bundle.get("ring_buffer_bars", 0),
        "mexc_live_ok": bundle.get("mexc_live_ok", False),
        "feed_note": bundle["feed_note"],
        "latest_bar_ms": bundle["latest_bar_ms"],
        "latest_bar_utc": bundle["latest_bar_utc"],
        "active_strategy": vault_strat,
        "enabled_strategies": enabled_strats,
        "parallel_signals": parallel_signals,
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
