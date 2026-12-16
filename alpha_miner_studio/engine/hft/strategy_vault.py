from __future__ import annotations

import datetime as dt
import json
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from engine.hft.live_data_sync import get_active_1m_training_parquet
from engine.registry.store import STUDIO_ROOT

VAULT_DIR = STUDIO_ROOT / "storage" / "models" / "hft_evolver"
VAULT_ARTIFACTS_DIR = VAULT_DIR / "vault_artifacts"
VAULT_JSON_PATH = VAULT_DIR / "strategy_vault.json"

_VAULT_LOCK = threading.Lock()


def _now_utc_str() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _calc_rule_stats(rets: np.ndarray, days: float, rt_cost: float) -> dict[str, Any]:
    net = rets - rt_cost
    n = len(net)
    if n < 5:
        return {
            "trades": n, "trades_per_day": 0.0, "avg_gross_bps": 0.0, "avg_net_bps": 0.0,
            "win_rate_pct": 0.0, "payoff_ratio": 0.0, "profit_factor": 0.0,
            "return_pct": 0.0, "ann_return_pct": 0.0, "max_dd_pct": 0.0, "ann_sharpe": 0.0,
        }
    g = float(np.mean(rets))
    m = float(np.mean(net))
    sd = float(np.std(net, ddof=1)) + 1e-9
    w = net[net > 0]
    l = net[net < 0]
    wr = len(w) / n * 100.0
    po = (float(np.mean(w)) / max(abs(float(np.mean(l))), 1e-6)) if len(l) and len(w) else 0.0
    pf = float(np.sum(w) / max(abs(np.sum(l)), 1e-6)) if len(l) else 9.9
    eq = 10_000.0 + np.cumsum(2_000.0 * net / 10_000.0)
    pk = np.maximum.accumulate(np.insert(eq, 0, 10_000.0))[1:]
    dd = float(np.max((pk - eq) / pk) * 100.0)
    ret_pct = (eq[-1] - 10_000.0) / 100.0
    tpd = n / max(days, 1.0)
    sh = (m / sd) * np.sqrt(tpd * 365.0)
    return {
        "trades": n,
        "trades_per_day": round(tpd, 1),
        "avg_gross_bps": round(g, 2),
        "avg_net_bps": round(m, 2),
        "win_rate_pct": round(wr, 1),
        "payoff_ratio": round(po, 2),
        "profit_factor": round(pf, 2),
        "return_pct": round(ret_pct, 2),
        "ann_return_pct": round(ret_pct * 365.0 / max(days, 1.0), 1),
        "max_dd_pct": round(dd, 2),
        "ann_sharpe": round(sh, 2),
    }


def evaluate_5m_10m_rule_strategies() -> list[dict[str, Any]]:
    """Backtest our 3 verified zero-ML 5m/10m microstructure strategies on the active 1m data lake (Days 30..end Blind OOS)."""
    parquet_path = get_active_1m_training_parquet()
    df = pl.read_parquet(
        parquet_path,
        columns=["timestamp", "symbol", "open", "high", "low", "close", "ret_5m_bps", "rv_15m_bps", "rv_60m_bps", "er_60m"],
    ).sort(["symbol", "timestamp"])
    syms = sorted(df["symbol"].unique().to_list())
    common_ts = sorted(set.intersection(*(set(df.filter(pl.col("symbol") == s)["timestamp"].to_list()) for s in syms)))
    ts = np.array(common_ts, dtype=np.int64)
    n = len(ts)
    split = 30 * 1440
    oos_days = max((ts[-20] - ts[split]) / 86_400_000.0, 1.0)
    now_str = _now_utc_str()

    data: dict[str, dict[str, np.ndarray]] = {}
    for s in syms:
        sdf = df.filter((pl.col("symbol") == s) & pl.col("timestamp").is_in(common_ts)).sort("timestamp")
        op = sdf["open"].to_numpy().astype(float)
        hi = sdf["high"].to_numpy().astype(float)
        lo = sdf["low"].to_numpy().astype(float)
        cl = sdf["close"].to_numpy().astype(float)
        wa = ((np.minimum(op, cl) - lo) - (hi - np.maximum(op, cl))) / np.maximum(cl, 1e-9) * 10000.0
        data[s] = {
            "op": op,
            "r5": sdf["ret_5m_bps"].to_numpy().astype(float),
            "rv15": np.maximum(sdf["rv_15m_bps"].to_numpy().astype(float), 3.0),
            "rv60": sdf["rv_60m_bps"].to_numpy().astype(float),
            "er60": sdf["er_60m"].to_numpy().astype(float),
            "wa": wa,
        }
    mkt_r5 = np.mean([data[s]["r5"] for s in syms], axis=0)

    specs = [
        {
            "vault_id": "VAULT_HFT_5M_WICK_ABSORB",
            "strategy_name": "5分钟高波插针流动性吸收反转 (HFT_5M_WICK_ABSORB)",
            "strategy_type": "5分钟微结构规则",
            "engine_kind": "RULE_5M_WICK_ABSORB",
            "holding_label": "5分钟",
            "fee_tier_best": "抹茶 0.0bp Maker (主力)",
            "desc": "零ML物理微结构策略：rv60>=35bp & er60<0.40 震荡态下，捕捉5m急跌/急拉(>=25bp, |z|>=2.2)伴随长上下影线(>=5bp)吸收反转，严格持有5m平仓，4个自然月全正。",
            "params": {"hold_min": 5, "min_r5_bps": 25.0, "min_z": 2.2, "min_wick_bps": 5.0, "min_rv60_bps": 35.0, "max_er60": 0.40, "catastrophe_sl_mult": 4.0},
        },
        {
            "vault_id": "VAULT_HFT_5M_XS_SNAPBACK",
            "strategy_name": "5分钟跨币相对超涨超跌回归 (HFT_5M_XS_SNAPBACK)",
            "strategy_type": "5分钟跨币套利",
            "engine_kind": "RULE_5M_XS_SNAPBACK",
            "holding_label": "5分钟",
            "fee_tier_best": "抹茶 0.0bp Maker / 1.0bp Taker",
            "desc": "4币种(BTC/ETH/SOL/BNB)5分钟相对大盘超涨超跌 |rel5_z|>=2.2 时反向回归，极低回撤、高胜率补充 Alpha。",
            "params": {"hold_min": 5, "min_rel_z": 2.2, "catastrophe_sl_mult": 4.0},
        },
        {
            "vault_id": "VAULT_HFT_10M_HIGH_VOL",
            "strategy_name": "10分钟高波插针吸收反转 (HFT_10M_HIGH_VOL)",
            "strategy_type": "10分钟微结构规则",
            "engine_kind": "RULE_10M_HIGH_VOL",
            "holding_label": "10分钟",
            "fee_tier_best": "抹茶 1.0bp Taker / 0.0bp Maker",
            "desc": "高波动行情(rv60>=45bp)下捕捉5m急扫单+影线吸收后的10分钟深幅修复，单笔毛收益高，1bp Taker仍具厚安全垫。",
            "params": {"hold_min": 10, "min_r5_bps": 25.0, "min_z": 2.2, "min_wick_bps": 5.0, "min_rv60_bps": 45.0, "max_er60": 1.0, "catastrophe_sl_mult": 4.0},
        },
    ]

    out_records: list[dict[str, Any]] = []
    for sp in specs:
        p = sp["params"]
        H = int(p["hold_min"])
        oos_rets: list[float] = []
        by_m: dict[str, list[float]] = {}
        for s in syms:
            d = data[s]
            i = split
            while i < n - H - 5:
                side = 0
                if sp["engine_kind"] == "RULE_5M_XS_SNAPBACK":
                    rel_z = (d["r5"][i] - mkt_r5[i]) / max(d["rv15"][i] / np.sqrt(3.0), 2.0)
                    if rel_z >= p["min_rel_z"]:
                        side = -1
                    elif rel_z <= -p["min_rel_z"]:
                        side = 1
                else:
                    if d["rv60"][i] >= p["min_rv60_bps"] and d["er60"][i] <= p["max_er60"]:
                        r5_z = d["r5"][i] / max(d["rv15"][i] / np.sqrt(3.0), 3.0)
                        if r5_z <= -p["min_z"] and d["r5"][i] <= -p["min_r5_bps"] and d["wa"][i] >= p["min_wick_bps"]:
                            side = 1
                        elif r5_z >= p["min_z"] and d["r5"][i] >= p["min_r5_bps"] and d["wa"][i] <= -p["min_wick_bps"]:
                            side = -1
                if side != 0:
                    gr = (d["op"][i + 1 + H] / d["op"][i + 1] - 1.0) * 10000.0 * side
                    oos_rets.append(float(gr))
                    ym = dt.datetime.fromtimestamp(int(ts[i]) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m")
                    by_m.setdefault(ym, []).append(float(gr))
                    i += H
                else:
                    i += 1

        ra = np.array(oos_rets, dtype=np.float64)
        st_mk = _calc_rule_stats(ra, oos_days, rt_cost=0.2)   # MEXC 0.0bp Maker + 0.1bp slip
        st_1b = _calc_rule_stats(ra, oos_days, rt_cost=2.6)   # MEXC 1.0bp Taker + 0.3bp slip
        monthly = {k: round(float(np.mean(v)), 2) for k, v in sorted(by_m.items())}

        out_records.append(
            {
                "vault_id": sp["vault_id"],
                "created_at_utc": now_str,
                "strategy_name": sp["strategy_name"],
                "strategy_type": sp["strategy_type"],
                "engine_kind": sp["engine_kind"],
                "holding_label": sp["holding_label"],
                "fee_tier_best": sp["fee_tier_best"],
                "source_round": "1.17亿笔逐笔逆向分析 + 91.5天扩样验证",
                "desc": sp["desc"],
                "params": p,
                "artifact_path": "",
                "oos_metrics": {
                    "oos_days": round(oos_days, 1),
                    "trades": st_mk["trades"],
                    "trades_per_day": st_mk["trades_per_day"],
                    "win_rate_pct": st_mk["win_rate_pct"],
                    "payoff_ratio": st_mk["payoff_ratio"],
                    "avg_gross_bps": st_mk["avg_gross_bps"],
                    "net_maker_0bp": st_mk["avg_net_bps"],
                    "sharpe_maker_0bp": st_mk["ann_sharpe"],
                    "ann_maker_0bp_pct": st_mk["ann_return_pct"],
                    "net_taker_1bp": st_1b["avg_net_bps"],
                    "sharpe_taker_1bp": st_1b["ann_sharpe"],
                    "ann_taker_1bp_pct": st_1b["ann_return_pct"],
                    "profit_factor_1bp": st_1b["profit_factor"],
                    "max_dd_pct": st_1b["max_dd_pct"],
                    "monthly_gross_bps": monthly,
                },
            }
        )
    return out_records


def _load_vault_raw() -> dict[str, Any]:
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if not VAULT_JSON_PATH.exists():
        return {"active_vault_id": "", "strategies": []}
    return json.loads(VAULT_JSON_PATH.read_text(encoding="utf-8"))


def _save_vault_raw(data: dict[str, Any]) -> None:
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def archive_ml_champion_to_vault(
    summary: dict[str, Any],
    champion_joblib_path: Path,
) -> dict[str, Any] | None:
    """Permanently archive a profitable ML Champion into Strategy Vault WITHOUT deleting any previously saved winners!"""
    eo = summary.get("evolving_oos", {})
    mo = summary.get("mexc_maker_0bp_oos", eo)
    # Stable Profitable Gate: must have meaningful trade count, positive net return, PF >= 1.05, DD <= 7%, Sharpe >= 0.8
    is_profitable = (
        int(eo.get("trades", 0)) >= 40
        and float(eo.get("avg_net_bps", -1.0)) > 0.0
        and float(eo.get("profit_factor", 0.0)) >= 1.05
        and float(eo.get("max_dd_pct", 99.0)) <= 7.0
        and float(eo.get("ann_sharpe", -9.0)) >= 0.8
    )
    if not is_profitable or not champion_joblib_path.exists():
        return None

    champ_name = str(summary.get("active_champion", "CHAMP_ML"))
    src_dir = str(summary.get("active_champion_source", ""))
    fee_bp = float(summary.get("fee_oneway_bps", 1.0))
    edge_bp = float(summary.get("edge_threshold_bps", 15.6))
    ts_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M")
    # Fingerprint so re-running the exact same model on same data updates cleanly while genuinely new winners are preserved!
    sig_key = f"{champ_name}_{fee_bp:.1f}bp_{edge_bp:.1f}edge_{eo.get('trades')}_{eo.get('avg_net_bps')}"

    with _VAULT_LOCK:
        vault = _load_vault_raw()
        existing = next((s for s in vault["strategies"] if s.get("fingerprint") == sig_key), None)
        if existing is not None:
            return existing

        vid = f"VAULT_ML_{champ_name}_{ts_tag}"
        dest_art = VAULT_ARTIFACTS_DIR / f"{vid}.joblib"
        shutil.copy2(champion_joblib_path, dest_art)

        rec = {
            "vault_id": vid,
            "fingerprint": sig_key,
            "created_at_utc": _now_utc_str(),
            "strategy_name": f"2小时高安全垫进化冠军 · {champ_name}",
            "strategy_type": "2小时黑盒自进化",
            "engine_kind": "ML_CHAMPION_JOBLIB",
            "holding_label": "≤120分钟",
            "fee_tier_best": f"抹茶 {fee_bp:.1f}bp Taker / 0.0bp Maker",
            "source_round": str(summary.get("eval_span", "10方向自进化盲测")),
            "desc": f"由 10 方向并发自进化竞技场晋级保留（源方向 {src_dir}），3种子Bagging毛收益目标 + 宏观防插针门控，永久归档留存不被后续重训删除。",
            "params": {
                "active_champion": champ_name,
                "source_direction": src_dir,
                "fee_oneway_bps": fee_bp,
                "edge_threshold_bps": edge_bp,
                "hold_min": 120,
            },
            "artifact_path": f"storage/models/hft_evolver/vault_artifacts/{vid}.joblib",
            "oos_metrics": {
                "oos_days": 61.5,
                "trades": int(eo.get("trades", 0)),
                "trades_per_day": float(eo.get("trades_per_day", 0.0)),
                "win_rate_pct": float(eo.get("win_rate_pct", 0.0)),
                "payoff_ratio": float(eo.get("payoff_ratio", 0.0)),
                "avg_gross_bps": float(eo.get("avg_gross_bps", eo.get("avg_net_bps", 0.0))),
                "net_maker_0bp": float(mo.get("avg_net_bps", eo.get("avg_net_bps", 0.0))),
                "sharpe_maker_0bp": float(mo.get("ann_sharpe", eo.get("ann_sharpe", 0.0))),
                "ann_maker_0bp_pct": float(mo.get("annualized_return_pct", eo.get("annualized_return_pct", 0.0))),
                "net_taker_1bp": float(eo.get("avg_net_bps", 0.0)),
                "sharpe_taker_1bp": float(eo.get("ann_sharpe", 0.0)),
                "ann_taker_1bp_pct": float(eo.get("annualized_return_pct", 0.0)),
                "profit_factor_1bp": float(eo.get("profit_factor", 0.0)),
                "max_dd_pct": float(eo.get("max_dd_pct", 0.0)),
                "monthly_gross_bps": {},
            },
        }
        # Prepend newest winner while preserving ALL previous winners!
        vault["strategies"].insert(0, rec)
        if not vault.get("active_vault_id"):
            vault["active_vault_id"] = vid
        _save_vault_raw(vault)
        return rec


def ensure_vault_seeded(refresh_rules: bool = False) -> dict[str, Any]:
    """Ensure the Strategy Vault contains our verified 5m/10m rule strategies AND any archived ML Champions (never deleting old winners!)."""
    with _VAULT_LOCK:
        vault = _load_vault_raw()
        by_id = {s["vault_id"]: s for s in vault["strategies"]}
        need_rules = refresh_rules or ("VAULT_HFT_5M_WICK_ABSORB" not in by_id)

    if need_rules:
        rule_recs = evaluate_5m_10m_rule_strategies()
        with _VAULT_LOCK:
            vault = _load_vault_raw()
            by_id = {s["vault_id"]: s for s in vault["strategies"]}
            for r in rule_recs:
                vid = r["vault_id"]
                if vid in by_id:
                    # Preserve original created_at_utc, update latest metrics cleanly
                    r["created_at_utc"] = by_id[vid].get("created_at_utc", r["created_at_utc"])
                    idx = next(i for i, x in enumerate(vault["strategies"]) if x["vault_id"] == vid)
                    vault["strategies"][idx] = r
                else:
                    vault["strategies"].append(r)
            if not vault.get("active_vault_id"):
                vault["active_vault_id"] = "VAULT_HFT_5M_WICK_ABSORB"
            _save_vault_raw(vault)

    # Also ensure latest ML Champion summary is archived if profitable and not yet in vault
    summary_path = VAULT_DIR / "hft_evolver_summary.json"
    champ_path = VAULT_DIR / "champion_latest.joblib"
    if summary_path.exists() and champ_path.exists():
        try:
            sm = json.loads(summary_path.read_text(encoding="utf-8"))
            archive_ml_champion_to_vault(sm, champ_path)
        except Exception:
            pass

    return get_strategy_vault()


def get_strategy_vault() -> dict[str, Any]:
    with _VAULT_LOCK:
        vault = _load_vault_raw()
        active_id = vault.get("active_vault_id", "")
        strats = vault.get("strategies", [])
        if strats and not any(s["vault_id"] == active_id for s in strats):
            active_id = strats[0]["vault_id"]
            vault["active_vault_id"] = active_id
            _save_vault_raw(vault)
        enriched = [{**s, "is_active": s["vault_id"] == active_id} for s in strats]
        return {
            "active_vault_id": active_id,
            "total_saved": len(enriched),
            "strategies": enriched,
        }


def get_active_vault_strategy() -> dict[str, Any]:
    v = ensure_vault_seeded(refresh_rules=False)
    active_id = v["active_vault_id"]
    for s in v["strategies"]:
        if s["vault_id"] == active_id:
            return s
    return v["strategies"][0]


def select_vault_strategy(vault_id: str) -> dict[str, Any]:
    with _VAULT_LOCK:
        vault = _load_vault_raw()
        if not any(s["vault_id"] == vault_id for s in vault.get("strategies", [])):
            raise KeyError(f"Vault strategy {vault_id} not found")
        vault["active_vault_id"] = vault_id
        _save_vault_raw(vault)
    return get_strategy_vault()
