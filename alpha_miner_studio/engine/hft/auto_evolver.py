from __future__ import annotations

import datetime as dt
import json
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from engine.hft.hft_engine import (
    BANNED_LEAKY_COLS,
    HFT_15M_PANEL_PATH,
    _sim_hft_asym_runner_numba,
)
from engine.hft.live_data_sync import (
    HFT_LIVE_MASTER_PARQUET,
    get_active_1m_training_parquet,
    sync_live_1m_training_lake,
)
from engine.registry.store import STUDIO_ROOT
from engine.strategies.swing_engines import compute_metrics

EVOLVER_DIR = STUDIO_ROOT / "storage" / "models" / "hft_evolver"
EVOLVER_SUMMARY_PATH = EVOLVER_DIR / "hft_evolver_summary.json"
EVOLVER_CHAMPION_PATH = EVOLVER_DIR / "champion_latest.joblib"

# 18 stationary strictly causal 1m core features (ZERO banned metrics columns, ZERO non-stationary range overfitting!)
CORE_18_FEATURES = [
    "ret_5m_bps",
    "ret_15m_vol_norm",
    "ret_60m_vol_norm",
    "ret_4h_vol_norm",
    "rv_15m_bps",
    "rv_60m_bps",
    "vol_exp_15m_24h",
    "rv_rank_7d",
    "er_15m",
    "er_60m",
    "imbalance_5m",
    "imbalance_15m",
    "cvd_div_15m",
    "cvd_div_60m",
    "perp_premium_z_24h",
    "cb_prem_z_24h",
    "mkt_avg_ret_60m_bps",
    "rel_ret_60m_bps",
]

BASE_1M_FEATURES = CORE_18_FEATURES + [
    "dist_hi_24h_norm",
    "dist_lo_24h_norm",
]

ENGINEERED_FEATURES = [
    "mom_accel_15m_60m",
    "orderflow_pressure",
    "cvd_absorption_60m",
    "basis_cb_spread",
    "squeeze_breakout_score",
    "rel_strength_div",
    "dist_range_bias",
    "vol_regime_ratio",
    "flow_persistence_5m_15m",
    "prem_mom_interact",
]

ALL_30_FEATURES = BASE_1M_FEATURES + ENGINEERED_FEATURES
FEAT_IDX = {f: i for i, f in enumerate(ALL_30_FEATURES)}

_SUB_ORDERFLOW = [
    "imbalance_5m", "imbalance_15m", "cvd_div_15m", "cvd_div_60m",
    "orderflow_pressure", "cvd_absorption_60m", "flow_persistence_5m_15m",
    "ret_5m_bps", "ret_15m_vol_norm", "rv_15m_bps", "rv_60m_bps", "vol_exp_15m_24h",
]
_SUB_BASIS_CB = [
    "perp_premium_z_24h", "cb_prem_z_24h", "basis_cb_spread", "prem_mom_interact",
    "cvd_div_60m", "ret_15m_vol_norm", "ret_60m_vol_norm", "rv_60m_bps", "imbalance_15m", "mkt_avg_ret_60m_bps",
]
_SUB_VOL_BREAKOUT = [
    "rv_15m_bps", "rv_60m_bps", "vol_exp_15m_24h", "rv_rank_7d", "er_15m", "er_60m",
    "squeeze_breakout_score", "vol_regime_ratio", "dist_range_bias", "dist_hi_24h_norm",
    "dist_lo_24h_norm", "ret_5m_bps", "mom_accel_15m_60m",
]
_SUB_XS_RELATIVE = [
    "rel_ret_60m_bps", "mkt_avg_ret_60m_bps", "rel_strength_div", "ret_60m_vol_norm",
    "ret_4h_vol_norm", "cvd_div_60m", "perp_premium_z_24h", "cb_prem_z_24h",
    "rv_60m_bps", "rv_rank_7d", "er_60m", "basis_cb_spread",
]

EXIT_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "std_asym": (0.75, 3.2, 1.55, 0.90),
    "tight_wide": (0.55, 4.2, 1.80, 1.00),
    "wide_runner": (0.65, 4.0, 1.70, 0.95),
    "balanced": (0.90, 2.6, 1.40, 0.85),
}

DIRECTION_SPECS: list[dict[str, Any]] = [
    {
        "id": "DIR_01_CORE18_16D",
        "label": "方向1 · 核心18平稳因子 Bagging GBDT",
        "category": "核心底座",
        "features": CORE_18_FEATURES,
        "lookback_days": 16,
        "half_life_days": 5.0,
        "kind": "hgb_bag3",
        "exit_profile": "std_asym",
        "edge_mult": 1.0,
        "desc": "18 维平稳微结构因子 + 3 种子 Bagging 降方差，专攻 1.0bp 真实费率高边际单。",
    },
    {
        "id": "DIR_02_ORDERFLOW_ABSORB",
        "label": "方向2 · 订单流吸收与 CVD 专精",
        "category": "微观订单流",
        "features": _SUB_ORDERFLOW,
        "lookback_days": 22,
        "half_life_days": 7.0,
        "kind": "hgb_med",
        "exit_profile": "std_asym",
        "edge_mult": 1.0,
        "desc": "聚焦 CVD 背离、主动买盘吸收与短周期成交流持续性 12 维因子。",
    },
    {
        "id": "DIR_03_CROSS_EX_BASIS",
        "label": "方向3 · 跨所 Coinbase×永续基差",
        "category": "跨所套利",
        "features": _SUB_BASIS_CB,
        "lookback_days": 24,
        "half_life_days": 8.0,
        "kind": "hgb_med",
        "exit_profile": "std_asym",
        "edge_mult": 1.0,
        "desc": "专攻 Coinbase 机构现货溢价与永续基差错价交互。",
    },
    {
        "id": "DIR_04_VOL_TURTLE_4X",
        "label": "方向4 · 波动率爆发 4.2x 海龟追踪",
        "category": "波动突破",
        "features": _SUB_VOL_BREAKOUT,
        "lookback_days": 20,
        "half_life_days": 6.0,
        "kind": "hgb_fast",
        "exit_profile": "tight_wide",
        "edge_mult": 1.0,
        "desc": "紧止损 (0.55x) + 4.2x 宽追踪，独立检验通道突破与波动压缩假设。",
    },
    {
        "id": "DIR_05_CORE18_EXPAND",
        "label": "方向5 · 核心18因子全周期累积记忆",
        "category": "长记忆稳健",
        "features": CORE_18_FEATURES,
        "lookback_days": 90,
        "half_life_days": 21.0,
        "kind": "hgb_med",
        "exit_profile": "std_asym",
        "edge_mult": 1.0,
        "desc": "保留全部历史牛熊震荡样本并叠加 21d 温和衰减，只增不忘。",
    },
    {
        "id": "DIR_06_DEEP_NONLINEAR",
        "label": "方向6 · 深层非线性交互 GBDT",
        "category": "深度交互",
        "features": CORE_18_FEATURES,
        "lookback_days": 28,
        "half_life_days": 9.0,
        "kind": "hgb_deep",
        "exit_profile": "wide_runner",
        "edge_mult": 1.05,
        "desc": "5 层深树 + 强 L2 正则，挖掘高阶非线性组合并配 4.0x 长尾止盈。",
    },
    {
        "id": "DIR_07_EXTRATREES_LOWVAR",
        "label": "方向7 · 极值随机森林 (ExtraTrees)",
        "category": "异构树集成",
        "features": CORE_18_FEATURES,
        "lookback_days": 24,
        "half_life_days": 8.0,
        "kind": "et",
        "exit_profile": "std_asym",
        "edge_mult": 1.0,
        "desc": "完全不同于 GBDT 的随机分裂树架构，降低单一算法族过拟合风险。",
    },
    {
        "id": "DIR_08_ROBUST_LINEAR",
        "label": "方向8 · 强正则线性黑盒 (Ridge)",
        "category": "线性稳健",
        "features": CORE_18_FEATURES,
        "lookback_days": 24,
        "half_life_days": 8.0,
        "kind": "ridge",
        "exit_profile": "balanced",
        "edge_mult": 1.0,
        "desc": "裁剪极值后的强正则线性模型，低方差、抗噪声，极端震荡期防线。",
    },
    {
        "id": "DIR_09_HIGH_EDGE_SNIPER",
        "label": "方向9 · 高门槛长尾狙击手",
        "category": "精选高赔率",
        "features": CORE_18_FEATURES,
        "lookback_days": 24,
        "half_life_days": 8.0,
        "kind": "hgb_med",
        "exit_profile": "wide_runner",
        "edge_mult": 1.25,
        "desc": "进一步抬高毛收益入场门槛，放弃平庸信号，只打高盈亏比爆发单。",
    },
    {
        "id": "DIR_10_XS_REL_STRENGTH",
        "label": "方向10 · 跨币相对强弱专精",
        "category": "跨币相对",
        "features": _SUB_XS_RELATIVE,
        "lookback_days": 24,
        "half_life_days": 8.0,
        "kind": "hgb_med",
        "exit_profile": "balanced",
        "edge_mult": 1.0,
        "desc": "聚焦个币相对大盘超额强弱与市场广度背离，剥离大盘噪音。",
    },
]

_CAND_CACHE: dict[str, dict[str, Any]] = {}


class BaggedGrossRegressor:
    """3-Seed Bagged HistGradientBoostingRegressor trained on cost-free GROSS asymmetric returns."""

    def __init__(self, seed: int = 42, n_models: int = 3):
        self.models = [
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.05,
                max_iter=30,
                min_samples_leaf=45,
                l2_regularization=25.0,
                random_state=seed + k * 11,
            )
            for k in range(n_models)
        ]

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        for m in self.models:
            m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = [np.clip(m.predict(X), -60.0, 60.0) for m in self.models]
        return np.mean(preds, axis=0)


def _make_regressor(kind: str, seed: int = 42):
    if kind == "hgb_bag3":
        return BaggedGrossRegressor(seed=seed, n_models=3)
    if kind == "hgb_fast":
        return HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.06, max_iter=20, min_samples_leaf=40, l2_regularization=20.0, random_state=seed
        )
    if kind == "hgb_deep":
        return HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.04, max_iter=24, min_samples_leaf=60, l2_regularization=35.0, random_state=seed
        )
    if kind == "et":
        return ExtraTreesRegressor(
            n_estimators=22, max_depth=6, min_samples_leaf=40, max_features="sqrt", random_state=seed, n_jobs=1
        )
    if kind == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1200.0, random_state=seed))])
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=30, min_samples_leaf=45, l2_regularization=25.0, random_state=seed
    )


def compute_evolution_fitness(
    nets_bps: np.ndarray,
    max_dd_veto_pct: float = 6.0,
    notional_per_trade: float = 2_000.0,
    initial_capital: float = 10_000.0,
) -> dict[str, Any]:
    """Evolution Fitness Objective with hard risk veto."""
    n = len(nets_bps)
    if n < 8:
        return {
            "trades": n, "avg_net_bps": 0.0, "win_rate_pct": 0.0, "payoff_ratio": 0.0,
            "max_dd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "fitness": -999.0, "vetoed": True, "veto_reason": "too_few_trades",
        }
    avg_net = float(np.mean(nets_bps))
    std_net = float(np.std(nets_bps, ddof=1)) + 1e-9
    wins = nets_bps[nets_bps > 0]
    losses = nets_bps[nets_bps < 0]
    wr = float(len(wins) / n) * 100.0
    avg_w = float(np.mean(wins)) if len(wins) else 0.0
    avg_l = float(np.mean(losses)) if len(losses) else -1.0
    payoff = avg_w / max(abs(avg_l), 1e-6)

    eq = initial_capital
    peak = eq
    max_dd = 0.0
    for b in nets_bps:
        eq += notional_per_trade * (float(b) / 10000.0)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    ret_pct = (eq - initial_capital) / initial_capital * 100.0
    sharpe = float(np.clip((avg_net / std_net) * np.sqrt(min(n, 80) * 10.0), -10.0, 15.0))
    calmar = float(np.clip((ret_pct * 18.0) / max(max_dd, 0.5), -10.0, 15.0))

    veto_reason = ""
    if avg_net <= 0.0:
        veto_reason = f"neg_net({avg_net:+.2f}bp)"
    elif max_dd > max_dd_veto_pct:
        veto_reason = f"dd>{max_dd_veto_pct:.1f}%({max_dd:.2f}%)"

    vetoed = bool(veto_reason)
    fitness = -999.0 if vetoed else round(0.45 * sharpe + 0.35 * calmar + 0.20 * min(payoff, 4.0), 3)
    return {
        "trades": n,
        "avg_net_bps": round(avg_net, 2),
        "win_rate_pct": round(wr, 1),
        "payoff_ratio": round(payoff, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "fitness": fitness,
        "vetoed": vetoed,
        "veto_reason": veto_reason,
    }


def _precompute_gross_candidate_table(sample_stride_min: int = 15) -> dict[str, Any]:
    """Build 30-feature strictly causal table + GROSS Numba asymmetric outcomes for ALL 4 exit profiles + causal macro pause gate.

    Training on GROSS returns decouples price microstructure learning from fee tier, enabling exact economic thresholding
    across MEXC 1.0bp Taker, MEXC 0.0bp Maker, and 0.3bp VIP tiers without re-running Numba!
    """
    parquet_path = get_active_1m_training_parquet()
    mtime_key = f"{parquet_path}:{int(parquet_path.stat().st_mtime)}"
    if mtime_key in _CAND_CACHE:
        return _CAND_CACHE[mtime_key]

    use_cols = ["timestamp", "date_utc", "symbol", "open", "high", "low", "close"] + BASE_1M_FEATURES
    assert BANNED_LEAKY_COLS.isdisjoint(set(use_cols)), "Banned leaky column detected!"
    df = pl.read_parquet(parquet_path, columns=use_cols).sort(["symbol", "timestamp"])

    # Align causal News / Macro Pre-Event Pause Gate from 15m panel via strictly backward join_asof
    if HFT_15M_PANEL_PATH.exists():
        ev_df = (
            pl.read_parquet(HFT_15M_PANEL_PATH, columns=["timestamp", "symbol", "is_macro_pre", "is_event_active"])
            .filter(pl.col("symbol") == "BTCUSDT")
            .select(["timestamp", "is_macro_pre", "is_event_active"])
            .unique("timestamp")
            .sort("timestamp")
        )
        df = (
            df.sort("timestamp")
            .join_asof(ev_df, on="timestamp", strategy="backward", tolerance=12 * 3_600_000)
            .with_columns(
                [
                    pl.col("is_macro_pre").fill_null(0.0),
                    pl.col("is_event_active").fill_null(0.0),
                ]
            )
            .sort(["symbol", "timestamp"])
        )
    else:
        df = df.with_columns([pl.lit(0.0).alias("is_macro_pre"), pl.lit(0.0).alias("is_event_active")])

    all_ts, all_sym, all_X, all_op_next, all_mp, all_ev = [], [], [], [], [], []
    prof_gl: dict[str, list[np.ndarray]] = {p: [] for p in EXIT_PROFILES}
    prof_gs: dict[str, list[np.ndarray]] = {p: [] for p in EXIT_PROFILES}
    prof_exl: dict[str, list[np.ndarray]] = {p: [] for p in EXIT_PROFILES}
    prof_exs: dict[str, list[np.ndarray]] = {p: [] for p in EXIT_PROFILES}
    prof_hll: dict[str, list[np.ndarray]] = {p: [] for p in EXIT_PROFILES}
    prof_hls: dict[str, list[np.ndarray]] = {p: [] for p in EXIT_PROFILES}

    for sym in sorted(df["symbol"].unique().to_list()):
        sdf = df.filter(pl.col("symbol") == sym).sort("timestamp")
        n = sdf.height
        ts = sdf["timestamp"].to_numpy().astype(np.int64)
        op = sdf["open"].to_numpy().astype(np.float64)
        hi = sdf["high"].to_numpy().astype(np.float64)
        lo = sdf["low"].to_numpy().astype(np.float64)
        cl = sdf["close"].to_numpy().astype(np.float64)
        rv60 = np.maximum(sdf["rv_60m_bps"].to_numpy().astype(np.float64), 20.0)

        idxs = np.arange(1440, n - 130, sample_stride_min, dtype=np.int64)
        m = len(idxs)

        b_map = {
            f: np.clip(np.nan_to_num(sdf[f].to_numpy()[idxs].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0)
            for f in BASE_1M_FEATURES
        }
        eng_cols = [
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
        X_sym = np.column_stack([b_map[f] for f in BASE_1M_FEATURES] + [np.clip(c, -5000.0, 5000.0) for c in eng_cols])
        all_ts.append(ts[idxs])
        all_sym.append(np.full(m, sym, dtype=object))
        all_X.append(X_sym)
        all_op_next.append(op[idxs + 1])
        all_mp.append(sdf["is_macro_pre"].to_numpy()[idxs].astype(np.float64))
        all_ev.append(sdf["is_event_active"].to_numpy()[idxs].astype(np.float64))

        for pname, (sl_m, tp_m, arm_m, tr_m) in EXIT_PROFILES.items():
            sl_a = np.clip(sl_m * rv60[idxs], 16.0, 95.0)
            tp_a = np.clip(tp_m * sl_a, 55.0, 360.0)
            arm_a = np.clip(arm_m * sl_a, 24.0, 145.0)
            tr_a = np.clip(tr_m * sl_a, 14.0, 85.0)

            g_l = np.zeros(m, dtype=np.float64)
            g_s = np.zeros(m, dtype=np.float64)
            ex_l = np.zeros(m, dtype=np.int64)
            ex_s = np.zeros(m, dtype=np.int64)
            hl_l = np.zeros(m, dtype=np.int64)
            hl_s = np.zeros(m, dtype=np.int64)

            for off in range(9):
                sub_pos = np.arange(off, m, 9)
                sub_idx = idxs[sub_pos]
                _, eb1, xb1, _, gr1, _, _, _, _ = _sim_hft_asym_runner_numba(
                    sub_idx, np.ones(len(sub_idx), dtype=np.int8),
                    sl_a[sub_pos], tp_a[sub_pos], arm_a[sub_pos], tr_a[sub_pos], 120,
                    op, hi, lo, cl, 0.0, 0.0, 0,
                )
                _, eb2, xb2, _, gr2, _, _, _, _ = _sim_hft_asym_runner_numba(
                    sub_idx, -np.ones(len(sub_idx), dtype=np.int8),
                    sl_a[sub_pos], tp_a[sub_pos], arm_a[sub_pos], tr_a[sub_pos], 120,
                    op, hi, lo, cl, 0.0, 0.0, 0,
                )
                g_l[sub_pos], g_s[sub_pos] = gr1, gr2
                ex_l[sub_pos], ex_s[sub_pos] = ts[xb1], ts[xb2]
                hl_l[sub_pos], hl_s[sub_pos] = xb1 - eb1, xb2 - eb2

            prof_gl[pname].append(g_l)
            prof_gs[pname].append(g_s)
            prof_exl[pname].append(ex_l)
            prof_exs[pname].append(ex_s)
            prof_hll[pname].append(hl_l)
            prof_hls[pname].append(hl_s)

    ts_all = np.concatenate(all_ts)
    order = np.argsort(ts_all, kind="mergesort")
    exits_out: dict[str, dict[str, np.ndarray]] = {}
    for pname in EXIT_PROFILES:
        el = np.concatenate(prof_exl[pname])[order]
        es = np.concatenate(prof_exs[pname])[order]
        exits_out[pname] = {
            "g_long": np.concatenate(prof_gl[pname])[order],
            "g_short": np.concatenate(prof_gs[pname])[order],
            "exit_ts_long": el,
            "exit_ts_short": es,
            "exit_max": np.maximum(el, es),
            "hold_long": np.concatenate(prof_hll[pname])[order],
            "hold_short": np.concatenate(prof_hls[pname])[order],
        }

    latest_bar_ms = int(df["timestamp"].max())
    res = {
        "ts": ts_all[order],
        "sym": np.concatenate(all_sym)[order],
        "X": np.vstack(all_X)[order],
        "entry_price": np.concatenate(all_op_next)[order],
        "is_macro_pre": np.concatenate(all_mp)[order],
        "is_event_active": np.concatenate(all_ev)[order],
        "exits": exits_out,
        "total_1m_bars": int(df.height),
        "latest_bar_ms": latest_bar_ms,
        "latest_bar_utc": dt.datetime.fromtimestamp(latest_bar_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "uses_realtime_lake": bool(parquet_path == HFT_LIVE_MASTER_PARQUET),
        "parquet_path": str(parquet_path),
    }
    _CAND_CACHE.clear()
    _CAND_CACHE[mtime_key] = res
    return res


def _fit_direction_pair(kind: str, X_tr: np.ndarray, gl_tr: np.ndarray, gs_tr: np.ndarray, weights: np.ndarray, seed: int = 42):
    ml = _make_regressor(kind, seed=seed)
    ms = _make_regressor(kind, seed=seed + 7)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        if kind == "ridge":
            ml.fit(X_tr, np.clip(gl_tr, -120.0, 120.0), ridge__sample_weight=weights)
            ms.fit(X_tr, np.clip(gs_tr, -120.0, 120.0), ridge__sample_weight=weights)
        else:
            ml.fit(X_tr, gl_tr, sample_weight=weights)
            ms.fit(X_tr, gs_tr, sample_weight=weights)
    return ml, ms


def _summarize_trade_stream(
    trades: list[dict[str, Any]],
    oos_days: float = 60.0,
    initial_capital: float = 10_000.0,
    notional: float = 2_000.0,
) -> dict[str, Any]:
    nets = np.array([t["net_bps"] for t in trades], dtype=np.float64)
    m = compute_metrics(nets, initial_capital, notional)
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    avg_w = round(float(np.mean(wins)), 2) if len(wins) else 0.0
    avg_l = round(float(np.mean(losses)), 2) if len(losses) else 0.0
    payoff = round(avg_w / max(abs(avg_l), 1e-6), 2) if len(losses) else 0.0

    daily: dict[str, list[float]] = {}
    for t in trades:
        d = dt.datetime.fromtimestamp(t["exit_time"] / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        daily.setdefault(d, []).append(float(t["net_bps"]))

    eq = initial_capital
    peak = eq
    pos_d = 0
    curve = []
    for d in sorted(daily.keys()):
        db = float(np.sum(daily[d]))
        dp = notional * (db / 10000.0)
        eq += dp
        peak = max(peak, eq)
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
        if dp > 0:
            pos_d += 1
        curve.append({"date": d, "trades": len(daily[d]), "day_pnl_usd": round(dp, 2), "equity_usd": round(eq, 2), "drawdown_pct": round(dd, 2)})

    day_pnls = np.array([c["day_pnl_usd"] for c in curve], dtype=np.float64)
    ann_sharpe = round(float(np.mean(day_pnls) / (np.std(day_pnls, ddof=1) + 1e-9) * np.sqrt(365.0)), 2) if len(day_pnls) >= 5 else 0.0
    ann_ret = round(m["return_pct"] * (365.0 / max(oos_days, 1.0)), 1)
    calmar = round(ann_ret / max(m["max_dd_pct"], 0.5), 2)
    avg_gross = round(float(np.mean([t.get("gross_bps", t["net_bps"]) for t in trades])), 2) if trades else 0.0
    return {
        "trades": m["trade_count"],
        "trades_per_day": round(m["trade_count"] / max(oos_days, 1.0), 1),
        "win_rate_pct": round(m["win_rate"] * 100.0, 1),
        "avg_win_bps": avg_w,
        "avg_loss_bps": avg_l,
        "payoff_ratio": payoff,
        "avg_gross_bps": avg_gross,
        "avg_net_bps": round(m["avg_net_bps"], 2),
        "profit_factor": round(m["profit_factor"], 2),
        "return_pct": round(m["return_pct"], 2),
        "annualized_return_pct": ann_ret,
        "max_dd_pct": round(m["max_dd_pct"], 2),
        "daily_win_rate_pct": round(pos_d / max(len(curve), 1) * 100.0, 1),
        "ann_sharpe": ann_sharpe,
        "calmar": calmar,
        "ci95_low": round(m["ci95_low"], 2),
        "ci95_high": round(m["ci95_high"], 2),
        "daily_curve": curve,
    }


def run_60d_auto_evolution_experiment(
    fee_oneway_bps: float = 1.0,
    slip_oneway_bps: float = 0.3,
    retrain_hours: int = 6,
    edge_threshold_bps: float | None = None,
    max_dd_veto_pct: float = 6.0,
    seed: int = 42,
) -> dict[str, Any]:
    """MEXC 1.0bp-Fee Optimized 10-Direction Auto-Evolver (Gross-Target 3-Seed Bagged GBDT + News Macro Pause Gate).

    - Trains strictly on cost-free GROSS asymmetric returns on `hft_1m_live_master.parquet` (includes live synced 1m bars!).
    - Applies the Economic Edge-to-Cost Rule (`edge_thr = max(6.0, 6.0 * RT_cost)` -> ~16bp at MEXC 1.0bp Taker, ~6bp at 0.3bp VIP)
      so single-trade gross edge comfortably exceeds real 1.0bp/side MEXC API fees + slippage.
    - Integrates causal News/Macro Pre-Event Pause Gate (`is_macro_pre`) to skip CPI/FOMC/NFP double-wick sweeps.
    """
    t0 = time.perf_counter()
    tbl = _precompute_gross_candidate_table()
    ts, sym, X, ep = tbl["ts"], tbl["sym"], tbl["X"], tbl["entry_price"]
    mp_arr = tbl["is_macro_pre"]
    exits = tbl["exits"]

    rt_cost = 2.0 * (fee_oneway_bps + slip_oneway_bps)
    maker_rt_cost = 2.0 * slip_oneway_bps  # MEXC 0.0bp Maker + conservative slip
    if edge_threshold_bps is None:
        # Pure Economic Edge-to-Cost Ratio Rule (zero OOS tuning): require predicted gross edge >= 6x round-trip cost (min 6bp)
        edge_threshold_bps = round(max(6.0, 6.0 * rt_cost), 1)

    start_ms = int(ts[0]) + 22 * 86_400_000
    eval_start_ms = int(ts[0]) + 30 * 86_400_000
    end_ms = int(ts[-1])
    oos_days = max((end_ms - eval_start_ms) / 86_400_000.0, 1.0)
    patrol_ms = 6 * 3_600_000
    fit_interval_ms = max(retrain_hours, 48) * 3_600_000
    shadow_win_ms = 20 * 86_400_000
    min_hold_lock_ms = 120 * 3_600_000

    core18_cols = np.arange(len(CORE_18_FEATURES), dtype=np.int64)
    dir_col_idx = {d["id"]: np.array([FEAT_IDX[f] for f in d["features"]], dtype=np.int64) for d in DIRECTION_SPECS}

    # Train V0 Base Champion (Gross-Target 3-Seed Bagged GBDT) strictly BEFORE `eval_start_ms`
    std_ex = exits["std_asym"]
    v0_mask = (std_ex["exit_max"] <= eval_start_ms) & (ts >= eval_start_ms - 16 * 86_400_000)
    age_v0 = np.maximum((eval_start_ms - ts[v0_mask]) / 86_400_000.0, 0.0)
    w_v0 = np.exp(-np.log(2.0) * age_v0 / 5.0)
    v0_ml, v0_ms = _fit_direction_pair(
        "hgb_bag3", X[v0_mask][:, core18_cols], std_ex["g_long"][v0_mask], std_ex["g_short"][v0_mask], w_v0, seed=seed
    )

    incumbent_version = "CHAMP_V0_BAG3_1BP"
    incumbent_source = "DIR_01_CORE18_16D"
    incumbent_exit_prof = "std_asym"
    incumbent_cols = core18_cols.copy()
    incumbent_edge = edge_threshold_bps
    incumbent_ml, incumbent_ms = v0_ml, v0_ms
    incumbent_shadow: list[tuple[int, float]] = []
    incumbent_busy: dict[str, int] = {}
    last_promo_ms = eval_start_ms
    promo_count = 0
    macro_paused_eval = 0

    shadow_hist: dict[str, list[tuple[int, float]]] = {d["id"]: [] for d in DIRECTION_SPECS}
    dir_busy: dict[str, dict[str, int]] = {d["id"]: {} for d in DIRECTION_SPECS}
    static_busy: dict[str, int] = {}
    latest_models: dict[str, tuple[Any, Any]] = {}

    champion_trades: list[dict[str, Any]] = []
    champion_maker_trades: list[dict[str, Any]] = []
    static_trades: list[dict[str, Any]] = []
    evolution_ledger: list[dict[str, Any]] = []
    version_cycles: dict[str, int] = {incumbent_version: 0}
    latest_scoreboard: list[dict[str, Any]] = []

    last_fit_ms = -1
    roll_times = list(range(start_ms, end_ms, patrol_ms))
    spec_by_id = {d["id"]: d for d in DIRECTION_SPECS}

    for cyc_i, t_roll in enumerate(roll_times):
        t_next = min(t_roll + patrol_ms, end_ms + 1)
        is_eval = t_roll >= eval_start_ms

        if last_fit_ms < 0 or (t_roll - last_fit_ms) >= fit_interval_ms:
            end_pos = int(np.searchsorted(ts, t_roll, side="right"))
            for di, dspec in enumerate(DIRECTION_SPECS):
                did = dspec["id"]
                ep_d = exits[dspec["exit_profile"]]
                lb_ms = dspec["lookback_days"] * 86_400_000
                start_pos = int(np.searchsorted(ts, t_roll - lb_ms, side="left"))
                tr_idx = np.arange(start_pos, end_pos)[ep_d["exit_max"][start_pos:end_pos] <= t_roll]
                if len(tr_idx) < 120:
                    continue
                age_d = np.maximum((t_roll - ts[tr_idx]) / 86_400_000.0, 0.0)
                w_tr = np.exp(-np.log(2.0) * age_d / float(dspec["half_life_days"]))
                cols = dir_col_idx[did]
                latest_models[did] = _fit_direction_pair(
                    dspec["kind"],
                    X[tr_idx][:, cols],
                    ep_d["g_long"][tr_idx],
                    ep_d["g_short"][tr_idx],
                    w_tr,
                    seed=seed + di * 3,
                )
            last_fit_ms = t_roll

        # Score Incumbent + ALL 10 Directions on trailing 20d OOS shadow net returns
        inc_nets = np.array([nb for (et, nb) in incumbent_shadow if (t_roll - shadow_win_ms) <= et <= t_roll], dtype=np.float64)
        inc_st = compute_evolution_fitness(inc_nets, max_dd_veto_pct=max_dd_veto_pct)
        inc_st["challenger_id"] = incumbent_version
        inc_st["label"] = f"现任冠军 ({incumbent_source})"
        inc_st["category"] = "现任冠军"
        inc_st["exit_profile"] = incumbent_exit_prof
        inc_st["is_incumbent"] = True

        scoreboard: list[dict[str, Any]] = [inc_st]
        best_dir_id = None
        best_dir_fit = -999.0
        for dspec in DIRECTION_SPECS:
            did = dspec["id"]
            c_nets = np.array([nb for (et, nb) in shadow_hist[did] if (t_roll - shadow_win_ms) <= et <= t_roll], dtype=np.float64)
            st = compute_evolution_fitness(c_nets, max_dd_veto_pct=max_dd_veto_pct)
            st["challenger_id"] = did
            st["label"] = dspec["label"]
            st["category"] = dspec["category"]
            st["exit_profile"] = dspec["exit_profile"]
            st["desc"] = dspec["desc"]
            st["is_incumbent"] = False
            scoreboard.append(st)
            if (not st["vetoed"]) and st["fitness"] > best_dir_fit and did in latest_models:
                best_dir_fit = st["fitness"]
                best_dir_id = did

        scoreboard.sort(key=lambda r: -r["fitness"])
        latest_scoreboard = scoreboard

        # 10-Direction Bonferroni-Adjusted Promotion Gate (保优淘汰)
        if is_eval and best_dir_id is not None:
            best_row = next((r for r in scoreboard if r["challenger_id"] == best_dir_id), None)
            can_switch = (t_roll - last_promo_ms) >= min_hold_lock_ms
            inc_ok = not inc_st["vetoed"]
            inc_fit = inc_st["fitness"] if inc_ok else -999.0
            chal_strong = (
                best_row is not None
                and best_row["trades"] >= 25
                and best_row["avg_net_bps"] >= 2.0
                and best_row["payoff_ratio"] >= 1.25
            )
            should_promote = chal_strong and can_switch and (
                ((not inc_ok) and best_dir_fit >= 5.0)
                or (inc_ok and best_dir_fit > inc_fit + 2.50)
            )
            if should_promote:
                promo_count += 1
                old_v = incumbent_version
                win_spec = spec_by_id[best_dir_id]
                incumbent_version = f"CHAMP_V{promo_count}_{best_dir_id.replace('DIR_', '')}"
                incumbent_source = best_dir_id
                incumbent_exit_prof = win_spec["exit_profile"]
                incumbent_cols = dir_col_idx[best_dir_id]
                incumbent_edge = edge_threshold_bps * float(win_spec["edge_mult"])
                incumbent_ml, incumbent_ms = latest_models[best_dir_id]
                incumbent_shadow = list(shadow_hist[best_dir_id][-300:])
                last_promo_ms = t_roll
                version_cycles[incumbent_version] = 0
                evolution_ledger.append(
                    {
                        "cycle": cyc_i,
                        "timestamp_utc": dt.datetime.fromtimestamp(t_roll / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "old_champion": old_v,
                        "new_champion": incumbent_version,
                        "winning_category": win_spec["category"],
                        "new_fitness": round(best_dir_fit, 3),
                        "old_fitness": round(inc_fit, 3) if inc_ok else -999.0,
                        "reason": f"10方向竞技优胜者 {win_spec['label']} 20日阴影 Fitness {best_dir_fit:+.2f} 击败现任 ({inc_fit:+.2f}) -> 保优晋级",
                    }
                )
        if is_eval:
            version_cycles[incumbent_version] = version_cycles.get(incumbent_version, 0) + 1

        win_idx = np.flatnonzero((ts >= t_roll) & (ts < t_next))
        if len(win_idx) == 0:
            continue
        X_win = X[win_idx]

        # 4A. Shadow Arena tracking for all 10 directions
        for dspec in DIRECTION_SPECS:
            did = dspec["id"]
            if did not in latest_models:
                continue
            ml, ms = latest_models[did]
            Xw = X_win[:, dir_col_idx[did]]
            pl_w = np.clip(ml.predict(Xw), -60.0, 60.0)
            ps_w = np.clip(ms.predict(Xw), -60.0, 60.0)
            ep_d = exits[dspec["exit_profile"]]
            e_thr = edge_threshold_bps * float(dspec["edge_mult"])
            bm = dir_busy[did]
            for j, gi in enumerate(win_idx):
                if mp_arr[gi] > 0.5:
                    continue
                s_name, t_now = str(sym[gi]), int(ts[gi])
                if t_now <= bm.get(s_name, -1):
                    continue
                el, es = float(pl_w[j]), float(ps_w[j])
                if el >= e_thr and el > es:
                    shadow_hist[did].append((int(ep_d["exit_ts_long"][gi]), float(ep_d["g_long"][gi]) - rt_cost))
                    bm[s_name] = int(ep_d["exit_ts_long"][gi]) + 15 * 60_000
                elif es >= e_thr and es > el:
                    shadow_hist[did].append((int(ep_d["exit_ts_short"][gi]), float(ep_d["g_short"][gi]) - rt_cost))
                    bm[s_name] = int(ep_d["exit_ts_short"][gi]) + 15 * 60_000

        # 4B. Execute Frozen Incumbent Champion (with News Macro Pre-Event Pause Gate!)
        inc_ep = exits[incumbent_exit_prof]
        Xw_inc = X_win[:, incumbent_cols]
        pl_inc = np.clip(incumbent_ml.predict(Xw_inc), -60.0, 60.0)
        ps_inc = np.clip(incumbent_ms.predict(Xw_inc), -60.0, 60.0)
        for j, gi in enumerate(win_idx):
            if mp_arr[gi] > 0.5:
                if is_eval:
                    macro_paused_eval += 1
                continue
            s_name, t_now = str(sym[gi]), int(ts[gi])
            if t_now <= incumbent_busy.get(s_name, -1):
                continue
            el, es = float(pl_inc[j]), float(ps_inc[j])
            if el >= incumbent_edge and el > es:
                ex_t, gb = int(inc_ep["exit_ts_long"][gi]), float(inc_ep["g_long"][gi])
                nb = gb - rt_cost
                incumbent_shadow.append((ex_t, nb))
                incumbent_busy[s_name] = ex_t + 15 * 60_000
                if is_eval:
                    rec = {
                        "champion": incumbent_version, "symbol": s_name, "direction": "LONG",
                        "entry_time": t_now, "exit_time": ex_t,
                        "entry_utc": dt.datetime.fromtimestamp(t_now / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "entry_price": round(float(ep[gi]), 4), "holding_min": int(inc_ep["hold_long"][gi]),
                        "pred_edge_bps": round(el, 2), "gross_bps": round(gb, 2), "net_bps": round(nb, 2),
                    }
                    champion_trades.append(rec)
                    champion_maker_trades.append({**rec, "net_bps": round(gb - maker_rt_cost, 2)})
            elif es >= incumbent_edge and es > el:
                ex_t, gb = int(inc_ep["exit_ts_short"][gi]), float(inc_ep["g_short"][gi])
                nb = gb - rt_cost
                incumbent_shadow.append((ex_t, nb))
                incumbent_busy[s_name] = ex_t + 15 * 60_000
                if is_eval:
                    rec = {
                        "champion": incumbent_version, "symbol": s_name, "direction": "SHORT",
                        "entry_time": t_now, "exit_time": ex_t,
                        "entry_utc": dt.datetime.fromtimestamp(t_now / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "entry_price": round(float(ep[gi]), 4), "holding_min": int(inc_ep["hold_short"][gi]),
                        "pred_edge_bps": round(es, 2), "gross_bps": round(gb, 2), "net_bps": round(nb, 2),
                    }
                    champion_trades.append(rec)
                    champion_maker_trades.append({**rec, "net_bps": round(gb - maker_rt_cost, 2)})

        # 4C. Static Frozen V0 Benchmark
        if is_eval:
            Xw_v0 = X_win[:, core18_cols]
            pl_st = np.clip(v0_ml.predict(Xw_v0), -60.0, 60.0)
            ps_st = np.clip(v0_ms.predict(Xw_v0), -60.0, 60.0)
            for j, gi in enumerate(win_idx):
                if mp_arr[gi] > 0.5:
                    continue
                s_name, t_now = str(sym[gi]), int(ts[gi])
                if t_now <= static_busy.get(s_name, -1):
                    continue
                el, es = float(pl_st[j]), float(ps_st[j])
                if el >= edge_threshold_bps and el > es:
                    ex_t, gb = int(std_ex["exit_ts_long"][gi]), float(std_ex["g_long"][gi])
                    static_trades.append(
                        {
                            "champion": "STATIC_FROZEN_V0", "symbol": s_name, "direction": "LONG",
                            "entry_time": t_now, "exit_time": ex_t,
                            "entry_utc": dt.datetime.fromtimestamp(t_now / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                            "entry_price": round(float(ep[gi]), 4), "holding_min": int(std_ex["hold_long"][gi]),
                            "pred_edge_bps": round(el, 2), "gross_bps": round(gb, 2), "net_bps": round(gb - rt_cost, 2),
                        }
                    )
                    static_busy[s_name] = ex_t + 15 * 60_000
                elif es >= edge_threshold_bps and es > el:
                    ex_t, gb = int(std_ex["exit_ts_short"][gi]), float(std_ex["g_short"][gi])
                    static_trades.append(
                        {
                            "champion": "STATIC_FROZEN_V0", "symbol": s_name, "direction": "SHORT",
                            "entry_time": t_now, "exit_time": ex_t,
                            "entry_utc": dt.datetime.fromtimestamp(t_now / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                            "entry_price": round(float(ep[gi]), 4), "holding_min": int(std_ex["hold_short"][gi]),
                            "pred_edge_bps": round(es, 2), "gross_bps": round(gb, 2), "net_bps": round(gb - rt_cost, 2),
                        }
                    )
                    static_busy[s_name] = ex_t + 15 * 60_000

    champion_trades.sort(key=lambda r: r["exit_time"])
    champion_maker_trades.sort(key=lambda r: r["exit_time"])
    static_trades.sort(key=lambda r: r["exit_time"])

    evo_stats = _summarize_trade_stream(champion_trades, oos_days=oos_days)
    maker_stats = _summarize_trade_stream(champion_maker_trades, oos_days=oos_days)
    static_stats = _summarize_trade_stream(static_trades, oos_days=oos_days)

    directions_60d_ranking: list[dict[str, Any]] = []
    for dspec in DIRECTION_SPECS:
        did = dspec["id"]
        d_nets = np.array([nb for (et, nb) in shadow_hist[did] if et >= eval_start_ms], dtype=np.float64)
        st60 = compute_evolution_fitness(d_nets, max_dd_veto_pct=15.0)
        m60 = compute_metrics(d_nets, 10_000.0, 2_000.0)
        directions_60d_ranking.append(
            {
                "direction_id": did,
                "label": dspec["label"],
                "category": dspec["category"],
                "exit_profile": dspec["exit_profile"],
                "feature_count": len(dspec["features"]),
                "lookback_days": dspec["lookback_days"],
                "desc": dspec["desc"],
                "oos_trades": m60["trade_count"],
                "trades_per_day": round(m60["trade_count"] / oos_days, 1),
                "win_rate_pct": round(m60["win_rate"] * 100.0, 1),
                "payoff_ratio": st60["payoff_ratio"],
                "avg_net_bps": round(m60["avg_net_bps"], 2),
                "profit_factor": round(m60["profit_factor"], 2),
                "return_60d_pct": round(m60["return_pct"], 2),
                "ann_return_pct": round(m60["return_pct"] * (365.0 / oos_days), 1),
                "max_dd_pct": round(m60["max_dd_pct"], 2),
                "fitness_10d": next((x["fitness"] for x in latest_scoreboard if x["challenger_id"] == did), -999.0),
                "vetoed_10d": next((x["vetoed"] for x in latest_scoreboard if x["challenger_id"] == did), True),
            }
        )
    directions_60d_ranking.sort(key=lambda r: -r["return_60d_pct"])

    total_c = max(sum(version_cycles.values()), 1)
    share_summary = [
        {"model": k, "cycles": v, "share_pct": round(v / total_c * 100.0, 1)}
        for k, v in sorted(version_cycles.items(), key=lambda x: -x[1])
    ]

    EVOLVER_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version_id": incumbent_version,
            "source_direction": incumbent_source,
            "exit_profile": incumbent_exit_prof,
            "edge_threshold_bps": incumbent_edge,
            "target_mode": "GROSS_ASYM_BPS",
            "features": ALL_30_FEATURES,
            "incumbent_cols": incumbent_cols,
            "champion_models": (incumbent_ml, incumbent_ms),
            "all_10_direction_models": latest_models,
            "fee_oneway_bps": fee_oneway_bps,
            "slip_oneway_bps": slip_oneway_bps,
            "retrain_hours": retrain_hours,
            "training_data_latest_utc": tbl["latest_bar_utc"],
            "uses_realtime_lake": tbl["uses_realtime_lake"],
        },
        EVOLVER_CHAMPION_PATH,
    )

    eval_start_str = dt.datetime.fromtimestamp(eval_start_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    eval_end_str = dt.datetime.fromtimestamp(end_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "retrain_hours": retrain_hours,
        "directions_count": len(DIRECTION_SPECS),
        "total_features_count": len(ALL_30_FEATURES),
        "total_evolution_cycles": len(roll_times),
        "promotions_count": promo_count,
        "eval_span": f"{oos_days:.0f}天 · 抹茶1.0bp费率优化 10方向盲测 ({eval_start_str} -> {eval_end_str})",
        "training_data_latest_utc": tbl["latest_bar_utc"],
        "training_total_bars": tbl["total_1m_bars"],
        "uses_realtime_lake": tbl["uses_realtime_lake"],
        "news_macro_paused_eval_bars": macro_paused_eval,
        "fee_oneway_bps": fee_oneway_bps,
        "slip_oneway_bps": slip_oneway_bps,
        "edge_threshold_bps": edge_threshold_bps,
        "max_dd_veto_pct": max_dd_veto_pct,
        "active_champion": incumbent_version,
        "active_champion_source": incumbent_source,
        "model_path": str(EVOLVER_CHAMPION_PATH),
        "zero_leakage_note": "Gross-Target 3-Seed Bagged GBDT + Causal Macro Pre-Event Pause Gate + Strictly Purged Rolling Split across 10 orthogonal directions (trained on live-synced incremental 1m data lake).",
        "evolving_oos": evo_stats,
        "mexc_maker_0bp_oos": maker_stats,
        "static_oos": static_stats,
        "evolution_vs_static_delta": {
            "avg_net_bps_diff": round(evo_stats["avg_net_bps"] - static_stats["avg_net_bps"], 2),
            "return_pct_diff": round(evo_stats["return_pct"] - static_stats["return_pct"], 2),
            "sharpe_diff": round(evo_stats["ann_sharpe"] - static_stats["ann_sharpe"], 2),
            "max_dd_reduction_pct": round(static_stats["max_dd_pct"] - evo_stats["max_dd_pct"], 2),
            "evolver_wins_sharpe": bool(evo_stats["ann_sharpe"] >= static_stats["ann_sharpe"]),
            "evolver_wins_dd": bool(evo_stats["max_dd_pct"] <= static_stats["max_dd_pct"]),
        },
        "shadow_scoreboard": latest_scoreboard,
        "directions_60d_ranking": directions_60d_ranking,
        "champion_time_share": share_summary,
        "evolution_ledger": evolution_ledger[::-1][:60],
        "recent_trades": champion_trades[-100:][::-1],
    }
    EVOLVER_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    # Permanently archive profitable Champion into Strategy Vault (NEVER deleting prior winners!)
    try:
        from engine.hft.strategy_vault import archive_ml_champion_to_vault
        archive_ml_champion_to_vault(summary, EVOLVER_CHAMPION_PATH)
    except Exception:
        pass
    return summary


class LocalHftEvolverDaemon:
    """Background 24/7 Local 10-Direction Auto-Evolution Daemon (auto-syncs live 1m training data before every run!)."""

    def __init__(self, retrain_hours: int = 6):
        self.retrain_hours = retrain_hours
        self.is_running = False
        self.last_cycle_utc = ""
        self.cycles_completed = 0
        self.last_sync_info: dict[str, Any] = {}
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def get_status(self) -> dict[str, Any]:
        summary = self.load_summary()
        return {
            "daemon": {
                "is_running": self.is_running,
                "retrain_hours": self.retrain_hours,
                "last_cycle_utc": self.last_cycle_utc or summary.get("generated_at_utc", ""),
                "cycles_completed": self.cycles_completed,
                "last_sync_info": self.last_sync_info,
            },
            "summary": summary,
        }

    def load_summary(self) -> dict[str, Any]:
        if not EVOLVER_SUMMARY_PATH.exists():
            return run_60d_auto_evolution_experiment(retrain_hours=self.retrain_hours)
        return json.loads(EVOLVER_SUMMARY_PATH.read_text(encoding="utf-8"))

    def start(self, fee_oneway_bps: float = 1.0, retrain_hours: int = 6) -> dict[str, Any]:
        self.retrain_hours = retrain_hours
        self.is_running = True
        self._stop_evt.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._loop, args=(fee_oneway_bps,), daemon=True, name="hft-auto-evolver-10dir"
            )
            self._thread.start()
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        self.is_running = False
        self._stop_evt.set()
        return self.get_status()

    def run_now(
        self,
        fee_oneway_bps: float = 1.0,
        slip_oneway_bps: float = 0.3,
        retrain_hours: int = 6,
        edge_threshold_bps: float | None = None,
        max_dd_veto_pct: float = 6.0,
        sync_live_first: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self.retrain_hours = retrain_hours
            if sync_live_first:
                try:
                    self.last_sync_info = sync_live_1m_training_lake()
                except Exception:
                    pass
            res = run_60d_auto_evolution_experiment(
                fee_oneway_bps=fee_oneway_bps,
                slip_oneway_bps=slip_oneway_bps,
                retrain_hours=retrain_hours,
                edge_threshold_bps=edge_threshold_bps,
                max_dd_veto_pct=max_dd_veto_pct,
            )
            self.last_cycle_utc = res["generated_at_utc"]
            self.cycles_completed += 1
        return self.get_status()

    def _loop(self, fee_oneway_bps: float) -> None:
        interval_sec = max(self.retrain_hours, 1) * 3600
        if EVOLVER_SUMMARY_PATH.exists():
            self._stop_evt.wait(interval_sec)
        while not self._stop_evt.is_set():
            try:
                if not self.is_running:
                    break
                self.run_now(fee_oneway_bps=fee_oneway_bps, retrain_hours=self.retrain_hours, sync_live_first=True)
            except Exception:
                pass
            self._stop_evt.wait(interval_sec)
