from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import polars as pl
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from src.alpha_discovery.discovery import compute_trade_metrics, evaluate_rule_mask
from src.oracle_engine.oracle import ExecutionCostModel
from src.trade_engine.timeline import TradeArrays
from src.utils.schemas import DiscoveredStrategy
from src.validation.splits import PurgedTimeSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

V2_NON_FEATURE_COLS = {
    "timestamp",
    "date_utc",
    "close_price",
    "entry_time",
    "entry_price",
    "adaptive_tp_bps",
    "adaptive_sl_bps",
    "adaptive_max_hold_s",
    "long_barrier",
    "long_exit_time",
    "long_gross_return_bps",
    "long_net_return_bps",
    "long_net_return_vip_bps",
    "long_mfe_bps",
    "long_mae_bps",
    "long_ambiguous",
    "long_label",
    "short_barrier",
    "short_exit_time",
    "short_gross_return_bps",
    "short_net_return_bps",
    "short_net_return_vip_bps",
    "short_mfe_bps",
    "short_mae_bps",
    "short_ambiguous",
    "short_label",
    "label_end_time",
    "sample_class",
    "sample_weight",
    "market_regime",
    "regime_v2",
    "regime_substate",
    "fwd_gross_ret_10s_bps",
    "fwd_gross_ret_60s_bps",
    "fwd_gross_ret_180s_bps",
    "fwd_gross_ret_300s_bps",
    "fwd_gross_ret_900s_bps",
    "fwd_gross_ret_1800s_bps",
}


def get_v2_feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in V2_NON_FEATURE_COLS and df.schema[c].is_numeric()]


# Regime-specific multi-factor motif templates (combining tick flow + OI + basis + cross-asset + volatility!)
REGIME_MOTIF_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "EVENT_SHOCK": [
        {
            "name": "event_impulse_long_breakout",
            "direction": "LONG",
            "specs": [
                ("imbalance_30s", ">", (0.50, 0.90)),
                ("buy_push_efficiency_60s", ">", (0.45, 0.88)),
                ("cross_asset_alignment", ">", (0.0, 0.85)),
                ("perp_premium_zscore_4h", "<", (0.20, 0.85)),
            ],
        },
        {
            "name": "event_impulse_short_breakdown",
            "direction": "SHORT",
            "specs": [
                ("imbalance_30s", "<", (0.10, 0.50)),
                ("sell_push_efficiency_60s", ">", (0.45, 0.88)),
                ("cross_asset_alignment", ">", (0.0, 0.85)),
            ],
        },
        {
            "name": "event_climax_short_blowoff",
            "direction": "SHORT",
            "specs": [
                ("ret_5m_bps", ">", (0.55, 0.92)),
                ("buy_absorption_proxy", ">", (0.45, 0.90)),
                ("perp_premium_zscore_4h", ">", (0.50, 0.90)),
                ("imbalance_10s", "<", (0.10, 0.55)),
            ],
        },
        {
            "name": "event_climax_long_liquidation_rebound",
            "direction": "LONG",
            "specs": [
                ("ret_5m_bps", "<", (0.08, 0.45)),
                ("liquidation_cascade_proxy", ">", (0.45, 0.90)),
                ("sell_absorption_proxy", ">", (0.45, 0.90)),
            ],
        },
    ],
    "UPTREND": [
        {
            "name": "uptrend_pullback_sell_absorption_long",
            "direction": "LONG",
            "specs": [
                ("oi_chg_15m_pct", ">", (0.35, 0.85)),
                ("sell_absorption_proxy", ">", (0.45, 0.90)),
                ("perp_premium_zscore_4h", "<", (0.25, 0.80)),
                ("alt_taker_buy_imbalance_5m", ">", (0.35, 0.85)),
            ],
        },
        {
            "name": "uptrend_momentum_oi_cross_confirm_long",
            "direction": "LONG",
            "specs": [
                ("efficiency_ratio_15m", ">", (0.40, 0.88)),
                ("imbalance_60s", ">", (0.45, 0.88)),
                ("top_vs_global_ls_div", ">", (0.35, 0.85)),
                ("alt_avg_ret_5m_bps", ">", (0.40, 0.88)),
            ],
        },
        {
            "name": "uptrend_overheat_fade_short",
            "direction": "SHORT",
            "specs": [
                ("perp_premium_zscore_4h", ">", (0.55, 0.92)),
                ("top_vs_global_ls_div", "<", (0.10, 0.50)),
                ("cvd_price_divergence_60s", ">", (0.50, 0.90)),
            ],
        },
    ],
    "DOWNTREND": [
        {
            "name": "downtrend_rebound_buy_absorption_short",
            "direction": "SHORT",
            "specs": [
                ("buy_absorption_proxy", ">", (0.45, 0.90)),
                ("top_vs_global_ls_div", "<", (0.15, 0.60)),
                ("alt_taker_buy_imbalance_5m", "<", (0.15, 0.60)),
            ],
        },
        {
            "name": "downtrend_oi_build_continuation_short",
            "direction": "SHORT",
            "specs": [
                ("efficiency_ratio_15m", ">", (0.40, 0.88)),
                ("imbalance_60s", "<", (0.12, 0.55)),
                ("oi_chg_15m_pct", ">", (0.35, 0.85)),
                ("alt_avg_ret_5m_bps", "<", (0.12, 0.55)),
            ],
        },
        {
            "name": "downtrend_capitulation_rebound_long",
            "direction": "LONG",
            "specs": [
                ("liquidation_cascade_proxy", ">", (0.50, 0.92)),
                ("perp_premium_zscore_4h", "<", (0.08, 0.45)),
                ("imbalance_10s", ">", (0.50, 0.90)),
            ],
        },
    ],
}


def compute_daily_ic_stability(
    df: pl.DataFrame,
    factor_cols: list[str],
    ret_col: str,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Compute overall & per-day Spearman IC across all UTC days for Page 5 IC Stability visualization."""
    if "date_utc" not in df.columns or df.height < 50:
        return []

    y_all = df[ret_col].to_numpy().astype(np.float64)
    valid_y = ~np.isnan(y_all)
    dates = sorted(df["date_utc"].unique().to_list())

    scored: list[dict[str, Any]] = []
    for col in factor_cols:
        x_all = df[col].to_numpy().astype(np.float64)
        m = valid_y & ~np.isnan(x_all) & ~np.isinf(x_all)
        if np.sum(m) < 40 or np.std(x_all[m]) < 1e-12 or np.std(y_all[m]) < 1e-12:
            continue
        ic_all, p_val = stats.spearmanr(x_all[m], y_all[m])
        if np.isnan(ic_all):
            continue
        daily_ics: dict[str, float | None] = {}
        valid_daily = []
        for d in dates:
            dm = m & (df["date_utc"].to_numpy() == d)
            if np.sum(dm) >= 15 and np.std(x_all[dm]) > 1e-12 and np.std(y_all[dm]) > 1e-12:
                dic = float(stats.spearmanr(x_all[dm], y_all[dm])[0])
                if not np.isnan(dic):
                    daily_ics[d] = round(dic, 4)
                    valid_daily.append(dic)
                else:
                    daily_ics[d] = None
            else:
                daily_ics[d] = None

        ic_ir = float(np.mean(valid_daily) / (np.std(valid_daily) + 1e-9)) if len(valid_daily) >= 2 else 0.0
        sign_cons = (
            float(np.mean(np.sign(valid_daily) == np.sign(ic_all)))
            if len(valid_daily) >= 2 and ic_all != 0
            else 0.0
        )
        scored.append(
            {
                "factor": col,
                "spearman_ic": round(float(ic_all), 5),
                "abs_ic": round(abs(float(ic_all)), 5),
                "p_value": round(float(p_val), 6),
                "daily_ic_ir": round(ic_ir, 3),
                "daily_sign_consistency": round(sign_cons, 3),
                "daily_ics": daily_ics,
            }
        )

    scored.sort(key=lambda r: -r["abs_ic"])
    return scored[:top_n]


def discover_strategies_for_regime(
    dataset_df: pl.DataFrame,
    split: PurgedTimeSplit,
    regime: str,
    horizons_cfg: dict[str, dict[str, Any]],
    exec_assumptions_12: dict[str, Any],
    exec_assumptions_4: dict[str, Any],
    min_trades_train: int = 20,
    min_trades_val: int = 8,
    optuna_trials: int = 35,
    seed: int = 42,
) -> dict[str, Any]:
    """Run independent strategy discovery strictly within one causal market regime."""
    tr_full = dataset_df[split.train_indices.tolist()]
    va_full = dataset_df[split.val_indices.tolist()]
    te_full = dataset_df[split.test_indices.tolist()]

    tr_df = tr_full.filter(pl.col("regime_v2") == regime)
    va_df = va_full.filter(pl.col("regime_v2") == regime)
    te_df = te_full.filter(pl.col("regime_v2") == regime)

    feat_cols = get_v2_feature_columns(dataset_df)
    hc = horizons_cfg.get(regime, {})
    max_hold_s = int(hc.get("max_holding_seconds", 600))
    min_spacing_ms = max_hold_s * 1000
    tp_base = float(hc.get("min_tp_bps", 30.0))
    sl_base = float(hc.get("min_sl_bps", 20.0))

    # Daily IC stability strictly on training split (plus overall for transparency)
    ic_long = compute_daily_ic_stability(tr_df, feat_cols, "long_gross_return_bps", top_n=12)
    ic_short = compute_daily_ic_stability(tr_df, feat_cols, "short_gross_return_bps", top_n=12)

    if tr_df.height < max(min_trades_train * 2, 40) or va_df.height < 10:
        return {
            "regime": regime,
            "train_rows": tr_df.height,
            "val_rows": va_df.height,
            "test_rows": te_df.height,
            "ic_long": ic_long,
            "ic_short": ic_short,
            "strategies": [],
            "passed_12bps_count": 0,
            "passed_4bps_count": 0,
            "gbdt_benchmark": {},
        }

    candidate_specs: list[dict[str, Any]] = []

    # 1. Motif rules optimized on train_df via Optuna (optimizing net_12bps expectancy!)
    for motif in REGIME_MOTIF_TEMPLATES.get(regime, []):
        available = [sp for sp in motif["specs"] if sp[0] in feat_cols]
        if len(available) < 2:
            continue
        side = motif["direction"]
        ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        y_tr = tr_df[ret_col].to_numpy().astype(np.float64)
        ts_tr = tr_df["timestamp"].to_numpy().astype(np.int64)

        q_maps = {}
        for fname, _, _ in available:
            v = tr_df[fname].to_numpy().astype(np.float64)
            v = v[~np.isnan(v)]
            q_maps[fname] = v if len(v) >= 20 else None
        if any(v is None for v in q_maps.values()):
            continue

        def objective(trial: optuna.Trial) -> float:
            conds = []
            for fname, op, (q_lo, q_hi) in available:
                q = trial.suggest_float(f"q_{fname}", q_lo, q_hi)
                conds.append({"feature": fname, "op": op, "threshold": float(np.quantile(q_maps[fname], q))})
            mask = evaluate_rule_mask(tr_df, conds)
            m = compute_trade_metrics(y_tr[mask], ts_tr[mask], min_spacing_ms=min_spacing_ms, n_bootstrap=20)
            if m["trade_count"] < min_trades_train:
                return -1000.0 + m["trade_count"]
            return m["avg_net_return_bps"] * np.sqrt(min(m["trade_count"], 80) / 20.0) - 0.015 * m["max_drawdown_bps"]

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=optuna_trials, show_progress_bar=False)
        best_conds = [
            {
                "feature": fname,
                "op": op,
                "threshold": round(float(np.quantile(q_maps[fname], study.best_params[f"q_{fname}"])), 6),
            }
            for fname, op, _ in available
        ]
        candidate_specs.append({"name": motif["name"], "direction": side, "conditions": best_conds})

    # 2. Shallow interpretable DecisionTree rules strictly from top-IC factors on train_df
    for side, ic_list in (("LONG", ic_long), ("SHORT", ic_short)):
        top_f = [r["factor"] for r in ic_list[:12]]
        if len(top_f) < 3:
            continue
        ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        y_tr = tr_df[ret_col].to_numpy().astype(np.float64)
        ts_tr = tr_df["timestamp"].to_numpy().astype(np.int64)
        valid = ~np.isnan(y_tr)
        if np.sum(valid) < min_trades_train * 3:
            continue
        X = np.column_stack(
            [np.nan_to_num(tr_df[c].to_numpy().astype(np.float64)[valid], nan=0.0, posinf=0.0, neginf=0.0) for c in top_f]
        )
        # Train binary target on positive gross alpha (> 4 bps) so tree finds genuine directional edge
        gr_col = "long_gross_return_bps" if side == "LONG" else "short_gross_return_bps"
        y_bin = (tr_df[gr_col].to_numpy().astype(np.float64)[valid] > 4.0).astype(np.int64)
        if len(np.unique(y_bin)) < 2:
            continue
        clf = DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=max(min_trades_train, 20),
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X, y_bin)
        tree = clf.tree_
        leaves: list[list[dict[str, Any]]] = []

        def dfs(node: int, path: list[dict[str, Any]]):
            if tree.feature[node] == -2:
                if 2 <= len(path) <= 3:
                    leaves.append(list(path))
                return
            fn = top_f[tree.feature[node]]
            th = float(tree.threshold[node])
            dfs(tree.children_left[node], path + [{"feature": fn, "op": "<=", "threshold": round(th, 6)}])
            dfs(tree.children_right[node], path + [{"feature": fn, "op": ">", "threshold": round(th, 6)}])

        dfs(0, [])
        scored = []
        for idx_l, conds in enumerate(leaves):
            mask = evaluate_rule_mask(tr_df, conds)
            m = compute_trade_metrics(y_tr[mask], ts_tr[mask], min_spacing_ms=min_spacing_ms, n_bootstrap=20)
            if m["trade_count"] >= min_trades_train:
                scored.append((m["avg_net_return_bps"], idx_l, conds))
        scored.sort(key=lambda x: -x[0])
        for rank_i, (_, _, conds) in enumerate(scored[:2]):
            candidate_specs.append(
                {
                    "name": f"{regime.lower()}_tree_{side.lower()}_{rank_i + 1}",
                    "direction": side,
                    "conditions": conds,
                }
            )

    # 3. Evaluate EVERY frozen candidate across Train / Val / Test under BOTH 12bps & 4bps costs!
    strategies: list[dict[str, Any]] = []
    for idx_s, spec in enumerate(candidate_specs):
        side = spec["direction"]
        c12 = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        c4 = "long_net_return_vip_bps" if side == "LONG" else "short_net_return_vip_bps"
        cgr = "long_gross_return_bps" if side == "LONG" else "short_gross_return_bps"
        conds = spec["conditions"]

        m_tr = evaluate_rule_mask(tr_df, conds)
        m_va = evaluate_rule_mask(va_df, conds)
        m_te = evaluate_rule_mask(te_df, conds)

        tr_12 = compute_trade_metrics(tr_df[c12].to_numpy()[m_tr], tr_df["timestamp"].to_numpy()[m_tr], min_spacing_ms, seed=seed)
        va_12 = compute_trade_metrics(va_df[c12].to_numpy()[m_va], va_df["timestamp"].to_numpy()[m_va], min_spacing_ms, seed=seed)
        te_12 = compute_trade_metrics(te_df[c12].to_numpy()[m_te], te_df["timestamp"].to_numpy()[m_te], min_spacing_ms, seed=seed)

        tr_4 = compute_trade_metrics(tr_df[c4].to_numpy()[m_tr], tr_df["timestamp"].to_numpy()[m_tr], min_spacing_ms, seed=seed)
        va_4 = compute_trade_metrics(va_df[c4].to_numpy()[m_va], va_df["timestamp"].to_numpy()[m_va], min_spacing_ms, seed=seed)
        te_4 = compute_trade_metrics(te_df[c4].to_numpy()[m_te], te_df["timestamp"].to_numpy()[m_te], min_spacing_ms, seed=seed)

        te_gross = compute_trade_metrics(te_df[cgr].to_numpy()[m_te], te_df["timestamp"].to_numpy()[m_te], min_spacing_ms, seed=seed)

        def check_pass(tr_m, va_m, te_m):
            fails = []
            if tr_m["trade_count"] < min_trades_train:
                fails.append(f"train_n<{min_trades_train} ({tr_m['trade_count']})")
            if tr_m["avg_net_return_bps"] <= 0.0:
                fails.append(f"train_neg ({tr_m['avg_net_return_bps']:+.1f}bps)")
            if va_m["trade_count"] < min_trades_val:
                fails.append(f"val_n<{min_trades_val} ({va_m['trade_count']})")
            if va_m["avg_net_return_bps"] <= 0.0:
                fails.append(f"val_neg ({va_m['avg_net_return_bps']:+.1f}bps)")
            if te_m["trade_count"] < min_trades_val:
                fails.append(f"test_n<{min_trades_val} ({te_m['trade_count']})")
            if te_m["avg_net_return_bps"] <= 0.0:
                fails.append(f"test_neg ({te_m['avg_net_return_bps']:+.1f}bps)")
            if te_m["avg_net_return_bps"] > 0.0 and te_m["ci95_low_bps"] <= 0.0:
                fails.append(f"ci95_includes_0 ([{te_m['ci95_low_bps']:+.1f},{te_m['ci95_high_bps']:+.1f}])")
            return len(fails) == 0, fails

        pass_12, fail_12 = check_pass(tr_12, va_12, te_12)
        pass_4, fail_4 = check_pass(tr_4, va_4, te_4)
        if not pass_12 and pass_4:
            fail_12.append("VIP_4bps_PASS_ONLY")

        pos_splits = sum(1 for m in (tr_12, va_12, te_12) if m["trade_count"] >= 5 and m["avg_net_return_bps"] > 0)
        stability = round((pos_splits / 3.0) * 0.6 + 0.4 * float(np.tanh(max(va_12["sharpe_per_trade"], 0.0))), 4)

        strategies.append(
            {
                "strategy_id": f"{regime[:3]}_{idx_s + 1:02d}",
                "strategy_name": spec["name"],
                "direction": side,
                "market_regime": regime,
                "entry_conditions": conds,
                "exit_conditions": [
                    {"type": "adaptive_tp", "min_bps": tp_base, "vol_mult": hc.get("tp_vol_mult", 2.2)},
                    {"type": "adaptive_sl", "min_bps": sl_base, "vol_mult": hc.get("sl_vol_mult", 1.5)},
                    {"type": "max_holding", "seconds": max_hold_s},
                ],
                "stop_loss_bps": sl_base,
                "take_profit_bps": tp_base,
                "max_holding_seconds": max_hold_s,
                "training_period": f"{split.train_start_ts}..{split.train_end_ts}",
                "validation_period": f"{split.val_start_ts}..{split.val_end_ts}",
                "test_period": f"{split.test_start_ts}..{split.test_end_ts}",
                "stability_score": stability,
                "execution_assumptions": exec_assumptions_12,
                "execution_assumptions_vip": exec_assumptions_4,
                "train_metrics": tr_12,
                "val_metrics": va_12,
                "test_metrics": te_12,
                "train_metrics_vip": tr_4,
                "val_metrics_vip": va_4,
                "test_metrics_vip": te_4,
                "test_metrics_gross": te_gross,
                "passed_oos": pass_12,
                "passed_oos_vip": pass_4,
                "failure_reasons": fail_12,
                "failure_reasons_vip": fail_4,
            }
        )

    # Sort strictly by validation performance (NEVER by test!)
    strategies.sort(key=lambda s: (-int(s["val_metrics"]["trade_count"] >= min_trades_val), -s["val_metrics"]["avg_net_return_bps"]))

    # 4. Regime-specific HistGBDT nonlinear benchmark
    gbdt_bench = {}
    for side in ("LONG", "SHORT"):
        c12 = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        c4 = "long_net_return_vip_bps" if side == "LONG" else "short_net_return_vip_bps"
        cgr = "long_gross_return_bps" if side == "LONG" else "short_gross_return_bps"

        def _prep(sub: pl.DataFrame):
            y12 = sub[c12].to_numpy().astype(np.float64)
            y4 = sub[c4].to_numpy().astype(np.float64)
            ygr = sub[cgr].to_numpy().astype(np.float64)
            v = ~np.isnan(y12)
            X = np.column_stack(
                [np.nan_to_num(sub[c].to_numpy().astype(np.float64)[v], nan=0.0, posinf=0.0, neginf=0.0) for c in feat_cols]
            )
            return X, (ygr[v] > 4.0).astype(np.int64), y12[v], y4[v], sub["timestamp"].to_numpy().astype(np.int64)[v]

        Xtr, ytr, rtr12, _, _ = _prep(tr_df)
        Xva, yva, rva12, rva4, tva = _prep(va_df)
        Xte, yte, rte12, rte4, tte = _prep(te_df)
        if len(ytr) >= 60 and len(yva) >= 20 and len(yte) >= 20 and len(np.unique(ytr)) == 2:
            clf = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.04, max_leaf_nodes=15, max_depth=4,
                min_samples_leaf=25, l2_regularization=5.0, class_weight="balanced",
                early_stopping=True, random_state=seed,
            )
            clf.fit(Xtr, ytr)
            pva = clf.predict_proba(Xva)[:, 1]
            pte = clf.predict_proba(Xte)[:, 1]
            thr = float(np.percentile(pva, 88))
            gbdt_bench[side] = {
                "val_auc": round(float(roc_auc_score(yva, pva)), 4) if len(np.unique(yva)) == 2 else None,
                "test_auc": round(float(roc_auc_score(yte, pte)), 4) if len(np.unique(yte)) == 2 else None,
                "test_12bps": compute_trade_metrics(rte12[pte >= thr], tte[pte >= thr], min_spacing_ms, seed=seed),
                "test_4bps": compute_trade_metrics(rte4[pte >= thr], tte[pte >= thr], min_spacing_ms, seed=seed),
            }
        else:
            gbdt_bench[side] = {"status": "insufficient_samples"}

    return {
        "regime": regime,
        "train_rows": tr_df.height,
        "val_rows": va_df.height,
        "test_rows": te_df.height,
        "ic_long": ic_long,
        "ic_short": ic_short,
        "strategies": strategies,
        "passed_12bps_count": sum(1 for s in strategies if s["passed_oos"]),
        "passed_4bps_count": sum(1 for s in strategies if s["passed_oos_vip"]),
        "gbdt_benchmark": gbdt_bench,
    }


def run_multiregime_event_driven_backtest(
    trades: TradeArrays,
    dataset_df: pl.DataFrame,
    regime_strategies: dict[str, dict[str, Any]],
    cost_model: ExecutionCostModel,
    start_ts_ms: int,
    end_ts_ms: int,
    initial_capital: float = 10_000.0,
    cooldown_seconds: int = 30,
    signal_drop_rate: float = 0.0,
    fill_failure_rate: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Unified multi-regime strictly chronological event-driven portfolio backtest.

    At each decision timestamp T:
      - Checks causal `regime_v2[T]`.
      - If `LOW_VOL_RANGE` or no strategy assigned to that regime -> NO_TRADE.
      - Otherwise evaluates that regime's frozen entry rule.
      - Uses that row's strictly causal volatility-adaptive `adaptive_tp_bps`, `adaptive_sl_bps`, `adaptive_max_hold_s`.
      - Fills strictly at first tick >= `T + latency_ms` + conservative adverse slippage + fees + funding.
    """
    df = dataset_df.filter((pl.col("timestamp") >= start_ts_ms) & (pl.col("timestamp") <= end_ts_ms))
    if df.height == 0 or not regime_strategies:
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "avg_net_return_bps": 0.0,
            "total_pnl_usd": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": 0.0,
            "regime_attribution": {},
            "trades": [],
            "equity_curve": [],
        }

    ts_arr = df["timestamp"].to_numpy().astype(np.int64)
    reg_arr = df["regime_v2"].to_list()
    tp_arr = df["adaptive_tp_bps"].to_numpy().astype(np.float64)
    sl_arr = df["adaptive_sl_bps"].to_numpy().astype(np.float64)
    hold_s_arr = df["adaptive_max_hold_s"].to_numpy().astype(np.int64)

    # Precompute strictly causal entry masks per regime strategy
    sig_masks: dict[str, np.ndarray] = {}
    for reg, strat in regime_strategies.items():
        sig_masks[reg] = evaluate_rule_mask(df, strat["entry_conditions"])

    rng = np.random.default_rng(seed)
    trade_ts = trades.timestamp
    trade_price = trades.price
    n_ticks = trades.n_trades
    slip_frac = cost_model.slippage_bps / 10000.0
    fee_rt_bps = cost_model.round_trip_fee_bps
    cooldown_ms = int(cooldown_seconds * 1000)

    equity = float(initial_capital)
    peak_eq = equity
    max_dd_pct = 0.0
    max_dd_usd = 0.0
    total_fees_usd = 0.0
    total_slip_usd = 0.0
    next_allowed = -10**18

    records: list[dict[str, Any]] = []
    eq_curve: list[dict[str, Any]] = [{"timestamp": int(ts_arr[0]), "equity_usd": equity, "drawdown_pct": 0.0}]

    for i in range(len(ts_arr)):
        sig_t = int(ts_arr[i])
        if sig_t < next_allowed:
            continue
        reg = reg_arr[i]
        if reg not in sig_masks or not sig_masks[reg][i]:
            continue
        if signal_drop_rate > 0.0 and rng.random() < signal_drop_rate:
            continue
        if fill_failure_rate > 0.0 and rng.random() < fill_failure_rate:
            continue
        if equity <= 0.0:
            break

        strat = regime_strategies[reg]
        direction = strat["direction"]
        tp_bps = float(tp_arr[i])
        sl_bps = float(sl_arr[i])
        max_hold_ms = int(hold_s_arr[i]) * 1000

        req_in = sig_t + int(cost_model.latency_ms)
        e_idx = int(np.searchsorted(trade_ts, req_in, side="left"))
        if e_idx >= n_ticks:
            break
        t_in = int(trade_ts[e_idx])
        raw_in = float(trade_price[e_idx])
        if raw_in <= 0.0:
            continue

        if direction == "LONG":
            fill_in = raw_in * (1.0 + slip_frac)
            tp_p = raw_in * (1.0 + tp_bps / 10000.0)
            sl_p = raw_in * (1.0 - sl_bps / 10000.0)
        else:
            fill_in = raw_in * (1.0 - slip_frac)
            tp_p = raw_in * (1.0 - tp_bps / 10000.0)
            sl_p = raw_in * (1.0 + sl_bps / 10000.0)

        pos_notional = min(cost_model.position_notional, equity * cost_model.leverage)
        t_dead = t_in + max_hold_ms
        exit_idx = -1
        exit_reason = "MAX_HOLDING"

        j = e_idx + 1
        while j < n_ticks and trade_ts[j] <= t_dead:
            pj = float(trade_price[j])
            if direction == "LONG":
                if pj <= sl_p:
                    exit_idx, exit_reason = j, "STOP_LOSS"
                    break
                if pj >= tp_p:
                    exit_idx, exit_reason = j, "TAKE_PROFIT"
                    break
            else:
                if pj >= sl_p:
                    exit_idx, exit_reason = j, "STOP_LOSS"
                    break
                if pj <= tp_p:
                    exit_idx, exit_reason = j, "TAKE_PROFIT"
                    break
            j += 1

        exit_dec = int(trade_ts[exit_idx]) if exit_idx != -1 else min(t_dead, int(trade_ts[n_ticks - 1]))
        x_idx = int(np.searchsorted(trade_ts, exit_dec + int(cost_model.latency_ms), side="left"))
        if x_idx >= n_ticks:
            x_idx = n_ticks - 1
        t_out = int(trade_ts[x_idx])
        raw_out = float(trade_price[x_idx])

        if direction == "LONG":
            fill_out = raw_out * (1.0 - slip_frac)
            gross_bps = (raw_out - raw_in) / raw_in * 10000.0
            net_ex_fee = (fill_out - fill_in) / fill_in * 10000.0
        else:
            fill_out = raw_out * (1.0 + slip_frac)
            gross_bps = (raw_in - raw_out) / raw_in * 10000.0
            net_ex_fee = (fill_in - fill_out) / fill_in * 10000.0

        hold_ms = max(t_out - t_in, 0)
        fund_bps = cost_model.funding_bps(float(hold_ms))
        slip_eff = gross_bps - net_ex_fee
        net_bps = net_ex_fee - fee_rt_bps - fund_bps
        pnl_usd = pos_notional * (net_bps / 10000.0)

        equity += pnl_usd
        total_fees_usd += pos_notional * (fee_rt_bps / 10000.0)
        total_slip_usd += pos_notional * (abs(slip_eff) / 10000.0)

        if equity > peak_eq:
            peak_eq = equity
        dd_usd = peak_eq - equity
        dd_pct = dd_usd / peak_eq * 100.0 if peak_eq > 0 else 0.0
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_pct)

        records.append(
            {
                "trade_no": len(records) + 1,
                "regime": reg,
                "strategy_id": strat["strategy_id"],
                "strategy_name": strat["strategy_name"],
                "direction": direction,
                "signal_time": sig_t,
                "entry_time": t_in,
                "exit_time": t_out,
                "entry_price": round(raw_in, 2),
                "exit_price": round(raw_out, 2),
                "adaptive_tp_bps": round(tp_bps, 2),
                "adaptive_sl_bps": round(sl_bps, 2),
                "exit_reason": exit_reason,
                "holding_seconds": round(hold_ms / 1000.0, 1),
                "gross_return_bps": round(gross_bps, 3),
                "net_return_bps": round(net_bps, 3),
                "net_pnl_usd": round(pnl_usd, 4),
                "equity_after_usd": round(equity, 4),
            }
        )
        eq_curve.append({"timestamp": t_out, "equity_usd": round(equity, 4), "drawdown_pct": round(dd_pct, 4)})
        next_allowed = t_out + cooldown_ms

    # Regime attribution breakdown
    attrib: dict[str, dict[str, Any]] = {}
    for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
        sub_r = [r for r in records if r["regime"] == reg]
        if sub_r:
            nets = np.array([r["net_return_bps"] for r in sub_r])
            attrib[reg] = {
                "trade_count": len(sub_r),
                "win_rate": round(float(np.mean(nets > 0)), 4),
                "avg_net_return_bps": round(float(np.mean(nets)), 3),
                "total_pnl_usd": round(float(sum(r["net_pnl_usd"] for r in sub_r)), 4),
            }
        else:
            attrib[reg] = {"trade_count": 0, "win_rate": 0.0, "avg_net_return_bps": 0.0, "total_pnl_usd": 0.0}

    n_tr = len(records)
    nets_all = np.array([r["net_return_bps"] for r in records], dtype=np.float64) if n_tr else np.array([])
    wins = nets_all[nets_all > 0]
    losses = nets_all[nets_all <= 0]
    pf = float(np.sum(wins) / abs(np.sum(losses))) if len(losses) and abs(np.sum(losses)) > 1e-9 else (99.0 if len(wins) else 0.0)

    return {
        "trade_count": n_tr,
        "win_rate": round(float(len(wins) / n_tr), 4) if n_tr else 0.0,
        "avg_net_return_bps": round(float(np.mean(nets_all)), 3) if n_tr else 0.0,
        "total_net_return_bps": round(float(np.sum(nets_all)), 3) if n_tr else 0.0,
        "profit_factor": round(min(pf, 99.0), 3),
        "initial_capital_usd": initial_capital,
        "final_equity_usd": round(equity, 4),
        "total_pnl_usd": round(equity - initial_capital, 4),
        "return_pct": round((equity - initial_capital) / initial_capital * 100.0, 4),
        "max_drawdown_usd": round(max_dd_usd, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "total_fees_usd": round(total_fees_usd, 4),
        "total_slippage_usd": round(total_slip_usd, 4),
        "regime_attribution": attrib,
        "trades": records,
        "equity_curve": eq_curve,
    }


def run_multiday_rolling_24h_validation(
    dataset_df: pl.DataFrame,
    horizons_cfg: dict[str, dict[str, Any]],
    exec_assumptions_12: dict[str, Any],
    exec_assumptions_4: dict[str, Any],
    train_days: int = 3,
    embargo_seconds: int = 1800,
    seed: int = 42,
) -> dict[str, Any]:
    """True Multi-Day 24h Rolling Forward Validation across consecutive UTC days.

    For each forward UTC day D_k (starting at index `train_days`):
      - Train/Val window = `[D_{k-train_days} .. D_{k-1}]` (first 67% train, last 33% val, purged+embargoed).
      - Freeze best validation strategy per regime (strictly requiring val_avg_net > 0!).
      - Evaluate ONCE on untouched full 24h day `D_k` (for BOTH 12bps and 4bps!).
    """
    dates = sorted(dataset_df["date_utc"].unique().to_list())
    if len(dates) <= train_days:
        return {
            "mode": "insufficient_days",
            "dates": dates,
            "folds": [],
            "overall_12bps": compute_trade_metrics(np.array([])),
            "overall_4bps": compute_trade_metrics(np.array([])),
        }

    ts_all = dataset_df["timestamp"].to_numpy().astype(np.int64)
    end_all = dataset_df["label_end_time"].to_numpy().astype(np.int64)
    date_arr = dataset_df["date_utc"].to_numpy()
    embargo_ms = embargo_seconds * 1000

    folds: list[dict[str, Any]] = []
    oos_rets_12: list[float] = []
    oos_rets_4: list[float] = []

    for k in range(train_days, len(dates)):
        fwd_day = dates[k]
        hist_days = dates[k - train_days : k]
        hist_mask = np.isin(date_arr, hist_days)
        fwd_mask = date_arr == fwd_day

        hist_ts = ts_all[hist_mask]
        if len(hist_ts) < 100:
            continue
        t0, t1 = int(hist_ts[0]), int(hist_ts[-1])
        val_cut = t0 + int((t1 - t0) * 0.67)
        fwd_start = int(ts_all[fwd_mask][0])

        tr_idx = np.where(hist_mask & (ts_all < val_cut) & (end_all > 0) & (end_all < val_cut - embargo_ms))[0]
        va_idx = np.where(hist_mask & (ts_all >= val_cut) & (end_all > 0) & (end_all < fwd_start - embargo_ms))[0]
        te_idx = np.where(fwd_mask & (end_all > 0))[0]

        if len(tr_idx) < 50 or len(va_idx) < 20 or len(te_idx) < 20:
            continue

        split = PurgedTimeSplit(
            train_indices=tr_idx,
            val_indices=va_idx,
            test_indices=te_idx,
            purged_train_count=0,
            purged_val_count=0,
            train_start_ts=int(ts_all[tr_idx[0]]),
            train_end_ts=int(ts_all[tr_idx[-1]]),
            val_start_ts=int(ts_all[va_idx[0]]),
            val_end_ts=int(ts_all[va_idx[-1]]),
            test_start_ts=int(ts_all[te_idx[0]]),
            test_end_ts=int(ts_all[te_idx[-1]]),
            embargo_ms=embargo_ms,
        )

        fwd_df = dataset_df[te_idx.tolist()]
        fold_rets_12: list[float] = []
        fold_rets_4: list[float] = []
        deployed_names: list[str] = []

        for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
            res = discover_strategies_for_regime(
                dataset_df=dataset_df,
                split=split,
                regime=reg,
                horizons_cfg=horizons_cfg,
                exec_assumptions_12=exec_assumptions_12,
                exec_assumptions_4=exec_assumptions_4,
                min_trades_train=12,
                min_trades_val=5,
                optuna_trials=15,
                seed=seed + k,
            )
            # Pick best strategy on validation (check 12bps first; also track 4bps)
            best_12 = next(
                (s for s in res["strategies"] if s["val_metrics"]["trade_count"] >= 5 and s["val_metrics"]["avg_net_return_bps"] > 0),
                None,
            )
            best_4 = next(
                (s for s in res["strategies"] if s["val_metrics_vip"]["trade_count"] >= 5 and s["val_metrics_vip"]["avg_net_return_bps"] > 0),
                None,
            )
            reg_fwd = fwd_df.filter(pl.col("regime_v2") == reg)
            spacing_ms = int(horizons_cfg.get(reg, {}).get("max_holding_seconds", 600)) * 1000

            if best_12 is not None and reg_fwd.height > 0:
                deployed_names.append(f"{reg[:2]}:{best_12['strategy_name']}")
                rc = "long_net_return_bps" if best_12["direction"] == "LONG" else "short_net_return_bps"
                msk = evaluate_rule_mask(reg_fwd, best_12["entry_conditions"])
                rv = reg_fwd[rc].to_numpy()[msk]
                tv = reg_fwd["timestamp"].to_numpy()[msk]
                valid = ~np.isnan(rv)
                last_t = -10**18
                for r_i, t_i in zip(rv[valid], tv[valid]):
                    if t_i - last_t >= spacing_ms:
                        fold_rets_12.append(float(r_i))
                        oos_rets_12.append(float(r_i))
                        last_t = int(t_i)

            if best_4 is not None and reg_fwd.height > 0:
                rc4 = "long_net_return_vip_bps" if best_4["direction"] == "LONG" else "short_net_return_vip_bps"
                msk4 = evaluate_rule_mask(reg_fwd, best_4["entry_conditions"])
                rv4 = reg_fwd[rc4].to_numpy()[msk4]
                tv4 = reg_fwd["timestamp"].to_numpy()[msk4]
                valid4 = ~np.isnan(rv4)
                last_t = -10**18
                for r_i, t_i in zip(rv4[valid4], tv4[valid4]):
                    if t_i - last_t >= spacing_ms:
                        fold_rets_4.append(float(r_i))
                        oos_rets_4.append(float(r_i))
                        last_t = int(t_i)

        m12 = compute_trade_metrics(np.asarray(fold_rets_12, dtype=np.float64), seed=seed)
        m4 = compute_trade_metrics(np.asarray(fold_rets_4, dtype=np.float64), seed=seed)
        folds.append(
            {
                "forward_date": fwd_day,
                "train_window": f"{hist_days[0]}..{hist_days[-1]}",
                "deployed_12bps": ", ".join(deployed_names) if deployed_names else "NO_TRADE_DEPLOYED",
                "oos_trades_12bps": m12["trade_count"],
                "oos_win_rate_12bps": m12["win_rate"],
                "oos_avg_net_12bps": m12["avg_net_return_bps"],
                "oos_total_net_12bps": m12["total_net_return_bps"],
                "oos_trades_4bps": m4["trade_count"],
                "oos_win_rate_4bps": m4["win_rate"],
                "oos_avg_net_4bps": m4["avg_net_return_bps"],
                "oos_total_net_4bps": m4["total_net_return_bps"],
            }
        )

    return {
        "mode": "multi_day_24h_rolling",
        "train_days": train_days,
        "forward_days": 1,
        "dates": dates,
        "n_folds": len(folds),
        "folds": folds,
        "overall_12bps": compute_trade_metrics(np.asarray(oos_rets_12, dtype=np.float64), seed=seed),
        "overall_4bps": compute_trade_metrics(np.asarray(oos_rets_4, dtype=np.float64), seed=seed),
    }
