from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
import polars as pl
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

try:
    import lightgbm as lgb
except (ImportError, OSError):
    lgb = None

from src.utils.schemas import DiscoveredStrategy
from src.validation.splits import PurgedTimeSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

NON_FEATURE_COLS = {
    "timestamp",
    "close_price",
    "entry_time",
    "entry_price",
    "long_barrier",
    "long_exit_time",
    "long_net_return_bps",
    "long_mfe_bps",
    "long_mae_bps",
    "long_ambiguous",
    "long_label",
    "short_barrier",
    "short_exit_time",
    "short_net_return_bps",
    "short_mfe_bps",
    "short_mae_bps",
    "short_ambiguous",
    "short_label",
    "label_end_time",
    "sample_class",
    "sample_weight",
    "market_regime",
}


def get_feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS and df.schema[c].is_numeric()]


def evaluate_rule_mask(df: pl.DataFrame, conditions: list[dict[str, Any]]) -> np.ndarray:
    """Evaluate a list of threshold rules `[{'feature': ..., 'op': '>'|'<'|'>='|'<=', 'threshold': ...}]`."""
    n = df.height
    mask = np.ones(n, dtype=np.bool_)
    for cond in conditions:
        feat = cond["feature"]
        op = cond["op"]
        thr = float(cond["threshold"])
        if feat not in df.columns:
            return np.zeros(n, dtype=np.bool_)
        vals = df[feat].to_numpy().astype(np.float64)
        valid = ~np.isnan(vals)
        if op == ">":
            c_mask = valid & (vals > thr)
        elif op == ">=":
            c_mask = valid & (vals >= thr)
        elif op == "<":
            c_mask = valid & (vals < thr)
        elif op == "<=":
            c_mask = valid & (vals <= thr)
        else:
            raise ValueError(f"Unsupported operator: {op}")
        mask &= c_mask
    return mask


def compute_trade_metrics(
    returns_bps: np.ndarray,
    timestamps_ms: np.ndarray | None = None,
    min_spacing_ms: int = 0,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute realistic performance metrics & bootstrap 95% CI on selected trades.

    If `min_spacing_ms > 0`, enforces non-overlapping greedy signal spacing to prevent
    inflating trade count with adjacent correlated timestamps.
    """
    valid = ~np.isnan(returns_bps)
    rets = returns_bps[valid]
    if timestamps_ms is not None and min_spacing_ms > 0 and len(rets) > 0:
        ts_v = timestamps_ms[valid]
        keep = []
        last_t = -10**18
        for i in range(len(ts_v)):
            if ts_v[i] - last_t >= min_spacing_ms:
                keep.append(i)
                last_t = int(ts_v[i])
        rets = rets[keep]

    cnt = int(len(rets))
    if cnt == 0:
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "avg_net_return_bps": 0.0,
            "total_net_return_bps": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_bps": 0.0,
            "sharpe_per_trade": 0.0,
            "ci95_low_bps": 0.0,
            "ci95_high_bps": 0.0,
        }

    wins = rets[rets > 0.0]
    losses = rets[rets <= 0.0]
    win_rate = float(len(wins) / cnt)
    avg_ret = float(np.mean(rets))
    tot_ret = float(np.sum(rets))
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    profit_factor = gross_win / gross_loss if gross_loss > 1e-9 else (10.0 if gross_win > 0 else 0.0)
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(abs(np.mean(losses))) if len(losses) else 0.0
    payoff_ratio = avg_win / avg_loss if avg_loss > 1e-9 else (10.0 if avg_win > 0 else 0.0)

    cum = np.cumsum(rets)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) else 0.0
    std = float(np.std(rets, ddof=1)) if cnt > 1 else 0.0
    sharpe = avg_ret / std if std > 1e-9 else 0.0

    # Bootstrap 95% CI on mean net return
    rng = np.random.default_rng(seed)
    if cnt >= 5:
        boot_idx = rng.integers(0, cnt, size=(n_bootstrap, cnt))
        boot_means = np.mean(rets[boot_idx], axis=1)
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))
    else:
        ci_lo = avg_ret
        ci_hi = avg_ret

    return {
        "trade_count": cnt,
        "win_rate": round(win_rate, 4),
        "avg_net_return_bps": round(avg_ret, 4),
        "total_net_return_bps": round(tot_ret, 4),
        "payoff_ratio": round(payoff_ratio, 4),
        "profit_factor": round(min(profit_factor, 99.0), 4),
        "max_drawdown_bps": round(max_dd, 4),
        "sharpe_per_trade": round(sharpe, 4),
        "ci95_low_bps": round(ci_lo, 4),
        "ci95_high_bps": round(ci_hi, 4),
    }


def single_factor_study(
    train_df: pl.DataFrame,
    feature_cols: list[str],
    side: str = "LONG",
    n_subperiods: int = 4,
    min_spacing_ms: int = 60_000,
) -> list[dict[str, Any]]:
    """Section 10.1 Single-factor quantitative study strictly on training split."""
    ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
    y_all = train_df[ret_col].to_numpy().astype(np.float64)
    ts_all = train_df["timestamp"].to_numpy().astype(np.int64)
    valid_y = ~np.isnan(y_all)

    results: list[dict[str, Any]] = []
    for col in feature_cols:
        x_all = train_df[col].to_numpy().astype(np.float64)
        mask = valid_y & ~np.isnan(x_all) & ~np.isinf(x_all)
        n_obs = int(np.sum(mask))
        if n_obs < 50:
            continue
        x = x_all[mask]
        y = y_all[mask]
        ts = ts_all[mask]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue

        pearson = float(np.corrcoef(x, y)[0, 1])
        spearman_ic, p_val = stats.spearmanr(x, y)
        spearman_ic = float(spearman_ic) if not np.isnan(spearman_ic) else 0.0
        p_val = float(p_val) if not np.isnan(p_val) else 1.0

        # Quintile analysis (Q1 = bottom 20%, Q5 = top 20%)
        q20, q80 = np.percentile(x, [20, 80])
        top_mask = x >= q80
        bot_mask = x <= q20
        top_m = compute_trade_metrics(y[top_mask], ts[top_mask], min_spacing_ms=min_spacing_ms)
        bot_m = compute_trade_metrics(y[bot_mask], ts[bot_mask], min_spacing_ms=min_spacing_ms)

        best_tail = "TOP_Q5" if top_m["avg_net_return_bps"] >= bot_m["avg_net_return_bps"] else "BOT_Q1"
        best_m = top_m if best_tail == "TOP_Q5" else bot_m

        # Temporal IC stability across chronological sub-periods
        sub_ics = []
        edges = np.linspace(0, n_obs, n_subperiods + 1, dtype=int)
        for s in range(n_subperiods):
            xs = x[edges[s] : edges[s + 1]]
            ys = y[edges[s] : edges[s + 1]]
            if len(xs) >= 15 and np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
                ic_s = stats.spearmanr(xs, ys)[0]
                if not np.isnan(ic_s):
                    sub_ics.append(float(ic_s))
        ic_ir = float(np.mean(sub_ics) / (np.std(sub_ics) + 1e-9)) if len(sub_ics) >= 2 else 0.0
        sign_consistency = (
            float(np.mean(np.sign(sub_ics) == np.sign(spearman_ic))) if len(sub_ics) >= 2 and spearman_ic != 0 else 0.0
        )

        results.append(
            {
                "factor": col,
                "side": side,
                "n_obs": n_obs,
                "pearson_corr": round(pearson, 5),
                "spearman_ic": round(spearman_ic, 5),
                "abs_spearman_ic": round(abs(spearman_ic), 5),
                "p_value": round(p_val, 6),
                "ic_ir": round(ic_ir, 4),
                "sign_consistency": round(sign_consistency, 4),
                "best_tail": best_tail,
                "q5_mean_net_bps": top_m["avg_net_return_bps"],
                "q1_mean_net_bps": bot_m["avg_net_return_bps"],
                "q5_minus_q1_bps": round(top_m["avg_net_return_bps"] - bot_m["avg_net_return_bps"], 4),
                "best_tail_trades": best_m["trade_count"],
                "best_tail_win_rate": best_m["win_rate"],
                "best_tail_avg_net_bps": best_m["avg_net_return_bps"],
                "best_tail_payoff_ratio": best_m["payoff_ratio"],
            }
        )

    results.sort(key=lambda r: -r["abs_spearman_ic"])
    return results


# Structured domain motif templates from Section 10.2 (2 to 4 factors, thresholds discovered strictly from train)
MOTIF_TEMPLATES: list[dict[str, Any]] = [
    {
        "name": "buy_absorption_sell_reversal",
        "direction": "SHORT",
        "regime": "BUY_ABSORPTION_PROXY",
        "specs": [
            ("buy_absorption_proxy", ">", (0.55, 0.92)),
            ("cvd_price_divergence_60s", ">", (0.55, 0.92)),
            ("sell_acceleration_5s", ">", (0.50, 0.90)),
        ],
    },
    {
        "name": "sell_absorption_buy_reversal",
        "direction": "LONG",
        "regime": "SELL_ABSORPTION_PROXY",
        "specs": [
            ("sell_absorption_proxy", ">", (0.55, 0.92)),
            ("cvd_price_divergence_60s", "<", (0.08, 0.45)),
            ("buy_acceleration_5s", ">", (0.50, 0.90)),
        ],
    },
    {
        "name": "buy_exhaustion_large_sell",
        "direction": "SHORT",
        "regime": "BUY_EXHAUSTION_PROXY",
        "specs": [
            ("buy_exhaustion_score", ">", (0.55, 0.92)),
            ("buy_push_efficiency_60s", "<", (0.10, 0.50)),
            ("large_trade_ratio_10s", ">", (0.50, 0.90)),
            ("imbalance_5s", "<", (0.10, 0.45)),
        ],
    },
    {
        "name": "sell_exhaustion_large_buy",
        "direction": "LONG",
        "regime": "SELL_EXHAUSTION_PROXY",
        "specs": [
            ("sell_exhaustion_score", ">", (0.55, 0.92)),
            ("sell_push_efficiency_60s", "<", (0.10, 0.50)),
            ("large_trade_ratio_10s", ">", (0.50, 0.90)),
            ("imbalance_5s", ">", (0.55, 0.90)),
        ],
    },
    {
        "name": "buy_momentum_impact_breakout",
        "direction": "LONG",
        "regime": "BREAKOUT_UP",
        "specs": [
            ("imbalance_30s", ">", (0.55, 0.92)),
            ("buy_acceleration_10s", ">", (0.55, 0.92)),
            ("price_impact_per_100k_30s", ">", (0.50, 0.90)),
            ("trades_per_sec_10s", ">", (0.50, 0.90)),
        ],
    },
    {
        "name": "sell_momentum_impact_breakdown",
        "direction": "SHORT",
        "regime": "BREAKOUT_DOWN",
        "specs": [
            ("imbalance_30s", "<", (0.08, 0.45)),
            ("sell_acceleration_10s", ">", (0.55, 0.92)),
            ("price_impact_per_100k_30s", ">", (0.50, 0.90)),
            ("trades_per_sec_10s", ">", (0.50, 0.90)),
        ],
    },
    {
        "name": "multiscale_flow_alignment_long",
        "direction": "LONG",
        "regime": "BUY_ACCELERATION",
        "specs": [
            ("imbalance_5s", ">", (0.55, 0.92)),
            ("imbalance_60s", ">", (0.55, 0.92)),
            ("imbalance_300s", ">", (0.50, 0.88)),
        ],
    },
    {
        "name": "multiscale_flow_alignment_short",
        "direction": "SHORT",
        "regime": "SELL_ACCELERATION",
        "specs": [
            ("imbalance_5s", "<", (0.08, 0.45)),
            ("imbalance_60s", "<", (0.08, 0.45)),
            ("imbalance_300s", "<", (0.12, 0.50)),
        ],
    },
]


def _extract_tree_rules(
    train_df: pl.DataFrame,
    feature_cols: list[str],
    side: str,
    max_depth: int = 3,
    min_samples_leaf: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train a shallow interpretable DecisionTree strictly on train_df and extract positive-expectancy leaves."""
    ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
    y_ret = train_df[ret_col].to_numpy().astype(np.float64)
    valid = ~np.isnan(y_ret)
    if np.sum(valid) < min_samples_leaf * 3:
        return []

    X = np.column_stack(
        [np.nan_to_num(train_df[c].to_numpy().astype(np.float64)[valid], nan=0.0, posinf=0.0, neginf=0.0) for c in feature_cols]
    )
    y_bin = (y_ret[valid] > 0.0).astype(np.int64)
    if len(np.unique(y_bin)) < 2:
        return []
    w = (
        train_df["sample_weight"].to_numpy().astype(np.float64)[valid]
        if "sample_weight" in train_df.columns
        else np.ones(len(y_bin))
    )

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X, y_bin, sample_weight=w)

    tree = clf.tree_
    extracted: list[dict[str, Any]] = []

    def dfs(node: int, path: list[dict[str, Any]]):
        if tree.feature[node] == -2:  # Leaf
            if 2 <= len(path) <= 4:
                extracted.append({"conditions": list(path), "side": side})
            return
        fname = feature_cols[tree.feature[node]]
        thr = float(tree.threshold[node])
        dfs(tree.children_left[node], path + [{"feature": fname, "op": "<=", "threshold": round(thr, 6)}])
        dfs(tree.children_right[node], path + [{"feature": fname, "op": ">", "threshold": round(thr, 6)}])

    dfs(0, [])
    return extracted


def run_lightgbm_benchmark(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: list[str],
    side: str = "LONG",
    min_spacing_ms: int = 60_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a strictly chronological LightGBM benchmark (train -> early-stop val -> untouched test)."""
    ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"

    def prep(df: pl.DataFrame):
        y_ret = df[ret_col].to_numpy().astype(np.float64)
        valid = ~np.isnan(y_ret)
        X = np.column_stack(
            [np.nan_to_num(df[c].to_numpy().astype(np.float64)[valid], nan=0.0, posinf=0.0, neginf=0.0) for c in feature_cols]
        )
        y_bin = (y_ret[valid] > 0.0).astype(np.int64)
        ts = df["timestamp"].to_numpy().astype(np.int64)[valid]
        w = df["sample_weight"].to_numpy().astype(np.float64)[valid] if "sample_weight" in df.columns else np.ones(len(y_bin))
        return X, y_bin, y_ret[valid], ts, w

    X_tr, y_tr, r_tr, ts_tr, w_tr = prep(train_df)
    X_va, y_va, r_va, ts_va, w_va = prep(val_df)
    X_te, y_te, r_te, ts_te, _ = prep(test_df)

    if len(y_tr) < 50 or len(y_va) < 20 or len(y_te) < 20 or len(np.unique(y_tr)) < 2:
        return {"side": side, "status": "insufficient_samples"}

    if lgb is not None:
        backend = "lightgbm"
        model = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.04,
            num_leaves=15,
            max_depth=4,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            n_jobs=4,
        )
        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            eval_sample_weight=[w_va],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        imp = model.feature_importances_
        top_imp = sorted(
            [{"feature": feature_cols[i], "importance": int(imp[i])} for i in range(len(feature_cols)) if imp[i] > 0],
            key=lambda r: -r["importance"],
        )[:20]
    else:
        # LightGBM-equivalent histogram GBDT fallback when macOS libomp is not installed system-wide
        backend = "sklearn_hist_gbdt"
        model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.04,
            max_leaf_nodes=15,
            max_depth=4,
            min_samples_leaf=30,
            l2_regularization=5.0,
            class_weight="balanced",
            early_stopping=True,
            random_state=seed,
        )
        model.fit(X_tr, y_tr, sample_weight=w_tr)
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        # Compute lightweight permutation proxy on validation set for top-20 features
        base_auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.5
        rng = np.random.default_rng(seed)
        top_imp = []
        # Check top 40 highest-variance features to keep runtime tiny
        stds = np.std(X_va, axis=0)
        cand_cols = np.argsort(-stds)[:40]
        for ci in cand_cols:
            X_perm = X_va.copy()
            X_perm[:, ci] = rng.permutation(X_perm[:, ci])
            perm_auc = roc_auc_score(y_va, model.predict_proba(X_perm)[:, 1]) if len(np.unique(y_va)) == 2 else 0.5
            drop = base_auc - perm_auc
            if drop > 0:
                top_imp.append({"feature": feature_cols[int(ci)], "importance": round(float(drop), 5)})
        top_imp.sort(key=lambda r: -r["importance"])
        top_imp = top_imp[:20]

    # Pick probability threshold strictly on validation set (top 10% highest prob)
    thr = float(np.percentile(p_va, 90))
    va_metrics = compute_trade_metrics(r_va[p_va >= thr], ts_va[p_va >= thr], min_spacing_ms=min_spacing_ms)
    te_metrics = compute_trade_metrics(r_te[p_te >= thr], ts_te[p_te >= thr], min_spacing_ms=min_spacing_ms)

    val_auc = round(float(roc_auc_score(y_va, p_va)), 4) if len(np.unique(y_va)) == 2 else None
    test_auc = round(float(roc_auc_score(y_te, p_te)), 4) if len(np.unique(y_te)) == 2 else None

    return {
        "side": side,
        "backend": backend,
        "status": "ok",
        "prob_threshold_from_val": round(thr, 4),
        "val_auc": val_auc,
        "test_auc": test_auc,
        "val_top_decile_metrics": va_metrics,
        "test_top_decile_metrics": te_metrics,
        "top_feature_importances": top_imp,
    }


def discover_strategies(
    dataset_df: pl.DataFrame,
    split: PurgedTimeSplit,
    execution_assumptions: dict[str, Any],
    stop_loss_bps: float = 15.0,
    take_profit_bps: float = 20.0,
    max_holding_seconds: int = 60,
    min_trades_train: int = 25,
    min_trades_val: int = 8,
    optuna_trials: int = 35,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 7: Full automated strategy discovery with strict chronological train/val/test separation.

    1. Feature ranking & threshold optimization run EXCLUSIVELY on `train_df`.
    2. Candidate filtering/ranking uses `val_df`.
    3. `test_df` is evaluated ONCE on frozen strategies (never fed back into optimization).
    4. Both passing AND failed strategies are returned transparently.
    """
    train_df = dataset_df[split.train_indices.tolist()]
    val_df = dataset_df[split.val_indices.tolist()]
    test_df = dataset_df[split.test_indices.tolist()]

    feat_cols = get_feature_columns(dataset_df)
    min_spacing_ms = max_holding_seconds * 1000

    # 1. Single-factor studies strictly on training data
    sf_long = single_factor_study(train_df, feat_cols, side="LONG", min_spacing_ms=min_spacing_ms)
    sf_short = single_factor_study(train_df, feat_cols, side="SHORT", min_spacing_ms=min_spacing_ms)

    top_long_feats = [r["factor"] for r in sf_long[:20]]
    top_short_feats = [r["factor"] for r in sf_short[:20]]

    candidate_specs: list[dict[str, Any]] = []

    # 2. Motif rules optimized strictly on training set via Optuna
    for motif in MOTIF_TEMPLATES:
        available = [sp for sp in motif["specs"] if sp[0] in feat_cols]
        if len(available) < 2:
            continue
        side = motif["direction"]
        ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        y_tr = train_df[ret_col].to_numpy().astype(np.float64)
        ts_tr = train_df["timestamp"].to_numpy().astype(np.int64)

        # Precompute quantiles on train_df
        q_maps = {}
        for fname, _, _ in available:
            vals = train_df[fname].to_numpy().astype(np.float64)
            vals = vals[~np.isnan(vals)]
            if len(vals) < 30:
                q_maps[fname] = None
            else:
                q_maps[fname] = vals

        if any(v is None for v in q_maps.values()):
            continue

        def objective(trial: optuna.Trial) -> float:
            conds = []
            for fname, op, (q_lo, q_hi) in available:
                q = trial.suggest_float(f"q_{fname}", q_lo, q_hi)
                thr = float(np.quantile(q_maps[fname], q))
                conds.append({"feature": fname, "op": op, "threshold": thr})
            mask = evaluate_rule_mask(train_df, conds)
            m = compute_trade_metrics(y_tr[mask], ts_tr[mask], min_spacing_ms=min_spacing_ms, n_bootstrap=20)
            if m["trade_count"] < min_trades_train:
                return -1000.0 + m["trade_count"]
            # Optimize mean net return regularized by sqrt(trade_count) and drawdown
            return m["avg_net_return_bps"] * np.sqrt(min(m["trade_count"], 100) / 25.0) - 0.02 * m["max_drawdown_bps"]

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=optuna_trials, show_progress_bar=False)

        best_conds = []
        for fname, op, _ in available:
            q = study.best_params[f"q_{fname}"]
            thr = float(np.quantile(q_maps[fname], q))
            best_conds.append({"feature": fname, "op": op, "threshold": round(thr, 6)})

        candidate_specs.append(
            {
                "name": f"motif_{motif['name']}",
                "direction": side,
                "regime": motif["regime"],
                "conditions": best_conds,
            }
        )

    # 3. Shallow Decision Tree interpretable rules strictly from top-IC factors on train_df
    for side, top_feats in (("LONG", top_long_feats), ("SHORT", top_short_feats)):
        if len(top_feats) < 3:
            continue
        tree_rules = _extract_tree_rules(
            train_df, top_feats, side=side, max_depth=3, min_samples_leaf=max(min_trades_train, 25), seed=seed
        )
        # Keep top 5 rules by train expectancy
        ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        y_tr = train_df[ret_col].to_numpy().astype(np.float64)
        ts_tr = train_df["timestamp"].to_numpy().astype(np.int64)
        scored = []
        for idx_r, r in enumerate(tree_rules):
            mask = evaluate_rule_mask(train_df, r["conditions"])
            m = compute_trade_metrics(y_tr[mask], ts_tr[mask], min_spacing_ms=min_spacing_ms, n_bootstrap=20)
            if m["trade_count"] >= min_trades_train:
                scored.append((m["avg_net_return_bps"], idx_r, r))
        scored.sort(key=lambda x: -x[0])
        for rank_i, (_, _, r) in enumerate(scored[:4]):
            candidate_specs.append(
                {
                    "name": f"tree_{side.lower()}_rule_{rank_i + 1}",
                    "direction": side,
                    "regime": "DATA_DRIVEN_TREE",
                    "conditions": r["conditions"],
                }
            )

    # 4. Evaluate EVERY frozen candidate across Train, Val, and untouched Test
    train_period_str = f"{split.train_start_ts}..{split.train_end_ts}"
    val_period_str = f"{split.val_start_ts}..{split.val_end_ts}"
    test_period_str = f"{split.test_start_ts}..{split.test_end_ts}"

    strategies: list[DiscoveredStrategy] = []
    for idx_s, spec in enumerate(candidate_specs):
        side = spec["direction"]
        ret_col = "long_net_return_bps" if side == "LONG" else "short_net_return_bps"
        conds = spec["conditions"]

        tr_mask = evaluate_rule_mask(train_df, conds)
        va_mask = evaluate_rule_mask(val_df, conds)
        te_mask = evaluate_rule_mask(test_df, conds)

        tr_m = compute_trade_metrics(
            train_df[ret_col].to_numpy()[tr_mask],
            train_df["timestamp"].to_numpy()[tr_mask],
            min_spacing_ms=min_spacing_ms,
            seed=seed,
        )
        va_m = compute_trade_metrics(
            val_df[ret_col].to_numpy()[va_mask],
            val_df["timestamp"].to_numpy()[va_mask],
            min_spacing_ms=min_spacing_ms,
            seed=seed,
        )
        te_m = compute_trade_metrics(
            test_df[ret_col].to_numpy()[te_mask],
            test_df["timestamp"].to_numpy()[te_mask],
            min_spacing_ms=min_spacing_ms,
            seed=seed,
        )

        # Strict scientific OOS pass criteria (never lower standards!)
        failures: list[str] = []
        if tr_m["trade_count"] < min_trades_train:
            failures.append(f"insufficient_train_trades ({tr_m['trade_count']} < {min_trades_train})")
        if tr_m["avg_net_return_bps"] <= 0.0:
            failures.append(f"negative_train_net_return ({tr_m['avg_net_return_bps']:.2f} bps)")
        if va_m["trade_count"] < min_trades_val:
            failures.append(f"insufficient_val_trades ({va_m['trade_count']} < {min_trades_val})")
        if va_m["avg_net_return_bps"] <= 0.0:
            failures.append(f"negative_val_net_return ({va_m['avg_net_return_bps']:.2f} bps)")
        if te_m["trade_count"] < min_trades_val:
            failures.append(f"insufficient_test_trades ({te_m['trade_count']} < {min_trades_val})")
        if te_m["avg_net_return_bps"] <= 0.0:
            failures.append(f"negative_test_net_return ({te_m['avg_net_return_bps']:.2f} bps)")
        if te_m["ci95_low_bps"] <= 0.0 and te_m["avg_net_return_bps"] > 0.0:
            failures.append(
                f"test_95pct_ci_includes_zero ([{te_m['ci95_low_bps']:.2f}, {te_m['ci95_high_bps']:.2f}] bps)"
            )

        passed_oos = len(failures) == 0

        # Stability score combining sign consistency across splits & Sharpe
        pos_splits = sum(
            1 for m in (tr_m, va_m, te_m) if m["trade_count"] >= 5 and m["avg_net_return_bps"] > 0.0
        )
        stability = round(
            (pos_splits / 3.0) * 0.6 + 0.4 * float(np.tanh(max(va_m["sharpe_per_trade"], 0.0))),
            4,
        )

        strat = DiscoveredStrategy(
            strategy_id=f"STRAT_{idx_s + 1:03d}",
            strategy_name=spec["name"],
            direction=side,
            market_regime=spec["regime"],
            entry_conditions=conds,
            exit_conditions=[
                {"type": "take_profit", "bps": take_profit_bps},
                {"type": "stop_loss", "bps": stop_loss_bps},
                {"type": "max_holding", "seconds": max_holding_seconds},
            ],
            stop_loss_bps=stop_loss_bps,
            take_profit_bps=take_profit_bps,
            max_holding_seconds=max_holding_seconds,
            training_period=train_period_str,
            validation_period=val_period_str,
            trade_count=te_m["trade_count"],
            win_rate=te_m["win_rate"],
            profit_factor=te_m["profit_factor"],
            average_net_return_bps=te_m["avg_net_return_bps"],
            max_drawdown=te_m["max_drawdown_bps"],
            stability_score=stability,
            execution_assumptions=execution_assumptions,
            test_period=test_period_str,
            train_metrics=tr_m,
            val_metrics=va_m,
            test_metrics=te_m,
            passed_oos=passed_oos,
            failure_reasons=failures,
        )
        strategies.append(strat)

    # Sort by validation performance (NEVER by test performance, to avoid selection bias!)
    strategies.sort(key=lambda s: (-int(s.val_metrics["trade_count"] >= min_trades_val), -s.val_metrics["avg_net_return_bps"]))

    # 5. LightGBM nonlinear benchmark for LONG and SHORT
    lgb_long = run_lightgbm_benchmark(train_df, val_df, test_df, feat_cols, side="LONG", min_spacing_ms=min_spacing_ms, seed=seed)
    lgb_short = run_lightgbm_benchmark(train_df, val_df, test_df, feat_cols, side="SHORT", min_spacing_ms=min_spacing_ms, seed=seed)

    return {
        "single_factor_long": sf_long,
        "single_factor_short": sf_short,
        "strategies": strategies,
        "passed_oos_count": sum(1 for s in strategies if s.passed_oos),
        "total_candidates": len(strategies),
        "lgbm_benchmark": {"LONG": lgb_long, "SHORT": lgb_short},
    }
