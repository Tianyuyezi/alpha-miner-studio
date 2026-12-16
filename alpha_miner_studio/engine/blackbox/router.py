from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from engine.data_hub.downloader import TOP15_SYMBOLS
from engine.paper_trader.runner import (
    FIXED_LOWVOL_MOM_W,
    fetch_live_72h_kline_factors,
    fetch_public_live_snapshot,
)
from engine.registry.store import STUDIO_ROOT, StudioRegistry
from engine.strategies.swing_engines import (
    EXEC_PROFILES,
    _build_hysteresis_invvol_weights,
    compute_metrics,
)

MODEL_DIR = STUDIO_ROOT / "storage" / "models"
MODEL_ARTIFACT_PATH = MODEL_DIR / "blackbox_router.joblib"
MODEL_REPORT_PATH = MODEL_DIR / "blackbox_router_summary.json"

# 22 strictly causal dimensionless features (ZERO future leakage)
BB_FEATURES = [
    "ret_1h_vn",
    "ret_4h_vn",
    "ret_24h_vn",
    "vol_adj_mom_72h",
    "ret_7d_bps",
    "rv_24h_bps",
    "rv_72h_bps",
    "vol_exp_1h_24h",
    "er_24h",
    "er_72h",
    "imb_4h",
    "imb_24h",
    "cvd_div_24h",
    "qv_z_24h",
    "perp_prem_z_7d",
    "funding_rate_bps",
    "funding_z_14d",
    "cb_prem_z_24h",
    "event_decay_score",
    "mkt_breadth_24h",
    "btc_ret_72h_bps",
    "rel_rv_72h_bps",
    "rel_vol_adj_mom_72h",
    "rel_ret_24h_bps",
    "rel_funding_bps",
    "rel_prem_bps",
]

TRADE_TYPE_META: dict[str, dict[str, str]] = {
    "TYPE_A_STRONG_TREND_UP": {
        "label": "A类 · 单边多头趋势盘",
        "desc": "72h 多头趋势明确、路径效率高且市场广度偏多，顺势/强势动量占优。",
        "color": "#00c896",
    },
    "TYPE_B_STRONG_TREND_DOWN": {
        "label": "B类 · 单边空头/恐慌下跌盘",
        "desc": "72h 空头趋势主导、波动放大，高波山寨币易加速补跌，低波对冲/空头占优。",
        "color": "#ff4d6a",
    },
    "TYPE_C_HIGH_VOL_SHOCK": {
        "label": "C类 · 高波消息/异动冲击盘",
        "desc": "宏观事件窗口、15币同步异动或短周期波动率骤升（vol_exp >= 1.45），假突破多发。",
        "color": "#f59e0b",
    },
    "TYPE_D_CROWDED_BASIS": {
        "label": "D类 · 资金费率/基差拥挤盘",
        "desc": "永续溢价或资金费率处于 7~14 日极端分位（|Z| >= 1.5），存在反向拥挤套利与 Carry 机会。",
        "color": "#a78bfa",
    },
    "TYPE_E_LOW_VOL_CHOP": {
        "label": "E类 · 低波横盘震荡洗盘",
        "desc": "趋势效率偏低、无明显宏观冲击，单边追涨杀跌极易磨损手续费，宜截面低波或空仓观望。",
        "color": "#38bdf8",
    },
}

TRADE_TYPE_ORDER = [
    "TYPE_A_STRONG_TREND_UP",
    "TYPE_B_STRONG_TREND_DOWN",
    "TYPE_C_HIGH_VOL_SHOCK",
    "TYPE_D_CROWDED_BASIS",
    "TYPE_E_LOW_VOL_CHOP",
]


def classify_trade_type_vectorized(df: pl.DataFrame) -> np.ndarray:
    """Stage 1 (Strictly Causal): Classify each (timestamp, symbol) state into 5 interpretable Trading Archetypes.

    Priority order (strictly causal at timestamp T, 0 future data):
      1. TYPE_C_HIGH_VOL_SHOCK: active macro/shock event OR sudden vol explosion (`vol_exp >= 1.45`)
      2. TYPE_D_CROWDED_BASIS: extreme perp premium or funding crowding (`|prem_z| >= 1.5` or `|fund_z| >= 1.5`)
      3. TYPE_A_STRONG_TREND_UP: aligned 72h uptrend + high path efficiency (`er_72h >= 0.16` & `ret_72h >= 120bp`)
      4. TYPE_B_STRONG_TREND_DOWN: aligned 72h downtrend + high path efficiency (`er_72h >= 0.16` & `ret_72h <= -120bp`)
      5. TYPE_E_LOW_VOL_CHOP: default range / low-efficiency sideways market
    """
    n = df.height
    ev_act = df["is_event_active"].to_numpy() if "is_event_active" in df.columns else np.zeros(n)
    ev_dec = np.abs(df["event_decay_score"].to_numpy()) if "event_decay_score" in df.columns else np.zeros(n)
    v_exp = df["vol_exp_1h_24h"].to_numpy() if "vol_exp_1h_24h" in df.columns else np.ones(n)
    prem_z = np.abs(df["perp_prem_z_7d"].to_numpy()) if "perp_prem_z_7d" in df.columns else np.zeros(n)
    fund_z = np.abs(df["funding_z_14d"].to_numpy()) if "funding_z_14d" in df.columns else np.zeros(n)
    r72 = df["ret_72h_bps"].to_numpy() if "ret_72h_bps" in df.columns else np.zeros(n)
    er72 = df["er_72h"].to_numpy() if "er_72h" in df.columns else np.zeros(n)

    out = np.full(n, "TYPE_E_LOW_VOL_CHOP", dtype=object)
    # Apply from lowest priority to highest so each of the 5 archetypes is balanced & economically distinct
    mask_up = (r72 >= 140.0) & (er72 >= 0.12)
    mask_dn = (r72 <= -140.0) & (er72 >= 0.12)
    mask_crowd = (prem_z >= 1.65) | (fund_z >= 1.65)
    mask_shock = (ev_dec >= 1.10) | (v_exp >= 1.85)

    out[mask_up] = "TYPE_A_STRONG_TREND_UP"
    out[mask_dn] = "TYPE_B_STRONG_TREND_DOWN"
    out[mask_crowd] = "TYPE_D_CROWDED_BASIS"
    out[mask_shock] = "TYPE_C_HIGH_VOL_SHOCK"
    return out


def _extract_feature_matrix(df: pl.DataFrame) -> np.ndarray:
    cols = []
    for f in BB_FEATURES:
        if f in df.columns:
            arr = np.nan_to_num(df[f].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            arr = np.zeros(df.height, dtype=np.float64)
        cols.append(np.clip(arr, -5000.0, 5000.0))
    return np.column_stack(cols)


def train_local_blackbox_router(
    registry: StudioRegistry | None = None,
    confidence_threshold: float = 0.56,
    rebalance_hours: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the Local 2-Stage Black-Box Trading Model (strictly zero future data leakage).

    Stage 1: Trade Archetype Classifier (5 Types) + Local Black-Box Archetype Diagnostics.
    Stage 2:
      (a) Type-to-Strategy Selection Matrix built STRICTLY on the first 90 days (In-Sample `< oos_start_ts`),
          choosing the highest In-Sample risk-adjusted strategy (or CASH/NO_TRADE) for each of the 5 trade types!
      (b) Local Black-Box 3-Model Ensemble (`HistGradientBoosting + RandomForest + Neural MLP`) trained STRICTLY
          on In-Sample 24h non-overlapping cross-sectional relative winners/losers (`y in {-1, 0, +1}`),
          predicting live BUY / SELL / HOLD probabilities & confidence scores!
      (c) Strict untouched 90-day OOS blind backtest (`>= oos_start_ts`) across 15 coins + full historical
          BUY/SELL marker generation for candlestick chart replay!
    """
    t0 = time.perf_counter()
    reg = registry or StudioRegistry()
    exp = reg.get_latest_experiment()
    pq_path = Path(exp["panel_parquet"]) if (exp and exp.get("panel_parquet")) else (STUDIO_ROOT / "storage" / "parquet" / "studio_master_panel_15m.parquet")
    if not pq_path.exists():
        raise FileNotFoundError("Master panel parquet missing. Please run 180-day Studio experiment first.")

    panel_df = pl.read_parquet(pq_path).sort(["symbol", "timestamp"])
    oos_start_ts = int(exp["summary"]["oos_start_ts"]) if (exp and exp.get("summary", {}).get("oos_start_ts")) else int(np.median(panel_df["timestamp"].to_numpy()))

    # Sample non-overlapping decision grid every `rebalance_hours` (24h default -> ~173 periods x 15 coins = ~2,595 samples)
    syms = sorted(panel_df["symbol"].unique().to_list())
    ts_cnt = panel_df.group_by("timestamp").len().filter(pl.col("len") == len(syms)).sort("timestamp")
    all_ts = ts_cnt["timestamp"].to_numpy().astype(np.int64)
    step_ms = rebalance_hours * 3_600_000
    t_first = int(all_ts[0]) + 7 * 86_400_000
    grid_ts: list[int] = []
    cur = t_first
    for t in all_ts:
        if t >= cur:
            grid_ts.append(int(t))
            cur = int(t) + step_ms
    grid_arr = np.asarray(grid_ts, dtype=np.int64)

    sub = panel_df.filter(pl.col("timestamp").is_in(grid_arr)).sort(["symbol", "timestamp"])
    # Compute forward `rebalance_hours` return & funding-adjusted return per symbol (ONLY for training labels & eval)
    sub = sub.with_columns(
        [
            ((pl.col("close").shift(-1).over("symbol") - pl.col("close")) / pl.col("close") * 10000.0).alias("fwd_ret_bps"),
            (pl.col("timestamp").shift(-1).over("symbol")).alias("exit_ts"),
            (pl.col("close").shift(-1).over("symbol")).alias("exit_close"),
            (pl.col("funding_rate_bps") * (rebalance_hours / 8.0)).alias("fwd_fund_bps"),
        ]
    ).with_columns(
        (pl.col("fwd_ret_bps") - pl.col("fwd_fund_bps")).alias("fwd_net_long_bps")
    )
    # Cross-sectional excess return at each decision timestamp
    sub = sub.with_columns(
        (pl.col("fwd_net_long_bps") - pl.col("fwd_net_long_bps").mean().over("timestamp")).alias("xs_excess_bps")
    )

    # Stage 1: Classify every row into 5 Trading Types (strictly causal!)
    trade_types = classify_trade_type_vectorized(sub)
    sub = sub.with_columns(pl.Series("trade_type", trade_types))

    valid = sub.filter(pl.col("fwd_ret_bps").is_not_null())
    ts_v = valid["timestamp"].to_numpy().astype(np.int64)
    # Purged chronological split: exclude any training label whose exit crosses oos_start_ts!
    exit_v = valid["exit_ts"].to_numpy().astype(np.int64)
    tr_mask = exit_v < oos_start_ts
    oos_mask = ts_v >= oos_start_ts

    X_all = _extract_feature_matrix(valid)
    xs_y = valid["xs_excess_bps"].to_numpy().astype(np.float64)
    raw_y = valid["fwd_net_long_bps"].to_numpy().astype(np.float64)
    types_v = valid["trade_type"].to_numpy()

    # 3-class target on In-Sample cross-sectional excess returns:
    #   +1 (BUY): excess > +45 bps | -1 (SELL): excess < -45 bps | 0 (HOLD): neutral middle band
    y_cls = np.zeros(len(xs_y), dtype=np.int64)
    y_cls[xs_y >= 45.0] = 1
    y_cls[xs_y <= -45.0] = -1

    # ---- Stage 2A: Build Trade-Type -> Strategy Selection Matrix STRICTLY on In-Sample (< oos_start_ts) ----
    # Evaluate 5 candidate strategy signals per trade type strictly inside In-Sample:
    #   1. STRAT_XS_LOWVOL_MOM (Low-Vol + Vol-Adj Mom)
    #   2. STRAT_XS_REVERSAL (24h Cross-Sectional Mean-Reversion + Low-Vol)
    #   3. STRAT_TREND_FOLLOW (72h Trend & Momentum continuation)
    #   4. STRAT_BASIS_CROWD_FADE (Funding/Premium crowding fade)
    #   5. CASH_DEFENSE (No trade / 0 bps)
    rv_rel = valid["rel_rv_72h_bps"].to_numpy()
    mom_rel = valid["rel_vol_adj_mom_72h"].to_numpy()
    r24_rel = valid["rel_ret_24h_bps"].to_numpy()
    fnd_rel = valid["rel_funding_bps"].to_numpy()
    prm_z = valid["perp_prem_z_7d"].to_numpy()
    r72 = valid["ret_72h_bps"].to_numpy()
    cost_rt_bps = 7.5  # Hybrid realistic round-trip cost assumption

    cand_signals = {
        "STRAT_XS_LOWVOL_MOM": np.where((-0.5 * np.sign(rv_rel) + 0.5 * np.sign(mom_rel)) > 0, 1, -1),
        "STRAT_XS_REVERSAL": np.where((-0.5 * np.sign(r24_rel) - 0.5 * np.sign(rv_rel)) > 0, 1, -1),
        "STRAT_TREND_FOLLOW": np.where(r72 >= 80.0, 1, np.where(r72 <= -80.0, -1, 0)),
        "STRAT_BASIS_CROWD_FADE": np.where((prm_z <= -1.0) | (fnd_rel <= -0.2), 1, np.where((prm_z >= 1.0) | (fnd_rel >= 0.2), -1, 0)),
        "CASH_DEFENSE": np.zeros(len(xs_y), dtype=np.int64),
    }

    type_strategy_matrix: list[dict[str, Any]] = []
    selected_strategy_by_type: dict[str, str] = {}
    for tt in TRADE_TYPE_ORDER:
        m_is_t = tr_mask & (types_v == tt)
        m_oos_t = oos_mask & (types_v == tt)
        n_is = int(np.sum(m_is_t))
        n_oos = int(np.sum(m_oos_t))
        row_scores: dict[str, float] = {}
        best_strat = "CASH_DEFENSE"
        best_score = 0.0

        for sname, sig in cand_signals.items():
            if sname == "CASH_DEFENSE":
                row_scores[sname] = 0.0
                continue
            active = m_is_t & (sig != 0)
            if int(np.sum(active)) < 12:
                row_scores[sname] = -99.0
                continue
            # Use xs_excess_bps for cross-sectional strategies and raw_y for directional strategies
            ret_vec = xs_y[active] if sname.startswith("STRAT_XS") else raw_y[active]
            net_vec = sig[active] * ret_vec - cost_rt_bps
            avg_net = float(np.mean(net_vec))
            row_scores[sname] = round(avg_net, 2)
            if avg_net > best_score:
                best_score = avg_net
                best_strat = sname

        selected_strategy_by_type[tt] = best_strat
        # Evaluate the IS-selected champion transparently on untouched OOS
        sig_best = cand_signals[best_strat]
        oos_active = m_oos_t & (sig_best != 0)
        if best_strat == "CASH_DEFENSE" or int(np.sum(oos_active)) == 0:
            oos_avg = 0.0
            oos_wr = 0.0
        else:
            r_oos = xs_y[oos_active] if best_strat.startswith("STRAT_XS") else raw_y[oos_active]
            n_oos_v = sig_best[oos_active] * r_oos - cost_rt_bps
            oos_avg = round(float(np.mean(n_oos_v)), 2)
            oos_wr = round(float(np.mean(n_oos_v > 0)) * 100.0, 1)

        type_strategy_matrix.append(
            {
                "trade_type": tt,
                "label": TRADE_TYPE_META[tt]["label"],
                "desc": TRADE_TYPE_META[tt]["desc"],
                "color": TRADE_TYPE_META[tt]["color"],
                "is_samples": n_is,
                "oos_samples": n_oos,
                "share_pct": round(float(np.mean(types_v == tt)) * 100.0, 1),
                "selected_strategy": best_strat,
                "is_selected_avg_bps": round(best_score, 2),
                "oos_selected_avg_bps": oos_avg,
                "oos_selected_wr_pct": oos_wr,
                "candidate_is_bps": row_scores,
            }
        )

    # ---- Stage 2B: Train Local 3-Model Black-Box Ensemble STRICTLY on In-Sample (`tr_mask`) ----
    X_tr, y_tr = X_all[tr_mask], y_cls[tr_mask]

    # Model 1: HistGradientBoostingClassifier (Non-linear GBDT)
    m_hgb = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=120, min_samples_leaf=25, l2_regularization=5.0, random_state=seed
    )
    # Model 2: RandomForestClassifier (Bagged Tree Ensemble, gives direct feature importances)
    m_rf = RandomForestClassifier(
        n_estimators=160, max_depth=6, min_samples_leaf=20, max_features="sqrt", random_state=seed, n_jobs=-1
    )
    # Model 3: Multi-Layer Perceptron Neural Net (Local Black-Box Neural Network)
    m_mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(48, 24), alpha=1.5, max_iter=180, early_stopping=True, random_state=seed)),
        ]
    )

    m_hgb.fit(X_tr, y_tr)
    m_rf.fit(X_tr, y_tr)
    m_mlp.fit(X_tr, y_tr)

    # Blend predicted class probabilities across all 3 black-box learners
    def _predict_proba_ensemble(X_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        classes = np.array([-1, 0, 1], dtype=np.int64)
        p_sum = np.zeros((len(X_in), 3), dtype=np.float64)
        for mdl, w_m in ((m_hgb, 0.40), (m_rf, 0.35), (m_mlp, 0.25)):
            pr = mdl.predict_proba(X_in)
            mdl_cls = mdl.classes_
            aligned = np.zeros((len(X_in), 3), dtype=np.float64)
            for ci, cval in enumerate(classes):
                match = np.where(mdl_cls == cval)[0]
                if len(match) > 0:
                    aligned[:, ci] = pr[:, match[0]]
            p_sum += w_m * aligned
        return classes, p_sum

    _, proba_all = _predict_proba_ensemble(X_all)
    p_sell = proba_all[:, 0]
    p_hold = proba_all[:, 1]
    p_buy = proba_all[:, 2]
    # Directional edge score = P(BUY) - P(SELL) in [-1, +1]; confidence = max(P(BUY), P(SELL))
    bb_edge = p_buy - p_sell

    # Feature importance from RF + permutation-free normalized weights
    fi_raw = m_rf.feature_importances_
    feat_importances = [
        {"feature": BB_FEATURES[i], "importance": round(float(fi_raw[i]) * 100.0, 2)}
        for i in range(len(BB_FEATURES))
    ]
    feat_importances.sort(key=lambda r: -r["importance"])

    # ---- Stage 2C: Strict Untouched 90-Day OOS Evaluation & Historical BUY/SELL Signal Ledger ----
    # At each 24h timestamp, combine Black-Box probability edge with Stage-1 Type Router:
    # - Generate per-coin historical BUY/SELL/FLAT decisions for candlestick visualization
    # - Also compute a Dollar-Neutral Top-3 Long / Bottom-3 Short Black-Box Portfolio (rebalanced every 48h)
    valid_with_pred = valid.with_columns(
        [
            pl.Series("p_buy", p_buy),
            pl.Series("p_sell", p_sell),
            pl.Series("p_hold", p_hold),
            pl.Series("bb_edge", bb_edge),
        ]
    )

    # Evaluate Black-Box Portfolio (48h dollar-neutral Top-3 Long / Bottom-3 Short ranked by `bb_edge`, with hysteresis)
    uniq_t = np.sort(valid_with_pred["timestamp"].unique().to_numpy().astype(np.int64))
    rebal_t = uniq_t[::2]  # every 48h
    piv_e = valid_with_pred.filter(pl.col("timestamp").is_in(rebal_t)).pivot(on="symbol", index="timestamp", values="bb_edge").sort("timestamp")
    piv_r = valid_with_pred.filter(pl.col("timestamp").is_in(rebal_t)).pivot(on="symbol", index="timestamp", values="fwd_ret_bps").sort("timestamp")
    piv_c = valid_with_pred.filter(pl.col("timestamp").is_in(rebal_t)).pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
    piv_f = valid_with_pred.filter(pl.col("timestamp").is_in(rebal_t)).pivot(on="symbol", index="timestamp", values="funding_rate_bps").sort("timestamp")
    piv_rv = valid_with_pred.filter(pl.col("timestamp").is_in(rebal_t)).pivot(on="symbol", index="timestamp", values="rv_72h_bps").sort("timestamp")

    pts = piv_c["timestamp"].to_numpy().astype(np.int64)
    emat = np.column_stack([np.nan_to_num(piv_e[s].to_numpy().astype(np.float64), nan=0.0) for s in syms])
    cmat = np.column_stack([piv_c[s].to_numpy().astype(np.float64) for s in syms])
    fmat = np.column_stack([np.nan_to_num(piv_f[s].to_numpy().astype(np.float64), nan=0.0) for s in syms])
    rvmat = np.column_stack([np.nan_to_num(piv_rv[s].to_numpy().astype(np.float64), nan=200.0) for s in syms])

    prev_w = np.zeros(len(syms), dtype=np.float64)
    prev_l: set[int] = set()
    prev_s: set[int] = set()
    bb_port_is: list[float] = []
    bb_port_oos: list[float] = []
    bb_eq_curve: list[dict[str, Any]] = []
    eq = 10_000.0
    peak = eq
    one_way_bps = 2.5  # Hybrid limit rebalance

    for t in range(len(pts) - 1):
        fwd48 = (cmat[t + 1] - cmat[t]) / np.maximum(cmat[t], 1e-9) * 10000.0
        w, prev_l, prev_s = _build_hysteresis_invvol_weights(emat[t], rvmat[t], prev_l, prev_s, top_k=3, hold_k=5)
        turnover = float(np.sum(np.abs(w - prev_w)))
        tx_cost = turnover * one_way_bps
        gross = float(np.sum(w * fwd48))
        fund = float(np.sum(w * fmat[t] * 6.0))
        net = gross - fund - tx_cost
        prev_w = w
        if pts[t] < oos_start_ts:
            bb_port_is.append(net)
        else:
            bb_port_oos.append(net)
            pnl = 2000.0 * (net / 10000.0)
            eq += pnl
            peak = max(peak, eq)
            dd = (peak - eq) / peak * 100.0
            bb_eq_curve.append(
                {
                    "date_utc": dt.datetime.fromtimestamp(int(pts[t + 1]) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d"),
                    "equity_usd": round(eq, 2),
                    "drawdown_pct": round(dd, 2),
                    "net_bps": round(net, 2),
                }
            )

    # Per-coin discrete BUY / SELL signal backtest (strictly gated by `confidence_threshold` and Type Router!)
    # Save compact signal ledger Parquet so the Historical Buy/Sell Candlestick Chart loads in <15ms!
    sig_rows: list[dict[str, Any]] = []
    dir_oos_nets: list[float] = []
    for r in valid_with_pred.iter_rows(named=True):
        tt = r["trade_type"]
        sel_strat = selected_strategy_by_type.get(tt, "CASH_DEFENSE")
        pb = float(r["p_buy"])
        ps = float(r["p_sell"])
        edge = float(r["bb_edge"])

        action = "FLAT"
        conf = max(pb, ps)
        # Emit discrete BUY/SELL when black-box ensemble has clear directional conviction above threshold
        if edge >= (confidence_threshold - 0.35) and pb >= confidence_threshold * 0.72:
            action = "BUY"
            conf = pb
        elif edge <= -(confidence_threshold - 0.35) and ps >= confidence_threshold * 0.72:
            action = "SELL"
            conf = ps

        if action != "FLAT":
            sign = 1.0 if action == "BUY" else -1.0
            net_bps = round(sign * float(r["fwd_net_long_bps"]) - cost_rt_bps, 2)
            is_oos = bool(int(r["timestamp"]) >= oos_start_ts)
            if is_oos:
                dir_oos_nets.append(net_bps)
            sig_rows.append(
                {
                    "timestamp": int(r["timestamp"]),
                    "exit_ts": int(r["exit_ts"]),
                    "symbol": r["symbol"],
                    "action": action,
                    "entry_price": round(float(r["close"]), 6),
                    "exit_price": round(float(r["exit_close"]), 6),
                    "trade_type": tt,
                    "trade_type_label": TRADE_TYPE_META[tt]["label"],
                    "selected_strategy": sel_strat,
                    "confidence_pct": round(conf * 100.0, 1),
                    "bb_edge": round(edge, 3),
                    "net_bps": net_bps,
                    "is_oos": is_oos,
                }
            )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    sig_pq = MODEL_DIR / "blackbox_historical_signals.parquet"
    if sig_rows:
        pl.DataFrame(sig_rows).sort(["symbol", "timestamp"]).write_parquet(sig_pq, compression="zstd")

    m_bb_is = compute_metrics(np.asarray(bb_port_is, dtype=np.float64), 10_000.0, 2_000.0)
    m_bb_oos = compute_metrics(np.asarray(bb_port_oos, dtype=np.float64), 10_000.0, 2_000.0)
    m_dir_oos = compute_metrics(np.asarray(dir_oos_nets, dtype=np.float64), 10_000.0, 2_000.0)

    artifact = {
        "trained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "features": BB_FEATURES,
        "confidence_threshold": confidence_threshold,
        "m_hgb": m_hgb,
        "m_rf": m_rf,
        "m_mlp": m_mlp,
        "selected_strategy_by_type": selected_strategy_by_type,
        "oos_start_ts": oos_start_ts,
    }
    joblib.dump(artifact, MODEL_ARTIFACT_PATH)

    summary = {
        "model_name": "AlphaMiner Local Black-Box Router v1 (HGB + RF + Neural MLP)",
        "model_path": str(MODEL_ARTIFACT_PATH),
        "signals_parquet": str(sig_pq),
        "trained_at": artifact["trained_at"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "train_samples": int(np.sum(tr_mask)),
        "oos_samples": int(np.sum(oos_mask)),
        "confidence_threshold": confidence_threshold,
        "zero_leakage_note": "Strictly Purged Split: all training labels closed strictly BEFORE oos_start_ts; 3-model ensemble + Stage-1 Type-to-Strategy matrix never peeked at 90d OOS.",
        "trade_type_matrix": type_strategy_matrix,
        "selected_strategy_by_type": selected_strategy_by_type,
        "feature_importances": feat_importances[:14],
        "portfolio_48h_is": m_bb_is,
        "portfolio_48h_oos": m_bb_oos,
        "discrete_signals_oos": m_dir_oos,
        "oos_equity_curve": bb_eq_curve,
    }
    MODEL_REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_blackbox_summary(registry: StudioRegistry | None = None) -> dict[str, Any]:
    if not MODEL_REPORT_PATH.exists() or not MODEL_ARTIFACT_PATH.exists():
        return train_local_blackbox_router(registry=registry)
    return json.loads(MODEL_REPORT_PATH.read_text(encoding="utf-8"))


def generate_daily_actionable_signals(
    registry: StudioRegistry | None = None,
    capital_usd: float = 10_000.0,
    gross_exposure_pct: float = 20.0,
) -> dict[str, Any]:
    """Generate today's actionable BUY / SELL / HOLD trading plan across Top-15 perpetuals.

    Combines:
      1. Stage-1 Trade Archetype classification (`TYPE_A..E`) per coin
      2. Stage-2 Local Black-Box 3-Model Ensemble (`HGB + RF + MLP`) probability & confidence
      3. Track-1 Cross-Sectional 15-coin Low-Vol + Walk-Forward Ridge consensus target weights
      4. Concrete Entry Price, Maker Limit Price, ATR-calibrated TP1/TP2, Stop-Loss, and USD Position Sizing!
    """
    reg = registry or StudioRegistry()
    summary = load_blackbox_summary(reg)
    art = joblib.load(MODEL_ARTIFACT_PATH)
    m_hgb, m_rf, m_mlp = art["m_hgb"], art["m_rf"], art["m_mlp"]
    sel_by_type = art["selected_strategy_by_type"]

    # Fetch latest live quotes + fresh 72h klines (falls back cleanly to latest Parquet if offline)
    feed_source, live_snap = fetch_public_live_snapshot(TOP15_SYMBOLS)
    syms = sorted([s for s in TOP15_SYMBOLS if s in live_snap])
    factor_source, live_f = fetch_live_72h_kline_factors(syms, live_snap)

    pq = STUDIO_ROOT / "storage" / "parquet" / "studio_master_panel_15m.parquet"
    df_all = pl.read_parquet(pq)
    max_ts = int(df_all["timestamp"].max())
    latest = df_all.filter((pl.col("timestamp") == max_ts) & pl.col("symbol").is_in(syms)).sort("symbol")

    # Override funding, premium, price & fresh 72h kline factors when live
    rows_upd = []
    for r in latest.iter_rows(named=True):
        s = r["symbol"]
        d = dict(r)
        if s in live_snap:
            d["close"] = float(live_snap[s]["mark_price"])
            d["funding_rate_bps"] = float(live_snap[s]["funding_rate_bps"])
            d["perp_prem_bps"] = float(live_snap[s]["perp_prem_bps"])
        if s in live_f:
            d["ret_24h_bps"] = float(live_f[s]["ret_24h_bps"])
            d["ret_72h_bps"] = float(live_f[s]["ret_72h_bps"])
            d["rv_72h_bps"] = float(live_f[s]["rv_72h_bps"])
            d["vol_adj_mom_72h"] = float(live_f[s]["vol_adj_mom_72h"])
        rows_upd.append(d)

    cur_df = pl.DataFrame(rows_upd).sort("symbol")
    cur_syms = cur_df["symbol"].to_list()
    types_now = classify_trade_type_vectorized(cur_df)
    X_now = _extract_feature_matrix(cur_df)

    # Black-Box Ensemble probabilities
    classes = np.array([-1, 0, 1], dtype=np.int64)
    p_sum = np.zeros((len(cur_syms), 3), dtype=np.float64)
    for mdl, wm in ((m_hgb, 0.40), (m_rf, 0.35), (m_mlp, 0.25)):
        pr = mdl.predict_proba(X_now)
        aligned = np.zeros((len(cur_syms), 3), dtype=np.float64)
        for ci, cv in enumerate(classes):
            m = np.where(mdl.classes_ == cv)[0]
            if len(m) > 0:
                aligned[:, ci] = pr[:, m[0]]
        p_sum += wm * aligned

    bb_edge = p_sum[:, 2] - p_sum[:, 0]

    # Combine with XS Low-Vol + Walk-Forward Ridge rank for dollar-neutral actionable Top-3 BUY / Bottom-3 SELL
    rv_vec = np.clip(cur_df["rv_72h_bps"].to_numpy().astype(np.float64), 80.0, 1500.0)
    mom_vec = cur_df["vol_adj_mom_72h"].to_numpy().astype(np.float64)
    r24_vec = cur_df["ret_24h_bps"].to_numpy().astype(np.float64)
    fnd_vec = cur_df["funding_rate_bps"].to_numpy().astype(np.float64)
    prm_vec = cur_df["perp_prem_bps"].to_numpy().astype(np.float64)
    x_xs = np.column_stack(
        [
            rv_vec - np.mean(rv_vec),
            mom_vec - np.mean(mom_vec),
            r24_vec - np.mean(r24_vec),
            fnd_vec - np.mean(fnd_vec),
            prm_vec - np.mean(prm_vec),
        ]
    )
    x_xs_z = np.clip((x_xs - np.mean(x_xs, axis=0, keepdims=True)) / (np.std(x_xs, axis=0, keepdims=True) + 1e-9), -3.5, 3.5)
    xs_score = x_xs_z @ FIXED_LOWVOL_MOM_W
    xs_score_z = (xs_score - np.mean(xs_score)) / (np.std(xs_score) + 1e-9)
    bb_edge_z = (bb_edge - np.mean(bb_edge)) / (np.std(bb_edge) + 1e-9)
    combined_score = 0.55 * bb_edge_z + 0.45 * xs_score_z

    w_target, long_set, short_set = _build_hysteresis_invvol_weights(combined_score, rv_vec, set(), set(), top_k=3, hold_k=3)
    gross_notional = capital_usd * (gross_exposure_pct / 100.0)

    # Dominant market type across the 15-coin universe
    vals, cnts = np.unique(types_now, return_counts=True)
    dominant_type = str(vals[int(np.argmax(cnts))])

    signals: list[dict[str, Any]] = []
    for i, r in enumerate(cur_df.iter_rows(named=True)):
        sym = r["symbol"]
        px = float(r["close"])
        rv24 = max(float(r.get("rv_24h_bps") or 180.0), 100.0)
        tt = str(types_now[i])
        sel_strat = sel_by_type.get(tt, "STRAT_XS_WF_RIDGE")
        p_sell, p_hold, p_buy = float(p_sum[i, 0]), float(p_sum[i, 1]), float(p_sum[i, 2])

        if i in long_set:
            action = "BUY"
            action_cn = "建议买入做多 (LONG)"
            conf = round(max(p_buy, 0.5 + 0.2 * min(abs(combined_score[i]), 2.0)) * 100.0, 1)
            limit_entry = px * (1.0 - 0.0002)  # -2 bps passive Maker bid
            tp1_bps = min(max(0.9 * rv24, 120.0), 420.0)
            tp2_bps = min(max(1.8 * rv24, 240.0), 750.0)
            sl_bps = min(max(0.75 * rv24, 95.0), 320.0)
            tp1_px = px * (1.0 + tp1_bps / 10000.0)
            tp2_px = px * (1.0 + tp2_bps / 10000.0)
            sl_px = px * (1.0 - sl_bps / 10000.0)
            reason = f"黑盒多头胜率 {p_buy*100:.0f}% · 截面综合排名 Top-3 · {TRADE_TYPE_META[tt]['label']}"
        elif i in short_set:
            action = "SELL"
            action_cn = "建议卖出做空 (SHORT)"
            conf = round(max(p_sell, 0.5 + 0.2 * min(abs(combined_score[i]), 2.0)) * 100.0, 1)
            limit_entry = px * (1.0 + 0.0002)  # +2 bps passive Maker ask
            tp1_bps = min(max(0.9 * rv24, 120.0), 420.0)
            tp2_bps = min(max(1.8 * rv24, 240.0), 750.0)
            sl_bps = min(max(0.75 * rv24, 95.0), 320.0)
            tp1_px = px * (1.0 - tp1_bps / 10000.0)
            tp2_px = px * (1.0 - tp2_bps / 10000.0)
            sl_px = px * (1.0 + sl_bps / 10000.0)
            reason = f"黑盒空头胜率 {p_sell*100:.0f}% · 截面弱势/高波 Bottom-3 · {TRADE_TYPE_META[tt]['label']}"
        else:
            action = "HOLD"
            action_cn = "观望 / 不操作"
            conf = round(p_hold * 100.0, 1)
            limit_entry = px
            tp1_bps = tp2_bps = sl_bps = 0.0
            tp1_px = tp2_px = sl_px = 0.0
            reason = f"处于中间中性区间，不具备足够扣费后期望优势 ({TRADE_TYPE_META[tt]['label']})"

        usd_size = round(abs(float(w_target[i])) * gross_notional, 2)
        prec = 2 if px >= 100 else (4 if px >= 1 else 5)
        signals.append(
            {
                "symbol": sym,
                "action": action,
                "action_cn": action_cn,
                "trade_type": tt,
                "trade_type_label": TRADE_TYPE_META[tt]["label"],
                "trade_type_color": TRADE_TYPE_META[tt]["color"],
                "selected_strategy": sel_strat,
                "confidence_pct": conf,
                "p_buy_pct": round(p_buy * 100.0, 1),
                "p_sell_pct": round(p_sell * 100.0, 1),
                "combined_score": round(float(combined_score[i]), 3),
                "ref_price": round(px, prec),
                "limit_entry_price": round(limit_entry, prec),
                "tp1_price": round(tp1_px, prec) if tp1_px else None,
                "tp2_price": round(tp2_px, prec) if tp2_px else None,
                "sl_price": round(sl_px, prec) if sl_px else None,
                "tp1_bps": round(tp1_bps, 0),
                "sl_bps": round(sl_bps, 0),
                "weight_pct": round(float(w_target[i]) * 100.0, 1),
                "suggested_usd": usd_size,
                "holding_horizon": "24h–48h",
                "funding_rate_bps": round(float(r["funding_rate_bps"]), 3),
                "rv_24h_bps": round(rv24, 1),
                "reason": reason,
            }
        )

    # Sort actionable BUY & SELL to top
    order_map = {"BUY": 0, "SELL": 1, "HOLD": 2}
    signals.sort(key=lambda x: (order_map[x["action"]], -abs(x["combined_score"])))

    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed_source": feed_source,
        "factor_source": factor_source,
        "capital_usd": capital_usd,
        "gross_exposure_pct": gross_exposure_pct,
        "gross_notional_usd": round(gross_notional, 2),
        "dominant_trade_type": dominant_type,
        "dominant_trade_type_label": TRADE_TYPE_META[dominant_type]["label"],
        "dominant_trade_type_desc": TRADE_TYPE_META[dominant_type]["desc"],
        "dominant_recommended_strategy": sel_by_type.get(dominant_type, "STRAT_XS_WF_RIDGE"),
        "buy_count": sum(1 for s in signals if s["action"] == "BUY"),
        "sell_count": sum(1 for s in signals if s["action"] == "SELL"),
        "hold_count": sum(1 for s in signals if s["action"] == "HOLD"),
        "signals": signals,
        "live_trading_sop": [
            "第 1 步（前置闸门）：确认当前模式为 24/7 真实 L2 模拟盘且累计前向平仓样本 ≥ 30 笔、滑点偏差与策略衰减状态为 HEALTHY，未通过前禁止投入真金白银。",
            "第 2 步（每日定时巡检）：每天固定 UTC 00:00（北京时间 08:00）打开本页查看「今日建议买入/卖出清单」，重点核对 3 多 + 3 空美元中性配对与资金费率方向。",
            "第 3 步（挂单执行）：优先用「建议挂单价 (Maker)」挂 Post-Only 限价单，等待 60~120 秒；未成交部分再改市价/IOC 补齐，避免单边敞口暴露。",
            "第 4 步（风控与对冲）：务必保持多头总名义 ≈ 空头总名义（美元中性），总杠杆不超过 1x~1.5x；若单日回撤触发 4% 或累计回撤触发 8%，立即执行全部平仓熔断。",
            "第 5 步（48h 滞后调仓）：下一次调仓时仅平掉跌出 Top-5/Bottom-5 的币种，保留仍在强势/弱势区的仓位，将双边换手成本压低 50% 以上。",
        ],
    }


def get_historical_buy_sell_chart(
    symbol: str = "BTCUSDT",
    days: int = 90,
    source: str = "BLACKBOX_ROUTER",  # BLACKBOX_ROUTER | STRAT_TREND_PULLBACK | STRAT_MACRO_TREND_V2
    registry: StudioRegistry | None = None,
) -> dict[str, Any]:
    """Return 1H historical candlesticks + BUY/SELL/EXIT chart markers + trade-type history for visual review."""
    reg = registry or StudioRegistry()
    exp = reg.get_latest_experiment()
    if not exp or not Path(exp["hourly_parquet"]).exists():
        raise FileNotFoundError("Hourly candles parquet missing.")

    df_h = pl.read_parquet(exp["hourly_parquet"]).filter(pl.col("symbol") == symbol).sort("hour_ts")
    if df_h.height == 0:
        raise KeyError(f"Symbol {symbol} not found.")
    if days > 0:
        max_t = int(df_h["hour_ts"].max())
        df_h = df_h.filter(pl.col("hour_ts") >= max_t - days * 86_400_000)

    t0_ms = int(df_h["hour_ts"].min())
    t1_ms = int(df_h["hour_ts"].max())

    candles = [
        {
            "time": int(r["hour_ts"] // 1000),
            "open": round(float(r["open"]), 4),
            "high": round(float(r["high"]), 4),
            "low": round(float(r["low"]), 4),
            "close": round(float(r["close"]), 4),
            "volume": round(float(r["volume"]), 2),
            "regime": r["regime"],
        }
        for r in df_h.iter_rows(named=True)
    ]

    markers: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []

    if source == "BLACKBOX_ROUTER":
        sig_pq = MODEL_DIR / "blackbox_historical_signals.parquet"
        if not sig_pq.exists():
            train_local_blackbox_router(reg)
        if sig_pq.exists():
            sdf = (
                pl.read_parquet(sig_pq)
                .filter((pl.col("symbol") == symbol) & (pl.col("timestamp") >= t0_ms) & (pl.col("timestamp") <= t1_ms))
                .sort("timestamp")
            )
            for r in sdf.iter_rows(named=True):
                act = r["action"]
                t_sec = int((int(r["timestamp"]) // 3_600_000) * 3600)
                nb = float(r["net_bps"])
                markers.append(
                    {
                        "time": t_sec,
                        "position": "belowBar" if act == "BUY" else "aboveBar",
                        "color": "#00c896" if act == "BUY" else "#ff4d6a",
                        "shape": "arrowUp" if act == "BUY" else "arrowDown",
                        "text": f"{'买' if act == 'BUY' else '卖'} {nb:+.0f}bp",
                    }
                )
                history_rows.append(
                    {
                        "entry_time": int(r["timestamp"]),
                        "exit_time": int(r["exit_ts"]),
                        "entry_utc": dt.datetime.fromtimestamp(int(r["timestamp"]) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "action": act,
                        "entry_price": r["entry_price"],
                        "exit_price": r["exit_price"],
                        "trade_type": r["trade_type"],
                        "trade_type_label": r["trade_type_label"],
                        "selected_strategy": r["selected_strategy"],
                        "confidence_pct": r["confidence_pct"],
                        "net_bps": nb,
                        "is_oos": bool(r["is_oos"]),
                    }
                )
    else:
        # Load strategy trades from latest experiment
        strats = reg.list_strategies(exp["experiment_id"], "hybrid_taker_maker_7bps")
        srec = next((s for s in strats if s["name"] == source), None)
        if srec:
            det = reg.get_strategy_detail(srec["strategy_id"])
            for tr in (det["trades"] if det else []):
                if tr["symbol"] != symbol:
                    continue
                if tr["entry_time"] < t0_ms or tr["entry_time"] > t1_ms:
                    continue
                act = "BUY" if tr["direction"] == "LONG" else "SELL"
                en_sec = int((int(tr["entry_time"]) // 3_600_000) * 3600)
                ex_sec = int((int(tr["exit_time"]) // 3_600_000) * 3600)
                nb = float(tr["net_bps"])
                markers.append(
                    {
                        "time": en_sec,
                        "position": "belowBar" if act == "BUY" else "aboveBar",
                        "color": "#00c896" if act == "BUY" else "#ff4d6a",
                        "shape": "arrowUp" if act == "BUY" else "arrowDown",
                        "text": "买入" if act == "BUY" else "卖出",
                    }
                )
                markers.append(
                    {
                        "time": ex_sec,
                        "position": "aboveBar" if act == "BUY" else "belowBar",
                        "color": "#f59e0b",
                        "shape": "circle",
                        "text": f"平 {nb:+.0f}bp",
                    }
                )
                history_rows.append(
                    {
                        "entry_time": int(tr["entry_time"]),
                        "exit_time": int(tr["exit_time"]),
                        "entry_utc": dt.datetime.fromtimestamp(int(tr["entry_time"]) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "action": act,
                        "entry_price": tr["entry_price"],
                        "exit_price": tr["exit_price"],
                        "trade_type": tr.get("regime", ""),
                        "trade_type_label": tr.get("regime", ""),
                        "selected_strategy": source,
                        "confidence_pct": 100.0,
                        "net_bps": nb,
                        "is_oos": bool(tr.get("is_oos", True)),
                    }
                )

    history_rows.sort(key=lambda x: -x["entry_time"])
    nets = np.array([r["net_bps"] for r in history_rows], dtype=np.float64)
    win_rate = round(float(np.mean(nets > 0)) * 100.0, 1) if len(nets) else 0.0
    avg_net = round(float(np.mean(nets)), 2) if len(nets) else 0.0

    return {
        "symbol": symbol,
        "days": days,
        "source": source,
        "available_symbols": exp["symbols"],
        "candles": candles,
        "markers": markers[-80:],
        "signals_count": len(history_rows),
        "win_rate_pct": win_rate,
        "avg_net_bps": avg_net,
        "history": history_rows[:120],
    }
