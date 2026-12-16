from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.alpha_discovery.discovery import compute_trade_metrics

warnings.filterwarnings("ignore", category=UserWarning)

V3_META_FEATURES = [
    "ret_15m_vol_norm",
    "ret_60m_vol_norm",
    "ret_4h_vol_norm",
    "ret_24h_vol_norm",
    "dist_hi_24h_norm",
    "dist_lo_24h_norm",
    "vol_exp_15m_24h",
    "rv_rank_7d",
    "er_15m",
    "er_60m",
    "er_4h",
    "imbalance_5m",
    "imbalance_15m",
    "imbalance_60m",
    "imbalance_4h",
    "cvd_div_15m",
    "cvd_div_60m",
    "cvd_div_4h",
    "buy_abs_15m",
    "sell_abs_15m",
    "qv_z_24h",
    "qv_rank_24h",
    "tc_z_24h",
    "avg_sz_z_24h",
    "oi_chg_15m_pct",
    "oi_chg_1h_pct",
    "oi_chg_4h_pct",
    "oi_chg_1h_z_7d",
    "liq_cascade_score",
    "top_vs_global_ls_div",
    "top_div_z_7d",
    "top_ls_chg_1h_pct",
    "top_ls_chg_4h_pct",
    "perp_premium_bps",
    "perp_premium_z_24h",
    "perp_premium_z_7d",
    "spot_basis_bps",
    "spot_basis_z_24h",
    "funding_rate_bps",
    "funding_z_7d",
    "cb_prem_bps",
    "cb_prem_z_24h",
    "mkt_breadth_60m",
    "mkt_breadth_4h",
    "rel_ret_60m_bps",
    "rel_ret_4h_bps",
    "rel_ret_24h_bps",
    "rel_imb_60m",
    "rel_prem_bps",
    "rel_oi_chg_4h",
    "is_us_session",
    "is_asia_thin_session",
    "is_funding_window",
    "is_macro_post_window",
]

CROSS_SECTIONAL_FEATURES = [
    "rel_ret_60m_bps",
    "rel_ret_4h_bps",
    "rel_ret_24h_bps",
    "rel_imb_60m",
    "rel_prem_bps",
    "rel_oi_chg_4h",
    "top_div_z_7d",
    "funding_z_7d",
    "spot_basis_z_24h",
    "cvd_div_60m",
    "perp_premium_z_24h",
    "er_4h",
]


@dataclass
class V3ExecutionProfile:
    name: str
    is_maker: bool
    maker_fee_bps: float
    taker_fee_bps: float
    taker_slip_bps: float
    passive_offset_bps: float = 0.0      # Limit order offset into book (0 = at signal close)
    penetration_bps: float = 1.5         # Conservative: bar low/high must strictly penetrate limit by >= 1.5 bps!
    limit_ttl_bars: int = 8              # Cancel limit order if unfilled after N 1m bars
    funding_8h_bps: float = 1.0


V3_EXEC_PROFILES = {
    "taker_12bps": V3ExecutionProfile(
        name="taker_12bps", is_maker=False, maker_fee_bps=2.0, taker_fee_bps=5.0, taker_slip_bps=1.0
    ),
    "maker_penetrate_5bps": V3ExecutionProfile(
        name="maker_penetrate_5bps", is_maker=True, maker_fee_bps=2.0, taker_fee_bps=5.0, taker_slip_bps=1.0,
        passive_offset_bps=1.0, penetration_bps=1.5, limit_ttl_bars=10,
    ),
    "vip_maker_2bps": V3ExecutionProfile(
        name="vip_maker_2bps", is_maker=True, maker_fee_bps=0.5, taker_fee_bps=1.5, taker_slip_bps=0.5,
        passive_offset_bps=1.0, penetration_bps=1.5, limit_ttl_bars=10,
    ),
}


@njit(cache=True)
def _simulate_candidates_v3_numba(
    sig_indices: np.ndarray,
    sig_sides: np.ndarray,          # +1 LONG, -1 SHORT
    tp_bps_arr: np.ndarray,
    sl_bps_arr: np.ndarray,
    trail_dist_arr: np.ndarray,
    max_hold_bars: int,
    use_trailing: bool,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    ts_ms: np.ndarray,
    is_maker: bool,
    maker_fee_bps: float,
    taker_fee_bps: float,
    taker_slip_bps: float,
    passive_offset_bps: float,
    penetration_bps: float,
    limit_ttl_bars: int,
    funding_8h_bps: float,
):
    """Exact strictly-causal bar-by-bar simulation with conservative penetrating Maker fills,
    breakeven stops, trailing take-profits, and conservative intrabar SL-first tie-breaking.
    """
    m = len(sig_indices)
    n = len(close_p)

    filled = np.zeros(m, dtype=np.bool_)
    fill_bar_out = np.full(m, -1, dtype=np.int64)
    exit_bar_out = np.full(m, -1, dtype=np.int64)
    exit_code_out = np.zeros(m, dtype=np.int8)   # 1=TP, -1=SL, 2=TRAIL/BE, 0=TIME
    gross_bps_out = np.full(m, np.nan, dtype=np.float64)
    cost_bps_out = np.full(m, np.nan, dtype=np.float64)
    net_bps_out = np.full(m, np.nan, dtype=np.float64)
    mfe_bps_out = np.full(m, np.nan, dtype=np.float64)
    mae_bps_out = np.full(m, np.nan, dtype=np.float64)

    for k in range(m):
        i = sig_indices[k]
        if i < 0 or i + 2 >= n:
            continue
        side = sig_sides[k]
        sig_close = close_p[i]
        if sig_close <= 0.0 or np.isnan(sig_close):
            continue

        # 1. Entry execution strictly on bars >= i + 1
        fill_bar = -1
        entry_p = 0.0
        entry_fee = taker_fee_bps
        entry_slip = taker_slip_bps

        if not is_maker:
            fill_bar = i + 1
            entry_p = open_p[fill_bar]
            if entry_p <= 0.0:
                continue
        else:
            if side == 1:
                lim_p = sig_close * (1.0 - passive_offset_bps / 10000.0)
                pen_p = lim_p * (1.0 - penetration_bps / 10000.0)
            else:
                lim_p = sig_close * (1.0 + passive_offset_bps / 10000.0)
                pen_p = lim_p * (1.0 + penetration_bps / 10000.0)

            end_ttl = min(i + limit_ttl_bars, n - 2)
            for j in range(i + 1, end_ttl + 1):
                if side == 1:
                    if low_p[j] <= pen_p:
                        # Conservative: if bar opens strictly below limit, fill at min(open, lim_p)
                        entry_p = min(open_p[j], lim_p)
                        fill_bar = j
                        break
                else:
                    if high_p[j] >= pen_p:
                        entry_p = max(open_p[j], lim_p)
                        fill_bar = j
                        break
            if fill_bar == -1:
                continue
            entry_fee = maker_fee_bps
            entry_slip = 0.0

        # Ensure full horizon available inside dataset (no truncated labels near end)
        end_hold = fill_bar + max_hold_bars
        if end_hold >= n:
            continue

        tp_bps = tp_bps_arr[k]
        sl_bps = sl_bps_arr[k]
        tr_dist = trail_dist_arr[k]
        be_trigger = max(25.0, 0.55 * tp_bps)
        trail_trigger = 0.75 * tp_bps
        hard_tp_bps = 2.2 * tp_bps if use_trailing else tp_bps

        stop_bps = -sl_bps
        peak_bps = 0.0
        trough_bps = 0.0
        exit_bar = end_hold
        exit_code = np.int8(0)
        exit_gross = 0.0
        exit_fee = taker_fee_bps
        exit_slip = taker_slip_bps

        for b in range(fill_bar + 1, end_hold + 1):
            if side == 1:
                bar_best = (high_p[b] - entry_p) / entry_p * 10000.0
                bar_worst = (low_p[b] - entry_p) / entry_p * 10000.0
            else:
                bar_best = (entry_p - low_p[b]) / entry_p * 10000.0
                bar_worst = (entry_p - high_p[b]) / entry_p * 10000.0

            if bar_worst < trough_bps:
                trough_bps = bar_worst

            # Conservative intrabar ordering: ALWAYS check stop BEFORE favorable target on same bar!
            if bar_worst <= stop_bps:
                exit_bar = b
                exit_code = np.int8(-1 if stop_bps < 0.0 else 2)
                exit_gross = stop_bps
                exit_fee = taker_fee_bps
                exit_slip = taker_slip_bps
                break

            if bar_best > peak_bps:
                peak_bps = bar_best

            # Check hard TP (Maker limit TP requires strict 1.0 bps penetration!)
            tp_req = hard_tp_bps + (1.0 if is_maker else 0.0)
            if bar_best >= tp_req:
                exit_bar = b
                exit_code = np.int8(1)
                exit_gross = hard_tp_bps
                exit_fee = maker_fee_bps if is_maker else taker_fee_bps
                exit_slip = 0.0 if is_maker else taker_slip_bps
                break

            # Update dynamic breakeven / trailing stop AFTER bar closes (strictly causal for next bar!)
            if use_trailing:
                if peak_bps >= trail_trigger:
                    cand_stop = peak_bps - tr_dist
                    if cand_stop > stop_bps:
                        stop_bps = cand_stop
                elif peak_bps >= be_trigger:
                    be_lvl = entry_fee + taker_fee_bps + taker_slip_bps + 1.0
                    if be_lvl > stop_bps:
                        stop_bps = be_lvl

        if exit_code == 0:
            # Time exit at close of `end_hold` (Taker)
            if side == 1:
                exit_gross = (close_p[end_hold] - entry_p) / entry_p * 10000.0
            else:
                exit_gross = (entry_p - close_p[end_hold]) / entry_p * 10000.0
            exit_fee = taker_fee_bps
            exit_slip = taker_slip_bps

        hold_ms = float(max(ts_ms[exit_bar] - ts_ms[fill_bar], 0))
        fund_cost = funding_8h_bps * (hold_ms / 28_800_000.0)
        tot_cost = entry_fee + entry_slip + exit_fee + exit_slip + fund_cost

        filled[k] = True
        fill_bar_out[k] = fill_bar
        exit_bar_out[k] = exit_bar
        exit_code_out[k] = exit_code
        gross_bps_out[k] = exit_gross
        cost_bps_out[k] = tot_cost
        net_bps_out[k] = exit_gross - tot_cost
        mfe_bps_out[k] = peak_bps
        mae_bps_out[k] = trough_bps

    return filled, fill_bar_out, exit_bar_out, exit_code_out, gross_bps_out, cost_bps_out, net_bps_out, mfe_bps_out, mae_bps_out


def generate_primary_signals_for_symbol(sym_df: pl.DataFrame, engine: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly causal primary candidate signals for Engine A (Fade) or Engine B (Trend Pullback).

    Returns `(sig_indices, sig_sides, tp_bps, sl_bps, trail_dist_bps)` with minimum spacing
    so overlapping bars are not duplicated as redundant candidates.
    """
    n = sym_df.height
    # Require >= 24h warm-up (1440 bars) so 24h Z-scores are clean
    start_i = min(1440, n)

    ret15_vn = sym_df["ret_15m_vol_norm"].to_numpy()
    ret60_vn = sym_df["ret_60m_vol_norm"].to_numpy()
    ret4h_vn = sym_df["ret_4h_vol_norm"].to_numpy()
    ret12h = sym_df["ret_12h_bps"].to_numpy()
    ret60 = sym_df["ret_60m_bps"].to_numpy()
    rv60 = sym_df["rv_60m_bps"].to_numpy()
    rv4h = sym_df["rv_4h_bps"].to_numpy()
    er4h = sym_df["er_4h"].to_numpy()
    imb5 = sym_df["imbalance_5m"].to_numpy()
    buy_abs = sym_df["buy_abs_15m"].to_numpy()
    sell_abs = sym_df["sell_abs_15m"].to_numpy()
    cvd_div60 = sym_df["cvd_div_60m"].to_numpy()
    prem_z = sym_df["perp_premium_z_24h"].to_numpy()
    basis_z = sym_df["spot_basis_z_24h"].to_numpy()
    fund_z = sym_df["funding_z_7d"].to_numpy()
    oi15 = sym_df["oi_chg_15m_pct"].to_numpy()
    liq = sym_df["liq_cascade_score"].to_numpy()
    macro_pre = sym_df["is_macro_pre_window"].to_numpy()

    idxs = []
    sides = []
    tps = []
    sls = []
    trails = []

    min_gap = 15 if engine == "ENGINE_A_FADE" else 45
    last_i = -10**9

    for i in range(start_i, n - 10):
        if i - last_i < min_gap:
            continue
        if macro_pre[i] > 0.5:
            continue

        side = 0
        if engine == "ENGINE_A_FADE":
            # SHORT: stretched upside + overheated premium/funding + early buying absorption/deceleration
            short_cond = (
                (ret60_vn[i] > 1.05 or ret15_vn[i] > 1.35)
                and (prem_z[i] > 0.75 or basis_z[i] > 0.75 or fund_z[i] > 0.6)
                and (buy_abs[i] > 0.12 or imb5[i] < 0.05 or cvd_div60[i] > 0.15)
            )
            # LONG: sharp selloff + OI liquidation flush or depressed basis + selling exhaustion
            long_cond = (
                (ret60_vn[i] < -1.05 or ret15_vn[i] < -1.35)
                and (oi15[i] < -0.06 or prem_z[i] < -0.75 or liq[i] > 0.25)
                and (sell_abs[i] > 0.12 or imb5[i] > -0.05)
            )
            if short_cond and not long_cond:
                side = -1
            elif long_cond and not short_cond:
                side = 1
            if side != 0:
                v = max(rv60[i], 15.0)
                tp = min(max(1.8 * v, 35.0), 220.0)
                sl = min(max(1.3 * v, 28.0), 160.0)
                tr = max(0.8 * v, 18.0)

        elif engine == "ENGINE_B_TREND":
            # LONG: confirmed 4h/12h uptrend + 15m/60m pullback dip (never chasing highs!)
            long_cond = (
                ret4h_vn[i] > 0.65
                and ret12h[i] > 35.0
                and er4h[i] > 0.14
                and (ret15_vn[i] < -0.30 or ret60[i] < -5.0)
                and prem_z[i] < 1.8
            )
            # SHORT: confirmed 4h/12h downtrend + 15m/60m relief bounce
            short_cond = (
                ret4h_vn[i] < -0.65
                and ret12h[i] < -35.0
                and er4h[i] > 0.14
                and (ret15_vn[i] > 0.30 or ret60[i] > 5.0)
                and prem_z[i] > -1.8
            )
            if long_cond and not short_cond:
                side = 1
            elif short_cond and not long_cond:
                side = -1
            if side != 0:
                v = max(rv4h[i], 35.0)
                tp = min(max(1.8 * v, 80.0), 400.0)
                sl = min(max(1.1 * v, 55.0), 240.0)
                tr = max(0.75 * v, 35.0)

        if side != 0:
            idxs.append(i)
            sides.append(side)
            tps.append(tp)
            sls.append(sl)
            trails.append(tr)
            last_i = i

    return (
        np.asarray(idxs, dtype=np.int64),
        np.asarray(sides, dtype=np.int8),
        np.asarray(tps, dtype=np.float64),
        np.asarray(sls, dtype=np.float64),
        np.asarray(trails, dtype=np.float64),
    )


def build_engine_candidates_table(
    panel_df: pl.DataFrame,
    engine: str,
) -> pl.DataFrame:
    """Build candidate event dataset across all 4 symbols for Engine A or Engine B under all 3 execution profiles."""
    max_hold = 90 if engine == "ENGINE_A_FADE" else 360  # 90m for Fade, 6h for Trend Pullback
    use_trail = engine == "ENGINE_B_TREND"

    frames: list[pl.DataFrame] = []
    for sym in sorted(panel_df["symbol"].unique().to_list()):
        sdf = panel_df.filter(pl.col("symbol") == sym).sort("timestamp")
        idxs, sides, tps, sls, trails = generate_primary_signals_for_symbol(sdf, engine)
        if len(idxs) == 0:
            continue

        open_p = sdf["open"].to_numpy().astype(np.float64)
        high_p = sdf["high"].to_numpy().astype(np.float64)
        low_p = sdf["low"].to_numpy().astype(np.float64)
        close_p = sdf["close"].to_numpy().astype(np.float64)
        ts_ms = sdf["timestamp"].to_numpy().astype(np.int64)

        sub = sdf[idxs.tolist()].with_columns(
            pl.lit(engine).alias("engine"),
            pl.Series("side_num", sides.astype(np.int64)),
            pl.Series("direction", np.where(sides == 1, "LONG", "SHORT").tolist()),
            pl.Series("tp_bps", tps),
            pl.Series("sl_bps", sls),
        )

        # Simulate all 3 execution profiles side-by-side on exact same candidate signals
        for pname, prof in V3_EXEC_PROFILES.items():
            filled, fbar, xbar, xcode, gr, cost, net, mfe, mae = _simulate_candidates_v3_numba(
                idxs, sides, tps, sls, trails, max_hold, use_trail,
                open_p, high_p, low_p, close_p, ts_ms,
                prof.is_maker, prof.maker_fee_bps, prof.taker_fee_bps, prof.taker_slip_bps,
                prof.passive_offset_bps, prof.penetration_bps, prof.limit_ttl_bars, prof.funding_8h_bps,
            )
            fill_ts = np.where(filled, ts_ms[np.maximum(fbar, 0)], -1)
            exit_ts = np.where(filled, ts_ms[np.maximum(xbar, 0)], -1)
            sub = sub.with_columns(
                pl.Series(f"filled_{pname}", filled),
                pl.Series(f"fill_ts_{pname}", fill_ts),
                pl.Series(f"exit_ts_{pname}", exit_ts),
                pl.Series(f"exit_code_{pname}", xcode.astype(np.int64)),
                pl.Series(f"gross_bps_{pname}", gr),
                pl.Series(f"cost_bps_{pname}", cost),
                pl.Series(f"net_bps_{pname}", net),
                pl.Series(f"mfe_bps_{pname}", mfe),
            )
        frames.append(sub)

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="vertical_relaxed").sort("timestamp")


def run_meta_labeling_engine(
    cand_df: pl.DataFrame,
    engine: str,
    val_start_ts: int,
    test_start_ts: int,
    embargo_ms: int = 86_400_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Stage-2 Meta-Labeling probability filter strictly on Train (Days 1-45),
    select probability threshold strictly on Val (Days 46-60), freeze, and evaluate ONCE on
    completely untouched 30-day Cross-Month Test Set (Days 61-90) across all 3 execution profiles!
    """
    if cand_df.height < 80:
        return {"engine": engine, "status": "insufficient_candidates", "n_total": cand_df.height}

    feat_cols = [c for c in V3_META_FEATURES if c in cand_df.columns]
    ts = cand_df["timestamp"].to_numpy().astype(np.int64)
    # Use conservative worst-case exit_ts across profiles for purging boundary overlaps
    exit_ts = np.maximum(
        cand_df["exit_ts_taker_12bps"].to_numpy().astype(np.int64),
        cand_df["exit_ts_maker_penetrate_5bps"].to_numpy().astype(np.int64),
    )

    # Strict Purged + Embargoed Chronological Split
    tr_mask = (ts < val_start_ts) & (exit_ts > 0) & (exit_ts < val_start_ts - embargo_ms)
    va_mask = (ts >= val_start_ts) & (ts < test_start_ts) & (exit_ts > 0) & (exit_ts < test_start_ts - embargo_ms)
    te_mask = (ts >= test_start_ts) & (exit_ts > 0)

    # Target for Meta-Labeling: positive net return under Maker penetrating execution (the target execution model)
    filled_mk = cand_df["filled_maker_penetrate_5bps"].to_numpy().astype(np.bool_)
    net_mk = cand_df["net_bps_maker_penetrate_5bps"].to_numpy().astype(np.float64)
    side_arr = cand_df["side_num"].to_numpy().astype(np.float64)

    # Feature matrix includes direction interaction (`side_num` + all dimensionless causal factors)
    X_raw = np.column_stack(
        [side_arr]
        + [np.nan_to_num(cand_df[c].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) for c in feat_cols]
    )

    # Train meta-model ONLY on filled training candidates
    tr_fit = tr_mask & filled_mk & (~np.isnan(net_mk))
    va_eval = va_mask & filled_mk & (~np.isnan(net_mk))
    if np.sum(tr_fit) < 40 or np.sum(va_eval) < 15:
        return {"engine": engine, "status": "insufficient_filled_samples", "n_train": int(np.sum(tr_fit)), "n_val": int(np.sum(va_eval))}

    y_tr = (net_mk[tr_fit] > 0.0).astype(np.int64)
    y_va = (net_mk[va_eval] > 0.0).astype(np.int64)
    if len(np.unique(y_tr)) < 2:
        return {"engine": engine, "status": "single_class_train"}

    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_raw[tr_fit]), -6.0, 6.0)
    X_all_s = np.clip(scaler.transform(X_raw), -6.0, 6.0)

    # Blend 50% L2 LogisticRegression (smooth, drift-resistant) + 50% shallow regularized HistGBDT
    lr = LogisticRegression(C=0.08, max_iter=500, class_weight="balanced", random_state=seed)
    lr.fit(X_tr_s, y_tr)

    gb = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.03, max_leaf_nodes=8, max_depth=3,
        min_samples_leaf=25, l2_regularization=10.0, class_weight="balanced", random_state=seed,
    )
    gb.fit(X_tr_s, y_tr)

    p_all = 0.5 * lr.predict_proba(X_all_s)[:, 1] + 0.5 * gb.predict_proba(X_all_s)[:, 1]
    val_auc = round(float(roc_auc_score(y_va, p_all[va_eval])), 4) if len(np.unique(y_va)) == 2 else 0.5

    # Tune probability gate threshold `p_thr` strictly on Validation set (Days 46-60)
    best_thr = 0.50
    best_val_score = -1e9
    for cand_thr in (0.45, 0.50, 0.53, 0.56, 0.60, 0.64):
        m_v = va_eval & (p_all >= cand_thr)
        if np.sum(m_v) < 12:
            continue
        mv = compute_trade_metrics(net_mk[m_v], ts[m_v], min_spacing_ms=0, n_bootstrap=50, seed=seed)
        score = mv["avg_net_return_bps"] * np.sqrt(min(mv["trade_count"], 80) / 15.0)
        if score > best_val_score:
            best_val_score = score
            best_thr = cand_thr

    # Top Logistic coefficients for interpretability
    fnames_all = ["direction_sign"] + feat_cols
    coefs = lr.coef_[0]
    top_coefs = sorted(
        [{"feature": fnames_all[j], "coef": round(float(coefs[j]), 4)} for j in range(len(fnames_all))],
        key=lambda r: -abs(r["coef"]),
    )[:12]

    # Evaluate FROZEN Meta-Model on untouched 30-day Test Set across ALL 3 execution profiles!
    # Also compute unfiltered Primary-only baseline for direct A/B proof of Meta-Labeling value!
    profile_results: dict[str, Any] = {}
    te_trades_by_profile: dict[str, list[dict[str, Any]]] = {}

    for pname in V3_EXEC_PROFILES:
        fl = cand_df[f"filled_{pname}"].to_numpy().astype(np.bool_)
        nt = cand_df[f"net_bps_{pname}"].to_numpy().astype(np.float64)
        gr = cand_df[f"gross_bps_{pname}"].to_numpy().astype(np.float64)
        ex_c = cand_df[f"exit_code_{pname}"].to_numpy().astype(np.int64)
        f_ts = cand_df[f"fill_ts_{pname}"].to_numpy().astype(np.int64)
        x_ts = cand_df[f"exit_ts_{pname}"].to_numpy().astype(np.int64)
        syms = cand_df["symbol"].to_list()
        dirs = cand_df["direction"].to_list()
        regs = cand_df["regime_v3"].to_list()

        # Chronological non-overlapping execution per symbol (1 concurrent position per symbol per engine)
        def _run_non_overlap(sel_mask: np.ndarray):
            idxs = np.where(sel_mask)[0]
            busy_until: dict[str, int] = {}
            chosen = []
            for idx_i in idxs:
                sy = syms[idx_i]
                if ts[idx_i] < busy_until.get(sy, -10**18):
                    continue
                if not fl[idx_i] or np.isnan(nt[idx_i]):
                    continue
                chosen.append(idx_i)
                busy_until[sy] = int(x_ts[idx_i]) + 60_000
            if not chosen:
                return compute_trade_metrics(np.array([])), [], 0.0
            c_arr = np.asarray(chosen, dtype=np.int64)
            # Confidence-weighted return scaling (0.6x to 1.8x around base notional)
            weights = np.clip(0.6 + (p_all[c_arr] - best_thr) * 4.0, 0.6, 1.8)
            w_rets = nt[c_arr] * weights
            met = compute_trade_metrics(nt[c_arr], ts[c_arr], min_spacing_ms=0, seed=seed)
            met["weighted_avg_net_bps"] = round(float(np.mean(w_rets)), 3)
            met["weighted_total_net_bps"] = round(float(np.sum(w_rets)), 2)
            met["avg_gross_bps"] = round(float(np.mean(gr[c_arr])), 3)
            fill_rate = float(np.mean(fl[sel_mask])) if np.sum(sel_mask) > 0 else 0.0
            met["maker_fill_rate"] = round(fill_rate, 4)
            code_map = {1: "TAKE_PROFIT", -1: "STOP_LOSS", 2: "TRAIL_OR_BE", 0: "MAX_HOLD"}
            t_list = [
                {
                    "engine": engine,
                    "symbol": syms[j],
                    "direction": dirs[j],
                    "regime": regs[j],
                    "signal_time": int(ts[j]),
                    "fill_time": int(f_ts[j]),
                    "exit_time": int(x_ts[j]),
                    "meta_prob": round(float(p_all[j]), 4),
                    "size_mult": round(float(weights[pos]), 3),
                    "exit_reason": code_map.get(int(ex_c[j]), "TIME"),
                    "gross_return_bps": round(float(gr[j]), 3),
                    "net_return_bps": round(float(nt[j]), 3),
                    "weighted_net_bps": round(float(w_rets[pos]), 3),
                }
                for pos, j in enumerate(c_arr)
            ]
            return met, t_list, fill_rate

        tr_m, _, _ = _run_non_overlap(tr_mask & (p_all >= best_thr))
        va_m, _, _ = _run_non_overlap(va_mask & (p_all >= best_thr))
        te_m, te_list, _ = _run_non_overlap(te_mask & (p_all >= best_thr))
        te_raw_m, _, _ = _run_non_overlap(te_mask)  # Unfiltered primary baseline

        te_y = (nt[te_mask & fl & (~np.isnan(nt))] > 0.0).astype(np.int64)
        te_p = p_all[te_mask & fl & (~np.isnan(nt))]
        te_auc = round(float(roc_auc_score(te_y, te_p)), 4) if len(np.unique(te_y)) == 2 else 0.5

        profile_results[pname] = {
            "train": tr_m,
            "val": va_m,
            "test_meta_filtered": te_m,
            "test_primary_unfiltered": te_raw_m,
            "test_auc": te_auc,
            "passed_oos": bool(te_m["trade_count"] >= 15 and te_m["avg_net_return_bps"] > 0.0 and te_m["ci95_low_bps"] > 0.0),
            "positive_oos_mean": bool(te_m["trade_count"] >= 15 and te_m["avg_net_return_bps"] > 0.0),
        }
        te_trades_by_profile[pname] = te_list

    return {
        "engine": engine,
        "status": "ok",
        "n_candidates_total": cand_df.height,
        "n_train_fit": int(np.sum(tr_fit)),
        "n_val_eval": int(np.sum(va_eval)),
        "val_auc": val_auc,
        "selected_prob_threshold": best_thr,
        "top_meta_features": top_coefs,
        "profiles": profile_results,
        "test_trades": te_trades_by_profile,
    }


def run_engine_c_cross_sectional_pair(
    panel_df: pl.DataFrame,
    val_start_ts: int,
    test_start_ts: int,
    rebalance_hours: int = 4,
    embargo_ms: int = 86_400_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Engine C: Cross-Sectional Market-Neutral Long-Strong / Short-Weak Pair Engine across 4 symbols.

    1. Samples hourly/4-hourly cross-sections across BTC, ETH, SOL, BNB (strictly causal).
    2. Learns Ridge cross-sectional relative-return score strictly on Train (Days 1-45).
    3. Tunes min spread threshold strictly on Val (Days 46-60) — trades ONLY when cross-sectional dispersion is strong!
    4. Evaluates frozen model ONCE on untouched 30-day OOS Test (Days 61-90) across all 3 cost profiles
       (Dollar-neutral: 50% Long Top-1 + 50% Short Bottom-1 -> 0% net BTC market beta!).
    """
    syms = sorted(panel_df["symbol"].unique().to_list())
    if len(syms) < 3:
        return {"engine": "ENGINE_C_PAIR", "status": "need_at_least_3_symbols"}

    step_ms = rebalance_hours * 3_600_000
    # Sample exact rebalance grid timestamps present across all symbols
    ts_counts = panel_df.group_by("timestamp").len().filter(pl.col("len") == len(syms)).sort("timestamp")
    all_ts = ts_counts["timestamp"].to_numpy().astype(np.int64)
    if len(all_ts) < 200:
        return {"engine": "ENGINE_C_PAIR", "status": "insufficient_aligned_bars"}

    # Warm-up 24h, step every `rebalance_hours`
    t0 = int(all_ts[0]) + 86_400_000
    grid_ts = []
    cur = t0
    idx_ptr = 0
    while idx_ptr < len(all_ts):
        if all_ts[idx_ptr] >= cur:
            grid_ts.append(int(all_ts[idx_ptr]))
            cur = int(all_ts[idx_ptr]) + step_ms
        idx_ptr += 1

    grid_ts_arr = np.asarray(grid_ts, dtype=np.int64)
    sub = panel_df.filter(pl.col("timestamp").is_in(grid_ts_arr)).sort(["timestamp", "symbol"])
    cs_feats = [c for c in CROSS_SECTIONAL_FEATURES if c in sub.columns]

    # Compute forward `rebalance_hours` return strictly for labeling (entry at next bar close/open approximation)
    # Using exact symbol forward price lookup `rebalance_hours` later
    price_piv = sub.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
    pts = price_piv["timestamp"].to_numpy().astype(np.int64)
    pmat = np.column_stack([price_piv[s].to_numpy().astype(np.float64) for s in syms])  # (T, S)
    fwd_ret_bps = np.full_like(pmat, np.nan)
    fwd_ret_bps[:-1] = (pmat[1:] - pmat[:-1]) / np.maximum(pmat[:-1], 1e-9) * 10000.0
    rel_fwd_bps = fwd_ret_bps - np.nanmean(fwd_ret_bps, axis=1, keepdims=True)

    # Build feature tensor (T, S, F)
    T_len = len(pts)
    S_len = len(syms)
    F_len = len(cs_feats)
    X_ten = np.zeros((T_len, S_len, F_len), dtype=np.float64)
    macro_pre_t = np.zeros(T_len, dtype=np.float64)
    for si, sy in enumerate(syms):
        sdf = sub.filter(pl.col("symbol") == sy).sort("timestamp")
        if sdf.height != T_len:
            continue
        for fi, fn in enumerate(cs_feats):
            X_ten[:, si, fi] = np.nan_to_num(sdf[fn].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if si == 0 and "is_macro_pre_window" in sdf.columns:
            macro_pre_t = sdf["is_macro_pre_window"].to_numpy().astype(np.float64)

    # Cross-sectionally demean features at each timestamp T (purely causal at T!)
    X_cs = X_ten - np.mean(X_ten, axis=1, keepdims=True)

    tr_t = (pts < val_start_ts - embargo_ms) & (~np.isnan(rel_fwd_bps[:, 0]))
    va_t = (pts >= val_start_ts) & (pts < test_start_ts - embargo_ms) & (~np.isnan(rel_fwd_bps[:, 0]))
    te_t = (pts >= test_start_ts) & (~np.isnan(rel_fwd_bps[:, 0]))

    if np.sum(tr_t) < 40 or np.sum(va_t) < 15 or np.sum(te_t) < 20:
        return {"engine": "ENGINE_C_PAIR", "status": "insufficient_rebalance_steps"}

    X_tr = X_cs[tr_t].reshape(-1, F_len)
    y_tr = rel_fwd_bps[tr_t].reshape(-1)
    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -5.0, 5.0)
    model = Ridge(alpha=50.0, random_state=seed)
    model.fit(X_tr_s, y_tr)

    X_all_s = np.clip(scaler.transform(X_cs.reshape(-1, F_len)), -5.0, 5.0)
    scores = model.predict(X_all_s).reshape(T_len, S_len)

    # Top weights for interpretability
    top_weights = sorted(
        [{"feature": cs_feats[j], "weight": round(float(model.coef_[j]), 4)} for j in range(F_len)],
        key=lambda r: -abs(r["weight"]),
    )

    # Evaluate pair spreads: Long argmax(score), Short argmin(score), 50/50 dollar-neutral!
    # Gross pair return on total gross notional = 0.5 * (ret_long - ret_short)
    spreads = np.max(scores, axis=1) - np.min(scores, axis=1)
    long_idx = np.argmax(scores, axis=1)
    short_idx = np.argmin(scores, axis=1)
    gross_pair = np.array(
        [0.5 * (fwd_ret_bps[t, long_idx[t]] - fwd_ret_bps[t, short_idx[t]]) for t in range(T_len)],
        dtype=np.float64,
    )

    # Pick minimum conviction spread quantile strictly on Validation set (using maker 4bps cost)
    best_q = 0.0
    best_val_sc = -1e9
    tr_spreads = spreads[tr_t]
    for q in (0.0, 0.30, 0.50, 0.65, 0.75):
        thr = float(np.quantile(tr_spreads, q))
        mv = va_t & (spreads >= thr) & (macro_pre_t < 0.5)
        if np.sum(mv) < 10:
            continue
        m = compute_trade_metrics(gross_pair[mv] - 4.5, pts[mv], seed=seed)
        sc = m["avg_net_return_bps"] * np.sqrt(m["trade_count"])
        if sc > best_val_sc:
            best_val_sc = sc
            best_q = q
    spread_thr = float(np.quantile(tr_spreads, best_q))

    # Cost assumptions for dollar-neutral pair (50% long + 50% short = 1.0x total round-trip notional):
    # - taker_12bps: 12.0 bps
    # - maker_penetrate_5bps: Maker 2bps entry + Maker/Taker avg 3bps exit = 5.0 bps
    # - vip_maker_2bps: 2.0 bps
    pair_costs = {"taker_12bps": 12.0, "maker_penetrate_5bps": 5.0, "vip_maker_2bps": 2.0}
    profiles: dict[str, Any] = {}
    test_trades: dict[str, list[dict[str, Any]]] = {}

    for pname, c_bps in pair_costs.items():
        tr_sel = tr_t & (spreads >= spread_thr) & (macro_pre_t < 0.5)
        va_sel = va_t & (spreads >= spread_thr) & (macro_pre_t < 0.5)
        te_sel = te_t & (spreads >= spread_thr) & (macro_pre_t < 0.5)

        tr_m = compute_trade_metrics(gross_pair[tr_sel] - c_bps, pts[tr_sel], seed=seed)
        va_m = compute_trade_metrics(gross_pair[va_sel] - c_bps, pts[va_sel], seed=seed)
        te_m = compute_trade_metrics(gross_pair[te_sel] - c_bps, pts[te_sel], seed=seed)
        te_m["avg_gross_bps"] = round(float(np.mean(gross_pair[te_sel])), 3) if np.sum(te_sel) else 0.0

        profiles[pname] = {
            "train": tr_m,
            "val": va_m,
            "test_meta_filtered": te_m,
            "passed_oos": bool(te_m["trade_count"] >= 15 and te_m["avg_net_return_bps"] > 0.0 and te_m["ci95_low_bps"] > 0.0),
            "positive_oos_mean": bool(te_m["trade_count"] >= 15 and te_m["avg_net_return_bps"] > 0.0),
        }
        te_i = np.where(te_sel)[0]
        test_trades[pname] = [
            {
                "engine": "ENGINE_C_PAIR",
                "symbol": f"L:{syms[long_idx[j]][:-4]}/S:{syms[short_idx[j]][:-4]}",
                "direction": "PAIR_NEUTRAL",
                "regime": "CROSS_SECTIONAL",
                "signal_time": int(pts[j]),
                "fill_time": int(pts[j]),
                "exit_time": int(pts[j + 1]) if j + 1 < T_len else int(pts[j] + step_ms),
                "meta_prob": round(float(spreads[j]), 3),
                "size_mult": 1.0,
                "exit_reason": f"REBALANCE_{rebalance_hours}H",
                "gross_return_bps": round(float(gross_pair[j]), 3),
                "net_return_bps": round(float(gross_pair[j] - c_bps), 3),
                "weighted_net_bps": round(float(gross_pair[j] - c_bps), 3),
            }
            for j in te_i
        ]

    return {
        "engine": "ENGINE_C_PAIR",
        "status": "ok",
        "rebalance_hours": rebalance_hours,
        "selected_spread_quantile": best_q,
        "spread_threshold": round(spread_thr, 4),
        "top_meta_features": top_weights,
        "profiles": profiles,
        "test_trades": test_trades,
    }


def build_combined_v3_portfolio(
    engine_results: dict[str, dict[str, Any]],
    initial_capital: float = 10_000.0,
    base_notional: float = 2_000.0,
) -> dict[str, Any]:
    """Assemble strictly chronological 30-day OOS combined portfolio curves & engine attribution for all 3 profiles."""
    out: dict[str, Any] = {}
    for pname in V3_EXEC_PROFILES:
        all_trades: list[dict[str, Any]] = []
        attrib: dict[str, Any] = {}
        for ename, eres in engine_results.items():
            if eres.get("status") != "ok":
                continue
            tlist = eres.get("test_trades", {}).get(pname, [])
            # Deploy an engine into the live portfolio ONLY if its validation mean net return > 0!
            val_mean = eres["profiles"][pname]["val"]["avg_net_return_bps"]
            val_n = eres["profiles"][pname]["val"]["trade_count"]
            deployed = bool(val_n >= 10 and val_mean > 0.0)
            nets = np.array([t["weighted_net_bps"] for t in tlist], dtype=np.float64) if tlist else np.array([])
            attrib[ename] = {
                "deployed_by_val_gate": deployed,
                "val_avg_net_bps": val_mean,
                "val_trades": val_n,
                "test_trades": len(tlist),
                "test_win_rate": round(float(np.mean(nets > 0)), 4) if len(nets) else 0.0,
                "test_avg_net_bps": round(float(np.mean(nets)), 3) if len(nets) else 0.0,
                "test_total_net_bps": round(float(np.sum(nets)), 2) if len(nets) else 0.0,
                "test_pnl_usd": round(float(np.sum(nets) * base_notional / 10000.0), 2) if len(nets) else 0.0,
            }
            all_trades.extend(tlist)

        # Build BOTH "all-engines-equal-research" curve AND "val-gated-deployed" curve
        def _curve(t_rows: list[dict[str, Any]]):
            ordered = sorted(t_rows, key=lambda r: r["exit_time"])
            eq = initial_capital
            peak = eq
            max_dd = 0.0
            curve = []
            nets = []
            for r in ordered:
                pnl = base_notional * (r["weighted_net_bps"] / 10000.0)
                eq += pnl
                peak = max(peak, eq)
                dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
                max_dd = max(max_dd, dd)
                nets.append(r["weighted_net_bps"])
                curve.append(
                    {
                        "timestamp": r["exit_time"],
                        "equity_usd": round(eq, 2),
                        "drawdown_pct": round(dd, 3),
                        "engine": r["engine"],
                        "pnl_usd": round(pnl, 2),
                    }
                )
            met = compute_trade_metrics(np.asarray(nets, dtype=np.float64))
            return {
                "trade_count": len(ordered),
                "win_rate": met["win_rate"],
                "avg_net_return_bps": met["avg_net_return_bps"],
                "profit_factor": met["profit_factor"],
                "ci95_low_bps": met["ci95_low_bps"],
                "ci95_high_bps": met["ci95_high_bps"],
                "final_equity_usd": round(eq, 2),
                "total_pnl_usd": round(eq - initial_capital, 2),
                "return_pct": round((eq - initial_capital) / initial_capital * 100.0, 3),
                "max_drawdown_pct": round(max_dd, 3),
                "equity_curve": curve,
                "trades": ordered,
            }

        deployed_trades = [t for t in all_trades if attrib.get(t["engine"], {}).get("deployed_by_val_gate", False)]
        out[pname] = {
            "all_engines_combined": _curve(all_trades),
            "val_gated_portfolio": _curve(deployed_trades),
            "engine_attribution": attrib,
        }
    return out
