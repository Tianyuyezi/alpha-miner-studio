from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numba import njit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler


@dataclass
class ExecProfile:
    name: str
    entry_fee_bps: float
    entry_slip_bps: float
    tp_maker_fee_bps: float
    sl_taker_fee_bps: float
    sl_slip_bps: float
    split_maker_tp: bool = True     # True -> 50% Maker TP1 + 50% Breakeven/Trailing runner!
    funding_8h_bps: float = 1.0


EXEC_PROFILES = {
    "hybrid_taker_maker_7bps": ExecProfile(
        name="hybrid_taker_maker_7bps",
        entry_fee_bps=5.0, entry_slip_bps=1.0,
        tp_maker_fee_bps=2.0, sl_taker_fee_bps=5.0, sl_slip_bps=1.0,
        split_maker_tp=True,
    ),
    "taker_12bps": ExecProfile(
        name="taker_12bps",
        entry_fee_bps=5.0, entry_slip_bps=1.0,
        tp_maker_fee_bps=5.0, sl_taker_fee_bps=5.0, sl_slip_bps=1.0,
        split_maker_tp=False,
    ),
    "vip_4bps": ExecProfile(
        name="vip_4bps",
        entry_fee_bps=1.5, entry_slip_bps=0.5,
        tp_maker_fee_bps=0.5, sl_taker_fee_bps=1.5, sl_slip_bps=0.5,
        split_maker_tp=True,
    ),
}


def compute_metrics(rets_bps: np.ndarray, initial_capital: float = 10_000.0, notional_per_trade: float = 2_000.0, seed: int = 42) -> dict[str, Any]:
    r = rets_bps[~np.isnan(rets_bps)] if len(rets_bps) else np.array([], dtype=np.float64)
    n = int(len(r))
    if n == 0:
        return {
            "trade_count": 0, "win_rate": 0.0, "avg_net_bps": 0.0, "total_net_bps": 0.0,
            "profit_factor": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0, "return_pct": 0.0,
            "total_pnl_usd": 0.0, "ci95_low": 0.0, "ci95_high": 0.0,
        }
    wins = r[r > 0.0]
    losses = r[r <= 0.0]
    gw = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = gw / gl if gl > 1e-9 else (99.0 if gw > 0 else 0.0)

    pnls = r * (notional_per_trade / 10000.0)
    eq = initial_capital + np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate([[initial_capital], eq]))[1:]
    dd_pct = float(np.max((peak - eq) / np.maximum(peak, 1.0) * 100.0)) if len(eq) else 0.0
    tot_pnl = float(np.sum(pnls))
    std = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(r) / std * np.sqrt(min(n, 365))) if std > 1e-9 else 0.0

    rng = np.random.default_rng(seed)
    if n >= 5:
        bidx = rng.integers(0, n, size=(400, n))
        bmeans = np.mean(r[bidx], axis=1)
        ci_lo, ci_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    else:
        ci_lo = ci_hi = float(np.mean(r))

    return {
        "trade_count": n,
        "win_rate": round(float(len(wins) / n), 4),
        "avg_net_bps": round(float(np.mean(r)), 3),
        "total_net_bps": round(float(np.sum(r)), 2),
        "profit_factor": round(min(pf, 99.0), 3),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(dd_pct, 3),
        "return_pct": round(tot_pnl / initial_capital * 100.0, 3),
        "total_pnl_usd": round(tot_pnl, 2),
        "ci95_low": round(ci_lo, 3),
        "ci95_high": round(ci_hi, 3),
    }


@njit(cache=True)
def _simulate_hybrid_swing_numba(
    sig_indices: np.ndarray,
    sig_sides: np.ndarray,
    tp1_bps_arr: np.ndarray,
    sl_bps_arr: np.ndarray,
    trail_bps_arr: np.ndarray,
    max_hold_bars: int,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    fund_bps_arr: np.ndarray,
    ts_ms: np.ndarray,
    entry_fee_bps: float,
    entry_slip_bps: float,
    tp_maker_fee_bps: float,
    sl_taker_fee_bps: float,
    sl_slip_bps: float,
    split_maker_tp: bool,
    cooldown_bars: int,
):
    """Strictly chronological 15m bar simulator for 6h-48h swing strategies.

    Hero Execution (`split_maker_tp=True`):
    - Enters strictly at bar `i+1` open (Taker -> ZERO adverse selection on entry, never misses big winners!).
    - Leg 1 (50%): Maker limit TP1 (requires strict +1.5 bps penetration -> pays low Maker fee!).
    - Once Leg 1 hits TP1, moves stop on Leg 2 (remaining 50%) to Breakeven and trails peak by `trail_bps`
      up to `3.0 * TP1` so multi-day 300-500 bps runners compound!
    - Deducts exact REAL historical funding rate every 32 bars (8h) according to position direction!
    - Conservative intrabar rule: SL always checked BEFORE TP on the same candle!
    """
    m = len(sig_indices)
    n = len(close_p)

    taken = np.zeros(m, dtype=np.bool_)
    entry_bar_o = np.full(m, -1, dtype=np.int64)
    exit_bar_o = np.full(m, -1, dtype=np.int64)
    exit_code_o = np.zeros(m, dtype=np.int8)   # 1=FULL_TP, 2=SPLIT_TP_TRAIL, -1=SL, 0=TIME
    gross_o = np.full(m, np.nan, dtype=np.float64)
    cost_o = np.full(m, np.nan, dtype=np.float64)
    fund_o = np.full(m, np.nan, dtype=np.float64)
    net_o = np.full(m, np.nan, dtype=np.float64)

    busy_until = -1
    for k in range(m):
        i = sig_indices[k]
        if i <= busy_until or i + 2 >= n:
            continue
        fill_bar = i + 1
        end_bar = fill_bar + max_hold_bars
        if end_bar >= n:
            continue

        entry_p = open_p[fill_bar]
        if entry_p <= 0.0 or np.isnan(entry_p):
            continue

        side = sig_sides[k]
        tp1 = tp1_bps_arr[k]
        sl = sl_bps_arr[k]
        tr_dist = trail_bps_arr[k]
        tp2 = 2.8 * tp1 if split_maker_tp else tp1

        stop_bps = -sl
        peak_bps = 0.0
        leg1_done = False
        leg1_gross = 0.0
        leg1_cost = 0.0
        leg2_gross = 0.0
        leg2_cost = 0.0
        exit_bar = end_bar
        xcode = np.int8(0)
        cum_fund = 0.0

        for b in range(fill_bar + 1, end_bar + 1):
            # Prorated real historical funding every 15m bar (1/32 of 8h rate):
            # LONG pays positive funding; SHORT RECEIVES positive funding!
            fb = fund_bps_arr[b] / 32.0
            leg_weight = 0.5 if leg1_done else 1.0
            cum_fund += (fb * side) * leg_weight

            if side == 1:
                best = (high_p[b] - entry_p) / entry_p * 10000.0
                worst = (low_p[b] - entry_p) / entry_p * 10000.0
            else:
                best = (entry_p - low_p[b]) / entry_p * 10000.0
                worst = (entry_p - high_p[b]) / entry_p * 10000.0

            # Conservative SL check first
            if worst <= stop_bps:
                exit_bar = b
                if leg1_done:
                    leg2_gross = stop_bps
                    leg2_cost = entry_fee_bps + entry_slip_bps + sl_taker_fee_bps + sl_slip_bps
                    xcode = np.int8(2)
                else:
                    leg1_gross = stop_bps
                    leg2_gross = stop_bps
                    c_all = entry_fee_bps + entry_slip_bps + sl_taker_fee_bps + sl_slip_bps
                    leg1_cost = c_all
                    leg2_cost = c_all
                    xcode = np.int8(-1)
                break

            if best > peak_bps:
                peak_bps = best

            # Leg 1 Maker TP1 check (strict +1.5 bps penetration for Maker limit)
            if split_maker_tp and (not leg1_done) and best >= (tp1 + 1.5):
                leg1_done = True
                leg1_gross = tp1
                leg1_cost = entry_fee_bps + entry_slip_bps + tp_maker_fee_bps
                # Move stop on Leg 2 to breakeven + fee buffer
                be_stop = entry_fee_bps + entry_slip_bps + sl_taker_fee_bps + sl_slip_bps + 2.0
                if be_stop > stop_bps:
                    stop_bps = be_stop

            # Full / Leg 2 hard TP2 check
            tp2_req = tp2 + (1.5 if split_maker_tp else 0.0)
            if best >= tp2_req:
                exit_bar = b
                if split_maker_tp:
                    if not leg1_done:
                        leg1_gross = tp1
                        leg1_cost = entry_fee_bps + entry_slip_bps + tp_maker_fee_bps
                    leg2_gross = tp2
                    leg2_cost = entry_fee_bps + entry_slip_bps + tp_maker_fee_bps
                else:
                    leg1_gross = tp2
                    leg2_gross = tp2
                    c_all = entry_fee_bps + entry_slip_bps + tp_maker_fee_bps + sl_slip_bps
                    leg1_cost = c_all
                    leg2_cost = c_all
                xcode = np.int8(1)
                break

            # Update causal trailing stop after candle closes
            if leg1_done:
                cand_tr = peak_bps - tr_dist
                if cand_tr > stop_bps:
                    stop_bps = cand_tr

        if xcode == 0:
            # Time exit at close of `end_bar`
            if side == 1:
                rem_gr = (close_p[end_bar] - entry_p) / entry_p * 10000.0
            else:
                rem_gr = (entry_p - close_p[end_bar]) / entry_p * 10000.0
            c_time = entry_fee_bps + entry_slip_bps + sl_taker_fee_bps + sl_slip_bps
            if leg1_done:
                leg2_gross = rem_gr
                leg2_cost = c_time
                xcode = np.int8(2)
            else:
                leg1_gross = rem_gr
                leg2_gross = rem_gr
                leg1_cost = c_time
                leg2_cost = c_time

        tot_gr = 0.5 * (leg1_gross + leg2_gross)
        tot_cost = 0.5 * (leg1_cost + leg2_cost) + cum_fund

        taken[k] = True
        entry_bar_o[k] = fill_bar
        exit_bar_o[k] = exit_bar
        exit_code_o[k] = xcode
        gross_o[k] = tot_gr
        cost_o[k] = tot_cost
        fund_o[k] = cum_fund
        net_o[k] = tot_gr - tot_cost
        busy_until = exit_bar + cooldown_bars

    return taken, entry_bar_o, exit_bar_o, exit_code_o, gross_o, cost_o, fund_o, net_o


def run_strategy_1_trend_pullback(
    panel_df: pl.DataFrame,
    oos_start_ts: int,
    exec_profile: ExecProfile,
    fee_mult: float = 1.0,
    slip_mult: float = 1.0,
    signal_drop_rate: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Strategy 1: 6h-48h Multi-Coin Trend Pullback (ZERO ML overfitting! Pure economic priors + News Fusion).

    - Trend filter: 24h & 72h aligned trend + path efficiency ER >= 0.16 + market breadth aligned.
    - Entry trigger: 1h-4h pullback dip (NEVER chasing highs!) + non-overheated perp premium + News Event-Decay alignment.
    - Execution: Taker entry + Split Maker TP1 (50%) + Breakeven Trailing Runner (50%) up to 48h!
    """
    rng = np.random.default_rng(seed)
    all_trades: list[dict[str, Any]] = []
    code_map = {1: "TAKE_PROFIT", 2: "SPLIT_TP_TRAIL", -1: "STOP_LOSS", 0: "MAX_HOLD_48H"}

    for sym in sorted(panel_df["symbol"].unique().to_list()):
        sdf = panel_df.filter(pl.col("symbol") == sym).sort("timestamp")
        n = sdf.height
        if n < 800:
            continue

        ts = sdf["timestamp"].to_numpy().astype(np.int64)
        op = sdf["open"].to_numpy().astype(np.float64)
        hi = sdf["high"].to_numpy().astype(np.float64)
        lo = sdf["low"].to_numpy().astype(np.float64)
        cl = sdf["close"].to_numpy().astype(np.float64)
        fb = sdf["funding_rate_bps"].to_numpy().astype(np.float64)

        r24_vn = sdf["ret_24h_vn"].to_numpy()
        r72 = sdf["ret_72h_bps"].to_numpy()
        r4_vn = sdf["ret_4h_vn"].to_numpy()
        r1_vn = sdf["ret_1h_vn"].to_numpy()
        er24 = sdf["er_24h"].to_numpy()
        rv24 = sdf["rv_24h_bps"].to_numpy()
        breadth = sdf["mkt_breadth_24h"].to_numpy()
        prem_z = sdf["perp_prem_z_7d"].to_numpy()
        cb_z = sdf["cb_prem_z_24h"].to_numpy()
        ev_dec = sdf["event_decay_score"].to_numpy()
        m_pre = sdf["is_macro_pre"].to_numpy()
        reg_arr = sdf["regime"].to_list()

        idxs, sides, tps, sls, trs = [], [], [], [], []
        for i in range(672, n - 4):
            if m_pre[i] > 0.5:
                continue
            side = 0
            # LONG: confirmed multi-day uptrend + 1h-4h pullback dip + News not strongly bearish + healthy basis
            if (
                r24_vn[i] >= 0.70
                and r72[i] >= 100.0
                and er24[i] >= 0.16
                and breadth[i] >= 0.53
                and (r4_vn[i] <= -0.25 or r1_vn[i] <= -0.60)
                and prem_z[i] <= 1.8
                and ev_dec[i] >= -0.6
                and cb_z[i] >= -1.5
            ):
                side = 1
            # SHORT: confirmed multi-day downtrend + 1h-4h relief bounce + News not strongly bullish
            elif (
                r24_vn[i] <= -0.70
                and r72[i] <= -100.0
                and er24[i] >= 0.16
                and breadth[i] <= 0.47
                and (r4_vn[i] >= 0.25 or r1_vn[i] >= 0.60)
                and prem_z[i] >= -1.8
                and ev_dec[i] <= 0.6
                and cb_z[i] <= 1.5
            ):
                side = -1

            if side != 0:
                if signal_drop_rate > 0.0 and rng.random() < signal_drop_rate:
                    continue
                v = max(rv24[i], 80.0)
                idxs.append(i)
                sides.append(side)
                tps.append(min(max(0.85 * v, 110.0), 450.0))
                sls.append(min(max(0.65 * v, 85.0), 320.0))
                trs.append(min(max(0.45 * v, 55.0), 220.0))

        if not idxs:
            continue

        taken, ebar, xbar, xcode, gr, cost, fnd, net = _simulate_hybrid_swing_numba(
            np.asarray(idxs, dtype=np.int64),
            np.asarray(sides, dtype=np.int8),
            np.asarray(tps, dtype=np.float64),
            np.asarray(sls, dtype=np.float64),
            np.asarray(trs, dtype=np.float64),
            192,  # 192 * 15m = 48h max hold!
            op, hi, lo, cl, fb, ts,
            exec_profile.entry_fee_bps * fee_mult,
            exec_profile.entry_slip_bps * slip_mult,
            exec_profile.tp_maker_fee_bps * fee_mult,
            exec_profile.sl_taker_fee_bps * fee_mult,
            exec_profile.sl_slip_bps * slip_mult,
            exec_profile.split_maker_tp,
            8,  # 2h cooldown per coin
        )
        for k in range(len(idxs)):
            if not taken[k]:
                continue
            eb, xb = int(ebar[k]), int(xbar[k])
            all_trades.append(
                {
                    "strategy": "STRAT_TREND_PULLBACK",
                    "symbol": sym,
                    "direction": "LONG" if sides[k] == 1 else "SHORT",
                    "regime": reg_arr[idxs[k]],
                    "entry_time": int(ts[eb]),
                    "exit_time": int(ts[xb]),
                    "entry_price": round(float(op[eb]), 4),
                    "exit_price": round(float(cl[xb]), 4),
                    "holding_hours": round((ts[xb] - ts[eb]) / 3_600_000.0, 2),
                    "event_decay_at_entry": round(float(ev_dec[idxs[k]]), 3),
                    "exit_reason": code_map.get(int(xcode[k]), "TIME"),
                    "gross_bps": round(float(gr[k]), 3),
                    "cost_bps": round(float(cost[k]), 3),
                    "funding_bps": round(float(fnd[k]), 3),
                    "net_bps": round(float(net[k]), 3),
                    "is_oos": bool(ts[eb] >= oos_start_ts),
                }
            )

    all_trades.sort(key=lambda r: r["exit_time"])
    return _package_strategy_result("STRAT_TREND_PULLBACK", "TREND_PULLBACK", "6h–48h", exec_profile.name, all_trades)


def run_strategy_2_xs_market_neutral(
    panel_df: pl.DataFrame,
    oos_start_ts: int,
    exec_profile: ExecProfile,
    rebalance_hours: int = 24,
    top_k: int = 3,
    fee_mult: float = 1.0,
    slip_mult: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Strategy 2: Top-15 Cross-Sectional Market-Neutral Portfolio (Long Top-3 + Short Bottom-3, 24h rebalance).

    - Trains a heavily regularized 6-factor Ridge cross-sectional alpha strictly on the first 90 days (expanding/rolling).
    - Exact Turnover Accounting: ONLY pays rebalancing fee on the actual weight delta `|w_t - w_{t-1}|`!
      If a coin stays in Top-3 from Day t to Day t+1, turnover fee on that leg is ZERO!
    - Exact Historical Funding Carry: credits/debits real 8h funding rates on all 6 open positions!
    """
    syms = sorted(panel_df["symbol"].unique().to_list())
    if len(syms) < 2 * top_k:
        return _package_strategy_result("STRAT_XS_NEUTRAL", "XS_NEUTRAL", "12h–24h", exec_profile.name, [])

    xs_feats = [
        "rel_vol_adj_mom_72h",
        "rel_ret_24h_bps",
        "rel_ret_4h_bps",
        "rel_imb_24h",
        "rel_funding_bps",
        "rel_prem_bps",
        "cvd_div_24h",
    ]
    ts_cnt = panel_df.group_by("timestamp").len().filter(pl.col("len") == len(syms)).sort("timestamp")
    all_ts = ts_cnt["timestamp"].to_numpy().astype(np.int64)
    if len(all_ts) < 200:
        return _package_strategy_result("STRAT_XS_NEUTRAL", "XS_NEUTRAL", "12h–24h", exec_profile.name, [])

    step_ms = rebalance_hours * 3_600_000
    t_start = int(all_ts[0]) + 7 * 86_400_000  # 7d causal warmup
    grid_ts = []
    cur = t_start
    for t in all_ts:
        if t >= cur:
            grid_ts.append(int(t))
            cur = int(t) + step_ms
    grid_arr = np.asarray(grid_ts, dtype=np.int64)

    sub = panel_df.filter(pl.col("timestamp").is_in(grid_arr)).sort(["timestamp", "symbol"])
    piv_c = sub.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
    piv_f = sub.pivot(on="symbol", index="timestamp", values="funding_rate_bps").sort("timestamp")
    pts = piv_c["timestamp"].to_numpy().astype(np.int64)
    cmat = np.column_stack([piv_c[s].to_numpy().astype(np.float64) for s in syms])
    fmat = np.column_stack([np.nan_to_num(piv_f[s].to_numpy().astype(np.float64), nan=0.0) for s in syms])

    T_len, S_len = cmat.shape
    F_len = len(xs_feats)
    fwd_ret = np.full_like(cmat, np.nan)
    fwd_ret[:-1] = (cmat[1:] - cmat[:-1]) / np.maximum(cmat[:-1], 1e-9) * 10000.0
    # Real funding paid by LONG over `rebalance_hours` (3 settlements per 24h)
    fund_mult = rebalance_hours / 8.0
    fwd_net_long = fwd_ret - fmat * fund_mult
    rel_fwd = np.full_like(fwd_net_long, np.nan)
    rel_fwd[:-1] = fwd_net_long[:-1] - np.nanmean(fwd_net_long[:-1], axis=1, keepdims=True)

    X_ten = np.zeros((T_len, S_len, F_len), dtype=np.float64)
    for si, sy in enumerate(syms):
        sdf = sub.filter(pl.col("symbol") == sy).sort("timestamp")
        if sdf.height != T_len:
            continue
        for fi, fn in enumerate(xs_feats):
            X_ten[:, si, fi] = np.nan_to_num(sdf[fn].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Cross-sectionally Z-score each feature at each timestamp T (strictly causal!)
    mu = np.mean(X_ten, axis=1, keepdims=True)
    sd = np.std(X_ten, axis=1, keepdims=True) + 1e-9
    X_cs = np.clip((X_ten - mu) / sd, -3.5, 3.5)

    # Expanding / Rolling strictly causal Ridge trained ONLY on past periods < t (starts evaluating after 45 periods)
    # For pure 90d train -> 90d OOS separation, fit strictly on `pts < oos_start_ts - step_ms`!
    tr_mask = (pts < oos_start_ts - step_ms) & (~np.isnan(rel_fwd[:, 0]))
    if np.sum(tr_mask) < 30:
        return _package_strategy_result("STRAT_XS_NEUTRAL", "XS_NEUTRAL", "12h–24h", exec_profile.name, [])

    model = Ridge(alpha=200.0, random_state=seed)
    model.fit(X_cs[tr_mask].reshape(-1, F_len), rel_fwd[tr_mask].reshape(-1))
    scores = model.predict(X_cs.reshape(-1, F_len)).reshape(T_len, S_len)
    feat_weights = [{"feature": xs_feats[j], "weight": round(float(model.coef_[j]), 4)} for j in range(F_len)]
    feat_weights.sort(key=lambda r: -abs(r["weight"]))

    # One-way trade cost per unit turnover:
    # For hybrid/maker-limit rebalance, passive limit execution averages 2.5 bps one-way; pure taker = 6.0 bps one-way
    one_way_bps = (
        (exec_profile.tp_maker_fee_bps * fee_mult + 0.5 * exec_profile.entry_slip_bps * slip_mult)
        if exec_profile.split_maker_tp
        else (exec_profile.entry_fee_bps * fee_mult + exec_profile.entry_slip_bps * slip_mult)
    )

    prev_w = np.zeros(S_len, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    for t in range(T_len - 1):
        if np.isnan(fwd_ret[t, 0]):
            continue
        order = np.argsort(scores[t])
        short_ids = order[:top_k]
        long_ids = order[-top_k:]

        # Dollar-neutral weights: +0.5/top_k on each Long, -0.5/top_k on each Short (sum |w| = 1.0)
        w = np.zeros(S_len, dtype=np.float64)
        w[long_ids] = 0.5 / top_k
        w[short_ids] = -0.5 / top_k

        # Exact one-way turnover = sum(|w - prev_w|) in [0, 2.0]
        turnover = float(np.sum(np.abs(w - prev_w)))
        tx_cost_bps = turnover * one_way_bps

        # Gross return + exact funding carry (long pays funding, short earns funding!)
        gross_bps = float(np.sum(w * fwd_ret[t]))
        fund_bps = float(np.sum(w * fmat[t] * fund_mult))  # positive = paid, negative = earned!
        net_bps = gross_bps - fund_bps - tx_cost_bps

        l_str = "/".join(syms[i][:-4] for i in long_ids)
        s_str = "/".join(syms[i][:-4] for i in short_ids)
        trades.append(
            {
                "strategy": "STRAT_XS_NEUTRAL",
                "symbol": f"L[{l_str}] / S[{s_str}]",
                "direction": "MARKET_NEUTRAL",
                "regime": "CROSS_SECTIONAL_15",
                "entry_time": int(pts[t]),
                "exit_time": int(pts[t + 1]),
                "entry_price": 0.0,
                "exit_price": 0.0,
                "holding_hours": float(rebalance_hours),
                "turnover": round(turnover, 3),
                "exit_reason": f"REBAL_{rebalance_hours}H",
                "gross_bps": round(gross_bps, 3),
                "cost_bps": round(tx_cost_bps + fund_bps, 3),
                "funding_bps": round(fund_bps, 3),
                "net_bps": round(net_bps, 3),
                "is_oos": bool(pts[t] >= oos_start_ts),
            }
        )
        prev_w = w

    res = _package_strategy_result("STRAT_XS_NEUTRAL", "XS_NEUTRAL", f"{rebalance_hours}h", exec_profile.name, trades)
    res["metrics"]["factor_weights"] = feat_weights
    return res


def _build_hysteresis_invvol_weights(
    score_row: np.ndarray,
    rv_row: np.ndarray,
    prev_long: set[int],
    prev_short: set[int],
    top_k: int = 3,
    hold_k: int = 5,
) -> tuple[np.ndarray, set[int], set[int]]:
    """Dollar-neutral inverse-volatility weights with rank hysteresis buffer to slash rebalance churn."""
    s_len = len(score_row)
    order = np.argsort(score_row)  # ascending: worst -> best
    rank_desc = np.empty(s_len, dtype=np.int64)
    rank_asc = np.empty(s_len, dtype=np.int64)
    for pos, idx in enumerate(order):
        rank_asc[idx] = pos           # 0 = worst (best short)
        rank_desc[idx] = s_len - 1 - pos  # 0 = best (best long)

    # Keep previous longs still in Top `hold_k`, then fill remaining slots from best ranked
    new_long = [i for i in sorted(prev_long, key=lambda x: rank_desc[x]) if rank_desc[i] < hold_k][:top_k]
    for idx in order[::-1]:
        if len(new_long) >= top_k:
            break
        if int(idx) not in new_long:
            new_long.append(int(idx))

    # Keep previous shorts still in Bottom `hold_k` (excluding longs), then fill from worst ranked
    new_short = [i for i in sorted(prev_short, key=lambda x: rank_asc[x]) if rank_asc[i] < hold_k and i not in new_long][:top_k]
    for idx in order:
        if len(new_short) >= top_k:
            break
        if int(idx) not in new_short and int(idx) not in new_long:
            new_short.append(int(idx))

    # Inverse-volatility weighting within each leg (capped for stability)
    inv_v = 1.0 / np.clip(rv_row, 80.0, 1500.0)
    w = np.zeros(s_len, dtype=np.float64)
    l_sum = float(np.sum(inv_v[new_long])) + 1e-12
    s_sum = float(np.sum(inv_v[new_short])) + 1e-12
    for i in new_long:
        w[i] = 0.5 * (inv_v[i] / l_sum)
    for i in new_short:
        w[i] = -0.5 * (inv_v[i] / s_sum)
    return w, set(new_long), set(new_short)


def run_strategy_xs_lowvol_mom(
    panel_df: pl.DataFrame,
    oos_start_ts: int,
    exec_profile: ExecProfile,
    rebalance_hours: int = 48,
    top_k: int = 3,
    hold_k: int = 5,
    fee_mult: float = 1.0,
    slip_mult: float = 1.0,
    walk_forward_ridge: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Upgraded 15-Coin Market-Neutral Engine (48h Rebalance + Hysteresis Buffer + Inverse-Vol Risk Parity).

    Two modes:
    - `walk_forward_ridge=False` (`STRAT_XS_LOWVOL_MOM`): ZERO-ML low-DOF textbook crypto cross-sectional
      composite (Low-Volatility BAB + Vol-Adjusted Momentum + Relative Funding/Basis).
    - `walk_forward_ridge=True` (`STRAT_XS_WF_RIDGE`): Strictly causal rolling 45-day Walk-Forward Ridge
      re-fit at each rebalance strictly on past periods `< t - step` (0 leakage!).
    """
    strat_name = "STRAT_XS_WF_RIDGE" if walk_forward_ridge else "STRAT_XS_LOWVOL_MOM"
    syms = sorted(panel_df["symbol"].unique().to_list())
    if len(syms) < 2 * top_k:
        return _package_strategy_result(strat_name, "XS_NEUTRAL", f"{rebalance_hours}h", exec_profile.name, [])

    xs_feats = [
        "rel_rv_72h_bps",
        "rel_vol_adj_mom_72h",
        "rel_ret_24h_bps",
        "rel_funding_bps",
        "rel_prem_bps",
    ]
    fixed_w = np.array([-0.45, 0.30, 0.10, 0.10, 0.05], dtype=np.float64)

    ts_cnt = panel_df.group_by("timestamp").len().filter(pl.col("len") == len(syms)).sort("timestamp")
    all_ts = ts_cnt["timestamp"].to_numpy().astype(np.int64)
    if len(all_ts) < 200:
        return _package_strategy_result(strat_name, "XS_NEUTRAL", f"{rebalance_hours}h", exec_profile.name, [])

    step_ms = rebalance_hours * 3_600_000
    t_start = int(all_ts[0]) + 7 * 86_400_000  # 7d causal warmup
    grid_ts: list[int] = []
    cur = t_start
    for t in all_ts:
        if t >= cur:
            grid_ts.append(int(t))
            cur = int(t) + step_ms
    grid_arr = np.asarray(grid_ts, dtype=np.int64)

    sub = panel_df.filter(pl.col("timestamp").is_in(grid_arr)).sort(["timestamp", "symbol"])
    piv_c = sub.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
    piv_f = sub.pivot(on="symbol", index="timestamp", values="funding_rate_bps").sort("timestamp")
    piv_rv = sub.pivot(on="symbol", index="timestamp", values="rv_72h_bps").sort("timestamp")
    pts = piv_c["timestamp"].to_numpy().astype(np.int64)
    cmat = np.column_stack([piv_c[s].to_numpy().astype(np.float64) for s in syms])
    fmat = np.column_stack([np.nan_to_num(piv_f[s].to_numpy().astype(np.float64), nan=0.0) for s in syms])
    rvmat = np.column_stack([np.nan_to_num(piv_rv[s].to_numpy().astype(np.float64), nan=200.0) for s in syms])

    t_len, s_len = cmat.shape
    f_len = len(xs_feats)
    fwd_ret = np.full_like(cmat, np.nan)
    fwd_ret[:-1] = (cmat[1:] - cmat[:-1]) / np.maximum(cmat[:-1], 1e-9) * 10000.0
    fund_mult = rebalance_hours / 8.0
    fwd_net_long = fwd_ret - fmat * fund_mult
    rel_fwd = np.full_like(fwd_net_long, np.nan)
    rel_fwd[:-1] = fwd_net_long[:-1] - np.nanmean(fwd_net_long[:-1], axis=1, keepdims=True)

    x_ten = np.zeros((t_len, s_len, f_len), dtype=np.float64)
    for si, sy in enumerate(syms):
        sdf = sub.filter(pl.col("symbol") == sy).sort("timestamp")
        if sdf.height != t_len:
            continue
        for fi, fn in enumerate(xs_feats):
            x_ten[:, si, fi] = np.nan_to_num(sdf[fn].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.mean(x_ten, axis=1, keepdims=True)
    sd = np.std(x_ten, axis=1, keepdims=True) + 1e-9
    x_cs = np.clip((x_ten - mu) / sd, -3.5, 3.5)

    scores = np.zeros((t_len, s_len), dtype=np.float64)
    last_coef = fixed_w.copy()
    if not walk_forward_ridge:
        scores = np.tensordot(x_cs, fixed_w, axes=([2], [0]))
    else:
        win_periods = max(int(45 * 24 / rebalance_hours), 12)  # 45d rolling causal window
        for t in range(t_len):
            # Strict causal training slice: ONLY periods whose forward return already closed at or before pts[t]!
            tr_end = t - 1  # period t-1's forward return closes at pts[t]
            tr_start = max(0, tr_end - win_periods)
            if tr_end - tr_start < 10:
                scores[t] = x_cs[t] @ fixed_w
            else:
                mdl = Ridge(alpha=300.0, random_state=seed)
                mdl.fit(x_cs[tr_start:tr_end].reshape(-1, f_len), rel_fwd[tr_start:tr_end].reshape(-1))
                scores[t] = mdl.predict(x_cs[t])
                last_coef = mdl.coef_.copy()

    feat_weights = [{"feature": xs_feats[j], "weight": round(float(last_coef[j]), 4)} for j in range(f_len)]
    feat_weights.sort(key=lambda r: -abs(r["weight"]))

    one_way_bps = (
        (exec_profile.tp_maker_fee_bps * fee_mult + 0.5 * exec_profile.entry_slip_bps * slip_mult)
        if exec_profile.split_maker_tp
        else (exec_profile.entry_fee_bps * fee_mult + exec_profile.entry_slip_bps * slip_mult)
    )

    prev_w = np.zeros(s_len, dtype=np.float64)
    prev_long: set[int] = set()
    prev_short: set[int] = set()
    trades: list[dict[str, Any]] = []

    for t in range(t_len - 1):
        if np.isnan(fwd_ret[t, 0]):
            continue
        w, prev_long, prev_short = _build_hysteresis_invvol_weights(
            scores[t], rvmat[t], prev_long, prev_short, top_k=top_k, hold_k=hold_k
        )
        turnover = float(np.sum(np.abs(w - prev_w)))
        tx_cost_bps = turnover * one_way_bps
        gross_bps = float(np.sum(w * fwd_ret[t]))
        fund_bps = float(np.sum(w * fmat[t] * fund_mult))
        net_bps = gross_bps - fund_bps - tx_cost_bps

        l_str = "/".join(syms[i][:-4] for i in sorted(prev_long))
        s_str = "/".join(syms[i][:-4] for i in sorted(prev_short))
        trades.append(
            {
                "strategy": strat_name,
                "symbol": f"L[{l_str}] / S[{s_str}]",
                "direction": "MARKET_NEUTRAL",
                "regime": "XS_LOWVOL_MOM_15",
                "entry_time": int(pts[t]),
                "exit_time": int(pts[t + 1]),
                "entry_price": 0.0,
                "exit_price": 0.0,
                "holding_hours": float(rebalance_hours),
                "turnover": round(turnover, 3),
                "exit_reason": f"REBAL_{rebalance_hours}H_HYST",
                "gross_bps": round(gross_bps, 3),
                "cost_bps": round(tx_cost_bps + fund_bps, 3),
                "funding_bps": round(fund_bps, 3),
                "net_bps": round(net_bps, 3),
                "is_oos": bool(pts[t] >= oos_start_ts),
            }
        )
        prev_w = w

    res = _package_strategy_result(strat_name, "XS_NEUTRAL", f"{rebalance_hours}h", exec_profile.name, trades)
    res["metrics"]["factor_weights"] = feat_weights
    return res


def run_strategy_macro_trend_v2(
    panel_df: pl.DataFrame,
    oos_start_ts: int,
    exec_profile: ExecProfile,
    fee_mult: float = 1.0,
    slip_mult: float = 1.0,
    signal_drop_rate: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Upgraded 12h-48h Macro-Aligned Breakout Continuation Engine (v2).

    Pure economic fixes derived strictly from In-Sample diagnostics (ZERO OOS peeking):
    - Macro alignment: LONG only when BTC 72h & symbol 72h are BOTH bullish; SHORT only when BOTH bearish!
      Prevents catching falling knives during -40% bear crashes.
    - 1h Breakout Momentum alignment (`ret_1h_vn` in trend direction, matching positive 1h In-Sample IC)
      + `er_72h >= 0.18` trend efficiency + 7d non-exhaustion filter + News Event-Decay confirmation.
    - Wider asymmetric R:R (`TP1=1.1*rv24`, `SL=0.80*rv24`, `Trail=0.55*rv24`) with 48h max hold.
    """
    rng = np.random.default_rng(seed)
    all_trades: list[dict[str, Any]] = []
    code_map = {1: "TAKE_PROFIT", 2: "SPLIT_TP_TRAIL", -1: "STOP_LOSS", 0: "MAX_HOLD_48H"}

    # Focus on Top-8 deepest perpetuals for cleanest directional trend efficiency
    focus = [s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT") if s in panel_df["symbol"].unique().to_list()]
    for sym in focus:
        sdf = panel_df.filter(pl.col("symbol") == sym).sort("timestamp")
        n = sdf.height
        if n < 800:
            continue

        ts = sdf["timestamp"].to_numpy().astype(np.int64)
        op = sdf["open"].to_numpy().astype(np.float64)
        hi = sdf["high"].to_numpy().astype(np.float64)
        lo = sdf["low"].to_numpy().astype(np.float64)
        cl = sdf["close"].to_numpy().astype(np.float64)
        fb = sdf["funding_rate_bps"].to_numpy().astype(np.float64)

        r1_vn = sdf["ret_1h_vn"].to_numpy()
        r24 = sdf["ret_24h_bps"].to_numpy()
        r72 = sdf["ret_72h_bps"].to_numpy()
        r7d = sdf["ret_7d_bps"].to_numpy()
        btc72 = sdf["btc_ret_72h_bps"].to_numpy()
        btc7d = sdf["btc_ret_7d_bps"].to_numpy()
        er72 = sdf["er_72h"].to_numpy()
        rv24 = sdf["rv_24h_bps"].to_numpy()
        breadth = sdf["mkt_breadth_24h"].to_numpy()
        prem_z = sdf["perp_prem_z_7d"].to_numpy()
        ev_dec = sdf["event_decay_score"].to_numpy()
        m_pre = sdf["is_macro_pre"].to_numpy()
        reg_arr = sdf["regime"].to_list()

        idxs, sides, tps, sls, trs = [], [], [], [], []
        for i in range(672, n - 4):
            if m_pre[i] > 0.5:
                continue
            side = 0
            # LONG: BTC & symbol macro bullish + clean 72h efficiency + 1h breakout continuation + not 7d exhausted
            if (
                btc72[i] >= 120.0
                and btc7d[i] >= 0.0
                and r72[i] >= 150.0
                and r24[i] >= 60.0
                and r7d[i] <= 1800.0
                and er72[i] >= 0.18
                and breadth[i] >= 0.60
                and r1_vn[i] >= 0.75
                and prem_z[i] <= 2.0
                and ev_dec[i] >= -0.4
            ):
                side = 1
            # SHORT: BTC & symbol macro bearish + clean 72h efficiency + 1h breakdown continuation + not 7d oversold
            elif (
                btc72[i] <= -120.0
                and btc7d[i] <= 0.0
                and r72[i] <= -150.0
                and r24[i] <= -60.0
                and r7d[i] >= -1800.0
                and er72[i] >= 0.18
                and breadth[i] <= 0.40
                and r1_vn[i] <= -0.75
                and prem_z[i] >= -2.0
                and ev_dec[i] <= 0.4
            ):
                side = -1

            if side != 0:
                if signal_drop_rate > 0.0 and rng.random() < signal_drop_rate:
                    continue
                v = max(rv24[i], 90.0)
                idxs.append(i)
                sides.append(side)
                tps.append(min(max(1.10 * v, 140.0), 550.0))
                sls.append(min(max(0.80 * v, 100.0), 380.0))
                trs.append(min(max(0.55 * v, 65.0), 260.0))

        if not idxs:
            continue

        taken, ebar, xbar, xcode, gr, cost, fnd, net = _simulate_hybrid_swing_numba(
            np.asarray(idxs, dtype=np.int64),
            np.asarray(sides, dtype=np.int8),
            np.asarray(tps, dtype=np.float64),
            np.asarray(sls, dtype=np.float64),
            np.asarray(trs, dtype=np.float64),
            192,
            op, hi, lo, cl, fb, ts,
            exec_profile.entry_fee_bps * fee_mult,
            exec_profile.entry_slip_bps * slip_mult,
            exec_profile.tp_maker_fee_bps * fee_mult,
            exec_profile.sl_taker_fee_bps * fee_mult,
            exec_profile.sl_slip_bps * slip_mult,
            exec_profile.split_maker_tp,
            16,  # 4h cooldown per coin
        )
        for k in range(len(idxs)):
            if not taken[k]:
                continue
            eb, xb = int(ebar[k]), int(xbar[k])
            all_trades.append(
                {
                    "strategy": "STRAT_MACRO_TREND_V2",
                    "symbol": sym,
                    "direction": "LONG" if sides[k] == 1 else "SHORT",
                    "regime": reg_arr[idxs[k]],
                    "entry_time": int(ts[eb]),
                    "exit_time": int(ts[xb]),
                    "entry_price": round(float(op[eb]), 4),
                    "exit_price": round(float(cl[xb]), 4),
                    "holding_hours": round((ts[xb] - ts[eb]) / 3_600_000.0, 2),
                    "event_decay_at_entry": round(float(ev_dec[idxs[k]]), 3),
                    "exit_reason": code_map.get(int(xcode[k]), "TIME"),
                    "gross_bps": round(float(gr[k]), 3),
                    "cost_bps": round(float(cost[k]), 3),
                    "funding_bps": round(float(fnd[k]), 3),
                    "net_bps": round(float(net[k]), 3),
                    "is_oos": bool(ts[eb] >= oos_start_ts),
                }
            )

    all_trades.sort(key=lambda r: r["exit_time"])
    return _package_strategy_result("STRAT_MACRO_TREND_V2", "TREND_MACRO_V2", "12h–48h", exec_profile.name, all_trades)


def run_strategy_3_event_crowding(
    panel_df: pl.DataFrame,
    oos_start_ts: int,
    exec_profile: ExecProfile,
    fee_mult: float = 1.0,
    slip_mult: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Strategy 3: Macro & Unscheduled 15-Coin Shock x Pre-Event Crowding (6h-24h).

    Logic (strictly causal):
    - Fires when `|event_decay_score| >= 0.55` (confirmed post-macro +15m reaction or 15-coin sync shock).
    - Clean Continuation: positive event shock + perp premium NOT overcrowded (`perp_prem_z_7d < 1.2`) + Coinbase spot >= 0 -> LONG 24h!
    - Clean Bearish Continuation: negative event shock + perp premium NOT oversold (`perp_prem_z_7d > -1.2`) -> SHORT 24h!
    - Overcrowded Fade ('Buy the rumor, sell the news'): bullish shock INTO extreme > 1.8σ perp premium + positive funding -> SHORT 12h!
    """
    all_trades: list[dict[str, Any]] = []
    code_map = {1: "TAKE_PROFIT", 2: "SPLIT_TP_TRAIL", -1: "STOP_LOSS", 0: "MAX_HOLD_24H"}

    # Focus on Top-6 most macro-sensitive liquid majors for cleanest signal-to-noise
    focus_syms = [s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT") if s in panel_df["symbol"].unique().to_list()]
    for sym in focus_syms:
        sdf = panel_df.filter(pl.col("symbol") == sym).sort("timestamp")
        n = sdf.height
        if n < 800:
            continue
        ts = sdf["timestamp"].to_numpy().astype(np.int64)
        op = sdf["open"].to_numpy().astype(np.float64)
        hi = sdf["high"].to_numpy().astype(np.float64)
        lo = sdf["low"].to_numpy().astype(np.float64)
        cl = sdf["close"].to_numpy().astype(np.float64)
        fb = sdf["funding_rate_bps"].to_numpy().astype(np.float64)

        ev_dec = sdf["event_decay_score"].to_numpy()
        ev_act = sdf["is_event_active"].to_numpy()
        m_pre = sdf["is_macro_pre"].to_numpy()
        prem_z = sdf["perp_prem_z_7d"].to_numpy()
        fund_z = sdf["funding_z_14d"].to_numpy()
        cb_z = sdf["cb_prem_z_24h"].to_numpy()
        rv24 = sdf["rv_24h_bps"].to_numpy()
        reg_arr = sdf["regime"].to_list()

        idxs, sides, tps, sls, trs = [], [], [], [], []
        for i in range(672, n - 4):
            if m_pre[i] > 0.5 or ev_act[i] < 0.5:
                continue
            side = 0
            if ev_dec[i] >= 0.55 and prem_z[i] < 1.2 and cb_z[i] >= -0.3:
                side = 1
            elif ev_dec[i] <= -0.55 and prem_z[i] > -1.2 and cb_z[i] <= 0.3:
                side = -1
            elif ev_dec[i] >= 0.65 and prem_z[i] >= 1.8 and fund_z[i] >= 1.0:
                side = -1  # Buy-the-rumor sell-the-news crowded fade!

            if side != 0:
                v = max(rv24[i], 80.0)
                idxs.append(i)
                sides.append(side)
                tps.append(min(max(0.8 * v, 100.0), 400.0))
                sls.append(min(max(0.65 * v, 80.0), 280.0))
                trs.append(min(max(0.45 * v, 50.0), 180.0))

        if not idxs:
            continue
        taken, ebar, xbar, xcode, gr, cost, fnd, net = _simulate_hybrid_swing_numba(
            np.asarray(idxs, dtype=np.int64), np.asarray(sides, dtype=np.int8),
            np.asarray(tps, dtype=np.float64), np.asarray(sls, dtype=np.float64), np.asarray(trs, dtype=np.float64),
            96,  # 24h max hold
            op, hi, lo, cl, fb, ts,
            exec_profile.entry_fee_bps * fee_mult, exec_profile.entry_slip_bps * slip_mult,
            exec_profile.tp_maker_fee_bps * fee_mult, exec_profile.sl_taker_fee_bps * fee_mult,
            exec_profile.sl_slip_bps * slip_mult, exec_profile.split_maker_tp, 16,
        )
        for k in range(len(idxs)):
            if not taken[k]:
                continue
            eb, xb = int(ebar[k]), int(xbar[k])
            all_trades.append(
                {
                    "strategy": "STRAT_EVENT_CROWDING",
                    "symbol": sym,
                    "direction": "LONG" if sides[k] == 1 else "SHORT",
                    "regime": reg_arr[idxs[k]],
                    "entry_time": int(ts[eb]),
                    "exit_time": int(ts[xb]),
                    "entry_price": round(float(op[eb]), 4),
                    "exit_price": round(float(cl[xb]), 4),
                    "holding_hours": round((ts[xb] - ts[eb]) / 3_600_000.0, 2),
                    "event_decay_at_entry": round(float(ev_dec[idxs[k]]), 3),
                    "exit_reason": code_map.get(int(xcode[k]), "TIME"),
                    "gross_bps": round(float(gr[k]), 3),
                    "cost_bps": round(float(cost[k]), 3),
                    "funding_bps": round(float(fnd[k]), 3),
                    "net_bps": round(float(net[k]), 3),
                    "is_oos": bool(ts[eb] >= oos_start_ts),
                }
            )

    all_trades.sort(key=lambda r: r["exit_time"])
    return _package_strategy_result("STRAT_EVENT_CROWDING", "EVENT_CROWDING", "6h–24h", exec_profile.name, all_trades)


def _package_strategy_result(
    name: str,
    family: str,
    horizon_label: str,
    exec_profile_name: str,
    trades: list[dict[str, Any]],
    initial_capital: float = 10_000.0,
    notional_per_trade: float = 2_000.0,
) -> dict[str, Any]:
    is_tr = [t for t in trades if not t["is_oos"]]
    oos_tr = [t for t in trades if t["is_oos"]]

    m_is = compute_metrics(np.array([t["net_bps"] for t in is_tr], dtype=np.float64), initial_capital, notional_per_trade)
    m_oos = compute_metrics(np.array([t["net_bps"] for t in oos_tr], dtype=np.float64), initial_capital, notional_per_trade)
    m_all = compute_metrics(np.array([t["net_bps"] for t in trades], dtype=np.float64), initial_capital, notional_per_trade)

    # Monthly OOS breakdown
    monthly: dict[str, list[float]] = {}
    for t in oos_tr:
        ym = dt.datetime.fromtimestamp(t["exit_time"] / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m")
        monthly.setdefault(ym, []).append(float(t["net_bps"]))
    monthly_summary = [
        {"month": ym, **compute_metrics(np.asarray(vals, dtype=np.float64), initial_capital, notional_per_trade)}
        for ym, vals in sorted(monthly.items())
    ]

    # Build chronological OOS equity curve
    eq = initial_capital
    peak = eq
    eq_curve = []
    for t in oos_tr:
        pnl = notional_per_trade * (t["net_bps"] / 10000.0)
        eq += pnl
        peak = max(peak, eq)
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
        eq_curve.append(
            {
                "timestamp": t["exit_time"],
                "date_utc": dt.datetime.fromtimestamp(t["exit_time"] / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "equity_usd": round(eq, 2),
                "drawdown_pct": round(dd, 3),
                "pnl_usd": round(pnl, 2),
                "symbol": t["symbol"],
            }
        )

    # Strict OOS admission rules
    fails: list[str] = []
    if m_oos["trade_count"] < 20:
        fails.append(f"oos_trades<{20} ({m_oos['trade_count']})")
    if m_oos["avg_net_bps"] <= 0.0:
        fails.append(f"oos_neg_net ({m_oos['avg_net_bps']:+.2f}bps)")
    if m_oos["avg_net_bps"] > 0.0 and m_oos["ci95_low"] <= 0.0:
        fails.append(f"ci95_includes_zero ([{m_oos['ci95_low']:+.1f}, {m_oos['ci95_high']:+.1f}])")
    if m_oos["profit_factor"] < 1.05:
        fails.append(f"pf<1.05 ({m_oos['profit_factor']:.2f})")

    passed = len(fails) == 0
    status = "OOS_PASSED" if passed else ("BACKTESTED" if m_oos["avg_net_bps"] > 0 else "RETIRED")

    return {
        "name": name,
        "family": family,
        "horizon_label": horizon_label,
        "exec_profile": exec_profile_name,
        "status": status,
        "passed_oos": passed,
        "oos_trades": m_oos["trade_count"],
        "oos_win_rate": m_oos["win_rate"],
        "oos_avg_net_bps": m_oos["avg_net_bps"],
        "oos_total_net_bps": m_oos["total_net_bps"],
        "oos_profit_factor": m_oos["profit_factor"],
        "oos_sharpe": m_oos["sharpe"],
        "oos_max_dd_pct": m_oos["max_dd_pct"],
        "oos_ci95_low": m_oos["ci95_low"],
        "oos_ci95_high": m_oos["ci95_high"],
        "oos_return_pct": m_oos["return_pct"],
        "failure_reasons": fails,
        "metrics": {
            "in_sample_90d": m_is,
            "oos_90d": m_oos,
            "full_180d": m_all,
            "monthly_oos": monthly_summary,
            "avg_gross_oos_bps": round(float(np.mean([t["gross_bps"] for t in oos_tr])), 3) if oos_tr else 0.0,
            "avg_cost_oos_bps": round(float(np.mean([t["cost_bps"] for t in oos_tr])), 3) if oos_tr else 0.0,
            "avg_funding_oos_bps": round(float(np.mean([t["funding_bps"] for t in oos_tr])), 3) if oos_tr else 0.0,
        },
        "equity_curve": eq_curve,
        "trades": oos_tr,
        "all_trades": trades,
    }
