from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.trade_engine.timeline import TradeArrays
from src.utils.config import load_config, resolve_path

st.set_page_config(
    page_title="Alpha Miner v2 — Quant Research Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Dark Quant Terminal Styling & Semantic Regime Palette
# ------------------------------------------------------------------
REGIME_COLORS = {
    "UPTREND": "#00C896",
    "DOWNTREND": "#FF4D6A",
    "EVENT_SHOCK": "#FFB020",
    "LOW_VOL_RANGE": "#64748B",
}
REGIME_FILLS = {
    "UPTREND": "rgba(0, 200, 150, 0.14)",
    "DOWNTREND": "rgba(255, 77, 106, 0.14)",
    "EVENT_SHOCK": "rgba(255, 176, 32, 0.24)",
    "LOW_VOL_RANGE": "rgba(100, 116, 139, 0.05)",
}
PLOT_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="#0B0F17",
    plot_bgcolor="#0F1522",
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, monospace", color="#E2E8F0", size=12),
    margin=dict(l=52, r=24, t=68, b=34),
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0, bgcolor="rgba(0,0,0,0)"),
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0B0F17; color: #E2E8F0; }
    div[data-testid="stMetric"] {
        background: #131A26;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 10px 12px;
    }
    div[data-testid="stMetricLabel"] p { font-size: 0.78rem; color: #94A3B8; }
    div[data-testid="stMetricValue"] { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 1.15rem; }
    div[data-testid="stMetricDelta"] { font-size: 0.75rem; }
    .regime-pill {
        display: inline-block; padding: 2px 9px; border-radius: 12px;
        font-size: 12px; font-weight: 600; margin-right: 6px;
        font-family: ui-monospace, monospace;
    }
    .pill-up { background: rgba(0,200,150,0.18); color: #00C896; border: 1px solid #00C896; }
    .pill-dn { background: rgba(255,77,106,0.18); color: #FF4D6A; border: 1px solid #FF4D6A; }
    .pill-ev { background: rgba(255,176,32,0.22); color: #FFB020; border: 1px solid #FFB020; }
    .pill-lv { background: rgba(100,116,139,0.2); color: #94A3B8; border: 1px solid #475569; }
    .pass-badge { background: rgba(0,200,150,0.2); color: #00C896; padding: 2px 8px; border-radius: 4px; font-weight: 700; }
    .vip-badge  { background: rgba(255,176,32,0.2); color: #FFB020; padding: 2px 8px; border-radius: 4px; font-weight: 700; }
    .fail-badge { background: rgba(255,77,106,0.2); color: #FF4D6A; padding: 2px 8px; border-radius: 4px; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_json_cached(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def load_parquet_pd(path: str) -> pd.DataFrame:
    if not path or not Path(path).exists():
        return pd.DataFrame()
    return pl.read_parquet(path).to_pandas()


@st.cache_resource
def load_day_trades_cached(parquet_path: str, symbol: str, date_str: str) -> TradeArrays:
    return TradeArrays.from_parquet(parquet_path, symbol=symbol, date=date_str)


def fmt_utc(ts_ms: int) -> str:
    return dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def add_regime_bands(fig: go.Figure, df_pd: pd.DataFrame, row: int = 1, col: int = 1, max_bands: int = 260) -> None:
    """Draw semi-transparent contiguous vertical background bands for `regime_v2`."""
    if df_pd.empty or "regime_v2" not in df_pd.columns:
        return
    regs = df_pd["regime_v2"].values
    dts = df_pd["dt_utc"].values
    n = len(regs)
    spans = []
    cur_r = regs[0]
    s_i = 0
    for i in range(1, n):
        if regs[i] != cur_r:
            if cur_r != "LOW_VOL_RANGE":
                spans.append((dts[s_i], dts[i], cur_r))
            cur_r = regs[i]
            s_i = i
    if cur_r != "LOW_VOL_RANGE":
        spans.append((dts[s_i], dts[-1], cur_r))

    # Keep longest spans if very dense over 10 days so Plotly stays ultra-responsive
    if len(spans) > max_bands:
        spans.sort(key=lambda x: -(x[1] - x[0]))
        spans = spans[:max_bands]

    for x0, x1, r in spans:
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=REGIME_FILLS.get(r, "rgba(100,116,139,0.08)"),
            line_width=0,
            layer="below",
            row=row,
            col=col,
        )


def resample_tick_slice(trades: TradeArrays, start_ms: int, end_ms: int, bucket_ms: int) -> pd.DataFrame:
    sl = trades.slice_time_range(start_ms, end_ms)
    if sl.n_trades == 0:
        return pd.DataFrame()
    df = pl.DataFrame(
        {
            "bucket": (sl.timestamp // bucket_ms) * bucket_ms,
            "price": sl.price,
            "buy_notional": np.where(sl.is_buy, sl.quote_quantity, 0.0),
            "sell_notional": np.where(sl.is_buy, 0.0, sl.quote_quantity),
            "quote": sl.quote_quantity,
        }
    )
    agg = (
        df.group_by("bucket")
        .agg(
            pl.col("price").last().alias("price"),
            pl.col("buy_notional").sum().alias("buy_notional"),
            pl.col("sell_notional").sum().alias("sell_notional"),
            pl.len().alias("trade_count"),
            pl.col("quote").max().alias("max_trade_notional"),
        )
        .sort("bucket")
        .with_columns((pl.col("buy_notional") - pl.col("sell_notional")).cum_sum().alias("cvd"))
    )
    pdf = agg.to_pandas()
    pdf["dt_utc"] = pd.to_datetime(pdf["bucket"], unit="ms", utc=True)
    return pdf


def render_v2_workbench(bundle: dict[str, Any]) -> None:
    meta = bundle["experiment_meta"]
    ds_df = load_parquet_pd(meta["dataset_parquet"])
    if not ds_df.empty:
        ds_df["dt_utc"] = pd.to_datetime(ds_df["timestamp"], unit="ms", utc=True)

    # Sidebar Navigation & Global Controls
    st.sidebar.markdown("## ⚡ Alpha Miner v2")
    st.sidebar.caption(f"`{meta['symbol']}` · `{meta['date_span']}` ({len(meta['dates'])}天)")

    page = st.sidebar.radio(
        "研究工作台导航",
        [
            "Page 0 · 研究总览大盘",
            "Page 1 · 多源数据与事件日历",
            "Page 2 · 市场状态机与多因子全景",
            "Page 3 · 分状态理论机会热力图",
            "Page 4 · 单笔交易逆向显微镜",
            "Page 5 · 分状态策略发现与失败墓地",
            "Page 6 · 组合回测与10日滚动验证",
        ],
    )

    st.sidebar.markdown("---")
    fee_tier = st.sidebar.radio(
        "费率对照视角 (全站联动)",
        ["基准 Taker (12 bps)", "VIP 低费率 (4 bps)"],
        index=0,
    )
    is_vip = "4 bps" in fee_tier
    contam_ok = bundle["contamination_test"]["passed"]
    st.sidebar.markdown(
        f"**防泄漏审计**: {'🟢 PASS (0 泄漏)' if contam_ok else '🔴 FAIL'}  \n"
        f"**总逐笔数**: `{meta['total_clean_trades']:,}`  \n"
        f"**特征维度**: `{meta['dataset_cols']}` 列  \n"
        f"**状态色标**:  \n"
        f"<span class='regime-pill pill-ev'>EVENT</span>"
        f"<span class='regime-pill pill-up'>UP</span>"
        f"<span class='regime-pill pill-dn'>DOWN</span>"
        f"<span class='regime-pill pill-lv'>RANGE</span>",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Page 0: Executive Research Overview
    # ------------------------------------------------------------------
    if page.startswith("Page 0"):
        st.title("Page 0 · Alpha Miner v2 研究总览大盘")
        reg_disc = bundle["regime_discovery"]
        total_cands = sum(len(reg_disc.get(r, {}).get("strategies", [])) for r in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"))
        pass_key = "passed_4bps_count" if is_vip else "passed_12bps_count"
        total_pass = sum(reg_disc.get(r, {}).get(pass_key, 0) for r in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"))
        bt = bundle["portfolio_backtest_4bps"] if is_vip else bundle["portfolio_backtest_12bps"]
        roll_ov = bundle["multiday_rolling_24h"]["overall_4bps"] if is_vip else bundle["multiday_rolling_24h"]["overall_12bps"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("真实数据规模", f"{len(meta['dates'])} 天", f"{meta['total_clean_trades']/1e6:.1f}M ticks", delta_color="off")
        c2.metric("防泄漏审计", "PASS" if contam_ok else "FAIL", f"{bundle['contamination_test']['features_and_regimes_checked']}维 0泄漏", delta_color="normal" if contam_ok else "inverse")
        c3.metric(f"通过OOS ({'4bp' if is_vip else '12bp'})", f"{total_pass} / {total_cands}", "跨日测试集", delta_color="off")
        c4.metric("测试集均净", f"{bt['avg_net_return_bps']:+.2f} bps", f"n={bt['trade_count']} WR={bt['win_rate']*100:.0f}%", delta_color="off")
        c5.metric("跨日滚动OOS", f"{roll_ov['avg_net_return_bps']:+.2f} bps", f"n={roll_ov['trade_count']} 7日", delta_color="off")

        # 10-day Panorama Price + Regime Bands + Macro Event Markers + OI/Premium strip
        st.subheader("10日全景市场状态染色图（价格 + 4状态色带 + 宏观事件 + OI/溢价）")
        # Downsample lightly (every 4th 30s bar = 2m) for silky 10-day pan/zoom
        pan = ds_df.iloc[::4].copy() if len(ds_df) > 4000 else ds_df.copy()
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.055,
            row_heights=[0.55, 0.23, 0.22],
            subplot_titles=("BTCUSDT 价格与市场状态色带 (橙=事件驱动 · 绿=上涨 · 红=下跌 · 灰=低波休眠)", "5m OI 变化 (%) 与永续溢价 (bps)", "历史资金费率 (bps)"),
        )
        fig.add_trace(go.Scatter(x=pan["dt_utc"], y=pan["close_price"], name="BTCUSDT", line=dict(color="#E2E8F0", width=1.4)), row=1, col=1)
        add_regime_bands(fig, pan, row=1, col=1)

        # Mark scheduled macro events with staggered yshift to avoid label overlap
        for ev_i, ev in enumerate(bundle.get("macro_events", [])):
            ev_dt = pd.to_datetime(ev["timestamp_ms"], unit="ms", utc=True)
            fig.add_vline(x=ev_dt, line_dash="dash", line_color="#FFB020", line_width=1.2, row=1, col=1)
            short_name = ev["name"].replace("US ", "").replace(" Release", "")
            fig.add_annotation(
                x=ev_dt, y=pan["close_price"].max(), text=short_name,
                showarrow=False, yshift=6 if (ev_i % 2 == 0) else -18,
                font=dict(size=10, color="#FFB020"),
                bgcolor="rgba(19,26,38,0.88)", bordercolor="#FFB020", row=1, col=1,
            )

        if "oi_chg_60m_pct" in pan.columns:
            fig.add_trace(go.Bar(x=pan["dt_utc"], y=pan["oi_chg_60m_pct"], name="OI 60m %", marker_color="#38BDF8", opacity=0.6), row=2, col=1)
        if "perp_premium_bps" in pan.columns:
            fig.add_trace(go.Scatter(x=pan["dt_utc"], y=pan["perp_premium_bps"], name="Perp Basis (bps)", line=dict(color="#F59E0B", width=1.2)), row=2, col=1)
        if "funding_rate_bps" in pan.columns:
            fig.add_trace(go.Scatter(x=pan["dt_utc"], y=pan["funding_rate_bps"], name="Funding (bps)", line=dict(color="#A78BFA", width=1.4), fill="tozeroy", fillcolor="rgba(167,139,250,0.12)"), row=3, col=1)

        fig.update_layout(height=680, **PLOT_LAYOUT_BASE)
        st.plotly_chart(fig, width="stretch")

        # 4-Regime Comparison Summary Table
        st.subheader("四大市场状态分布与双费率 (12 bps vs 4 bps) 对照总表")
        rows = []
        for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE"):
            rd = bundle["regime_distribution"].get(reg, {})
            disc = reg_disc.get(reg, {})
            best = disc.get("strategies", [None])[0] if disc.get("strategies") else None
            rows.append(
                {
                    "市场状态": reg,
                    "样本占比": f"{rd.get('pct', 0):.1f}% ({rd.get('count', 0):,})",
                    "中位5m波动(bps)": rd.get("median_vol_5m_bps", 0.0),
                    "12bps通过": f"{disc.get('passed_12bps_count', 0)}/{len(disc.get('strategies', []))}",
                    "4bps通过": f"{disc.get('passed_4bps_count', 0)}/{len(disc.get('strategies', []))}",
                    "验证集最佳策略": best["strategy_name"] if best else "NO_TRADE_GATE (强制空仓)",
                    "测试集均净(12bps)": best["test_metrics"]["avg_net_return_bps"] if best else 0.0,
                    "测试集均净(4bps)": best["test_metrics_vip"]["avg_net_return_bps"] if best else 0.0,
                    "测试集胜率(12bps)": f"{best['test_metrics']['win_rate']*100:.1f}%" if best else "-",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Page 1: Multi-Source Data & Calendar Hub
    # ------------------------------------------------------------------
    elif page.startswith("Page 1"):
        st.title("Page 1 · 多源数据完整性与宏观事件日历中心")
        st.subheader("10日多源历史数据质量矩阵 (Binance Vision 官方源)")
        dm = pd.DataFrame(bundle["data_matrix"])
        if not dm.empty:
            for col in ("trades_ok", "trades_checksum", "metrics_5m_ok", "premium_1m_ok", "eth_1m_ok", "sol_1m_ok"):
                if col in dm.columns:
                    dm[col] = dm[col].map(lambda x: "✅" if x else "❌")
            st.dataframe(dm, width="stretch", hide_index=True)

        st.subheader("事前已知宏观与关键事件日历 (严格零未来泄漏)")
        st.caption("注：仅收录发布时间事前确定的日程事件；未预知的国际突发事件与巨鲸扫单由盘面内生冲击检测器秒级自动捕获。")
        ev_all = pd.DataFrame(bundle.get("all_macro_events", []))
        active_ts = {e["timestamp_ms"] for e in bundle.get("macro_events", [])}
        if not ev_all.empty:
            ev_all["落在当前10日窗口"] = ev_all["timestamp_ms"].isin(active_ts).map(lambda x: "🔥 是" if x else "—")
            st.dataframe(ev_all[["timestamp_utc", "name", "category", "impact", "落在当前10日窗口"]], width="stretch", hide_index=True)

        st.subheader("实测运行性能与内存报告")
        st.dataframe(pd.DataFrame(bundle["performance"]["stages"]), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Page 2: Regime & Multi-Factor Synchronized Monitor
    # ------------------------------------------------------------------
    elif page.startswith("Page 2"):
        st.title("Page 2 · 市场状态机与多因子四联全景监控")
        all_dates = meta["dates"]
        c1, c2 = st.columns([2, 1])
        sel_dates = c1.multiselect("选择观察日期 (可多选连续日期缩放)", all_dates, default=all_dates[-2:])
        if not sel_dates:
            sel_dates = all_dates[-1:]
        sub = ds_df[ds_df["date_utc"].isin(sel_dates)].copy()
        show_bands = c2.checkbox("显示市场状态背景色带", value=True)

        if not sub.empty:
            fig = make_subplots(
                rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                row_heights=[0.34, 0.22, 0.22, 0.22],
                subplot_titles=(
                    "1. BTCUSDT 价格 + 四大市场状态色带 + 宏观事件",
                    "2. 高频订单流 (60s 买卖不平衡 · 买/卖吸收代理)",
                    "3. 合约拥挤度 (15m OI变化% · 永续溢价bps · 大户vs散户背离)",
                    "4. 跨币广度与几何特征 (ETH/SOL均涨跌bps · 15m路径效率ER · 波动率扩张比)",
                ),
            )
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["close_price"], name="BTC Price", line=dict(color="#F8FAFC", width=1.5)), row=1, col=1)
            if show_bands:
                add_regime_bands(fig, sub, row=1, col=1)
            for ev in bundle.get("macro_events", []):
                ev_dt = pd.to_datetime(ev["timestamp_ms"], unit="ms", utc=True)
                if sub["dt_utc"].min() <= ev_dt <= sub["dt_utc"].max():
                    fig.add_vline(x=ev_dt, line_dash="dash", line_color="#FFB020", row=1, col=1)

            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["imbalance_60s"], name="Imbalance 60s", line=dict(color="#38BDF8", width=1.2)), row=2, col=1)
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["buy_absorption_proxy"], name="Buy Abs Proxy", line=dict(color="#FF4D6A", width=1.0)), row=2, col=1)
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=-sub["sell_absorption_proxy"], name="-Sell Abs Proxy", line=dict(color="#00C896", width=1.0)), row=2, col=1)

            fig.add_trace(go.Bar(x=sub["dt_utc"], y=sub["oi_chg_15m_pct"], name="OI 15m %", marker_color="#38BDF8", opacity=0.55), row=3, col=1)
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["perp_premium_bps"], name="Perp Basis (bps)", line=dict(color="#FFB020", width=1.2)), row=3, col=1)
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["top_vs_global_ls_div"], name="Top vs Global L/S", line=dict(color="#C084FC", width=1.2)), row=3, col=1)

            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["alt_avg_ret_5m_bps"], name="ETH/SOL 5m bps", line=dict(color="#34D399", width=1.1)), row=4, col=1)
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["efficiency_ratio_15m"] * 20.0, name="ER 15m (x20)", line=dict(color="#FBBF24", width=1.2)), row=4, col=1)
            fig.add_trace(go.Scatter(x=sub["dt_utc"], y=sub["vol_expansion_1m_60m"] * 5.0, name="Vol Exp (x5)", line=dict(color="#F87171", width=1.1)), row=4, col=1)

            fig.update_layout(height=860, **PLOT_LAYOUT_BASE)
            st.plotly_chart(fig, width="stretch")

        # Transition Probability Heatmap
        st.subheader("四大市场状态一阶转移概率矩阵")
        tm = bundle.get("regime_transitions", {})
        states = ["EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE"]
        z = [[tm.get(a, {}).get(b, 0.0) * 100.0 for b in states] for a in states]
        fig_tm = go.Figure(
            data=go.Heatmap(
                z=z, x=states, y=states, colorscale="Tealgrn",
                text=[[f"{v:.1f}%" for v in row] for row in z], texttemplate="%{text}",
            )
        )
        fig_tm.update_layout(height=360, xaxis_title="下一状态 (t+30s)", yaxis_title="当前状态 (t)", **PLOT_LAYOUT_BASE)
        st.plotly_chart(fig_tm, width="stretch")

    # ------------------------------------------------------------------
    # Page 3: Regime x Horizon Profitability Heatmap & Oracle Explorer
    # ------------------------------------------------------------------
    elif page.startswith("Page 3"):
        st.title("Page 3 · 分状态理论机会热力图 (Regime × 持仓周期 × 成本边界)")
        st.warning("事后上限提示：本页展示历史完整价格路径上的理论波动与 DP 理论上限，仅用于回答「哪些状态和周期有足够空间跑赢手续费」，不可直接作为实时策略。")

        hm_df = pd.DataFrame(bundle["regime_horizon_heatmap"])
        if not hm_df.empty:
            metric_opt = st.selectbox(
                "热力图指标",
                [
                    ("突破 12 bps 基准成本占比 (%)", "pct_clear_12bps"),
                    ("突破 4 bps VIP 成本占比 (%)", "pct_clear_4bps"),
                    ("中位绝对价格波动 (bps)", "median_abs_move_bps"),
                    ("P90 绝对价格波动 (bps)", "p90_abs_move_bps"),
                ],
                index=1 if is_vip else 0,
                format_func=lambda x: x[0],
            )
            val_col = metric_opt[1]
            piv = hm_df.pivot(index="holding_seconds", columns="regime", values=val_col)
            col_order = [c for c in ("EVENT_SHOCK", "UPTREND", "DOWNTREND", "LOW_VOL_RANGE") if c in piv.columns]
            piv = piv[col_order]
            fig_h = go.Figure(
                data=go.Heatmap(
                    z=piv.values,
                    x=piv.columns.tolist(),
                    y=[f"{s}s ({s/60:.1f}m)" if s >= 60 else f"{s}s" for s in piv.index],
                    colorscale="RdYlGn",
                    text=[[f"{v:.1f}" for v in row] for row in piv.values],
                    texttemplate="%{text}",
                )
            )
            fig_h.update_layout(height=440, title=metric_opt[0], **PLOT_LAYOUT_BASE)
            st.plotly_chart(fig_h, width="stretch")
            st.dataframe(hm_df, width="stretch", hide_index=True)

        dp_df = load_parquet_pd(meta.get("oracle_dp_parquet", ""))
        if not dp_df.empty:
            st.subheader("Mode C 10日动态规划理论非重叠交易列表 (事后天花板)")
            c1, c2 = st.columns(2)
            sel_d = c1.multiselect("筛选日期", meta["dates"], default=meta["dates"][-3:])
            sel_s = c2.multiselect("方向", ["LONG", "SHORT"], default=["LONG", "SHORT"])
            view = dp_df[dp_df["date_utc"].isin(sel_d) & dp_df["side"].isin(sel_s)]
            st.write(f"理论非重叠交易数: **{len(view):,}** | 累计理论净收益上限: **{view['net_return_bps'].sum():,.1f} bps**")
            st.dataframe(view.sort_values("net_return_bps", ascending=False).head(150), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Page 4: Side-by-Side Reverse Microscope (Win vs Hard Negative)
    # ------------------------------------------------------------------
    elif page.startswith("Page 4"):
        st.title("Page 4 · 单笔交易逆向显微镜（盈利单 vs 相似反例 左右并排复盘）")
        bt = bundle["portfolio_backtest_4bps"] if is_vip else bundle["portfolio_backtest_12bps"]
        dp_df = load_parquet_pd(meta.get("oracle_dp_parquet", ""))

        c_src, c_gran = st.columns([2, 1])
        src_choice = c_src.radio("交易样本源", ["组合测试集回测交易 (OOS)", "理论最优交易 (DP Oracle)"], horizontal=True)
        gran_lbl = c_gran.selectbox("逐笔聚合粒度", ["100ms", "1秒", "5秒", "30秒", "1分钟"], index=2)
        gran_ms = {"100ms": 100, "1秒": 1000, "5秒": 5000, "30秒": 30_000, "1分钟": 60_000}[gran_lbl]

        if src_choice.startswith("组合") and bt["trades"]:
            t_df = pd.DataFrame(bt["trades"])
            t_df["label_id"] = t_df.apply(lambda r: f"#{r['trade_no']} [{r['regime']}] {r['direction']} {r['net_return_bps']:+.1f}bps ({fmt_utc(int(r['entry_time']))})", axis=1)
            wins = t_df[t_df["net_return_bps"] > 0]
            losses = t_df[t_df["net_return_bps"] <= 0]
        else:
            t_df = dp_df.sort_values("net_return_bps", ascending=False).head(120).copy()
            t_df["regime"] = "ORACLE_DP"
            t_df["label_id"] = t_df.apply(lambda r: f"{r['oracle_trade_id']} {r['side']} {r['net_return_bps']:+.1f}bps ({fmt_utc(int(r['entry_time']))})", axis=1)
            t_df["direction"] = t_df["side"]
            wins = t_df
            # Pull losing examples from dataset_df as Hard Negative counterpart
            loss_ds = ds_df[ds_df["long_net_return_bps"] < -15.0].head(80).copy()
            loss_ds["entry_time"] = loss_ds["entry_time"].astype(np.int64)
            loss_ds["exit_time"] = loss_ds["long_exit_time"].astype(np.int64)
            loss_ds["net_return_bps"] = loss_ds["long_net_return_bps"]
            loss_ds["direction"] = "LONG"
            loss_ds["regime"] = loss_ds["regime_v2"]
            loss_ds["label_id"] = loss_ds.apply(lambda r: f"LOSS [{r['regime']}] {r['net_return_bps']:+.1f}bps ({fmt_utc(int(r['entry_time']))})", axis=1)
            losses = loss_ds

        left_col, right_col = st.columns(2)
        win_sel = left_col.selectbox("🟢 左侧：选择盈利样本", wins["label_id"].tolist() if not wins.empty else ["无盈利样本"])
        loss_sel = right_col.selectbox("🔴 右侧：选择亏损反例 (Hard Negative 对照)", losses["label_id"].tolist() if not losses.empty else ["无亏损样本"])

        def _plot_trade_micro(col_obj, row_dict: dict[str, Any], title_prefix: str):
            t_in = int(row_dict["entry_time"])
            t_out = int(row_dict["exit_time"])
            d_utc = dt.datetime.fromtimestamp(t_in / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
            pq_path = meta["clean_parquets"].get(d_utc)
            if not pq_path or not Path(pq_path).exists():
                col_obj.warning(f"未找到 {d_utc} 的清洗逐笔文件")
                return None
            day_tr = load_day_trades_cached(pq_path, meta["symbol"], d_utc)
            w_df = resample_tick_slice(day_tr, t_in - 600_000, t_out + 180_000, gran_ms)
            if w_df.empty:
                col_obj.warning("该时间窗口无逐笔数据")
                return None
            fig_m = make_subplots(
                rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                subplot_titles=(f"{title_prefix} 价格 (入场前10m→出场后3m)", "主动买/卖金额 ($)", "CVD 累计净买盘"),
            )
            fig_m.add_trace(go.Scatter(x=w_df["dt_utc"], y=w_df["price"], name="Price", line=dict(color="#F8FAFC")), row=1, col=1)
            fig_m.add_trace(go.Bar(x=w_df["dt_utc"], y=w_df["buy_notional"], name="Buy $", marker_color="#00C896"), row=2, col=1)
            fig_m.add_trace(go.Bar(x=w_df["dt_utc"], y=-w_df["sell_notional"], name="-Sell $", marker_color="#FF4D6A"), row=2, col=1)
            fig_m.add_trace(go.Scatter(x=w_df["dt_utc"], y=w_df["cvd"], name="CVD", line=dict(color="#38BDF8")), row=3, col=1)
            for rr in (1, 2, 3):
                fig_m.add_vline(x=pd.to_datetime(t_in, unit="ms", utc=True), line_dash="dash", line_color="#00C896", row=rr, col=1)
                fig_m.add_vline(x=pd.to_datetime(t_out, unit="ms", utc=True), line_dash="dot", line_color="#FF4D6A", row=rr, col=1)
            fig_m.update_layout(height=540, barmode="relative", showlegend=False, **PLOT_LAYOUT_BASE)
            col_obj.plotly_chart(fig_m, width="stretch")
            # Lookup closest causal feature row <= t_in
            idx_f = int(np.searchsorted(ds_df["timestamp"].values, t_in, side="right")) - 1
            return ds_df.iloc[idx_f] if 0 <= idx_f < len(ds_df) else None

        snap_l = None
        snap_r = None
        if not wins.empty and win_sel in wins["label_id"].values:
            snap_l = _plot_trade_micro(left_col, wins[wins["label_id"] == win_sel].iloc[0].to_dict(), "🟢 盈利单")
        if not losses.empty and loss_sel in losses["label_id"].values:
            snap_r = _plot_trade_micro(right_col, losses[losses["label_id"] == loss_sel].iloc[0].to_dict(), "🔴 亏损反例")

        # Factor difference comparison bar chart
        if snap_l is not None and snap_r is not None:
            st.subheader("入场瞬间核心多因子对照（盈利单 vs 亏损反例）")
            compare_feats = [
                "imbalance_60s", "cvd_price_divergence_60s", "buy_absorption_proxy", "sell_absorption_proxy",
                "oi_chg_15m_pct", "perp_premium_zscore_4h", "top_vs_global_ls_div",
                "alt_taker_buy_imbalance_5m", "efficiency_ratio_15m", "vol_expansion_1m_60m",
            ]
            cmp_rows = []
            for cf in compare_feats:
                if cf in snap_l and cf in snap_r:
                    cmp_rows.append({"因子": cf, "盈利单": round(float(snap_l[cf]), 4), "亏损反例": round(float(snap_r[cf]), 4)})
            cmp_df = pd.DataFrame(cmp_rows)
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(y=cmp_df["因子"], x=cmp_df["盈利单"], name="🟢 盈利单", orientation="h", marker_color="#00C896"))
            fig_cmp.add_trace(go.Bar(y=cmp_df["因子"], x=cmp_df["亏损反例"], name="🔴 亏损反例", orientation="h", marker_color="#FF4D6A"))
            fig_cmp.update_layout(height=360, barmode="group", **PLOT_LAYOUT_BASE)
            st.plotly_chart(fig_cmp, width="stretch")

        # Hard negative Cohen's d separators per regime
        st.subheader("各状态全量相似反例 (Hard Negatives) 最强区分因子")
        hn_tabs = st.tabs(["EVENT_SHOCK", "UPTREND", "DOWNTREND"])
        for tb, reg in zip(hn_tabs, ("EVENT_SHOCK", "UPTREND", "DOWNTREND")):
            with tb:
                seps = bundle.get("hard_negatives", {}).get(reg, {}).get("top_feature_separators", [])
                st.dataframe(pd.DataFrame(seps[:15]), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Page 5: Per-Regime Alpha Discovery & Failed Strategy Graveyard
    # ------------------------------------------------------------------
    elif page.startswith("Page 5"):
        st.title("Page 5 · 分状态策略发现、10日 IC 稳定性与失败墓地")
        tabs = st.tabs(["⚡ EVENT_SHOCK", "🟢 UPTREND", "🔴 DOWNTREND", "📊 全状态汇总"])

        for tb, reg in zip(tabs[:3], ("EVENT_SHOCK", "UPTREND", "DOWNTREND")):
            with tb:
                disc = bundle["regime_discovery"].get(reg, {})
                st.caption(f"样本切分: Train={disc.get('train_rows', 0):,} · Val={disc.get('val_rows', 0):,} · Test={disc.get('test_rows', 0):,}")

                # Daily IC Stability
                c_ic1, c_ic2 = st.columns(2)
                for col_box, title_ic, ic_list in ((c_ic1, "做多方向 Top 单因子 (含10日逐日IC)", disc.get("ic_long", [])), (c_ic2, "做空方向 Top 单因子 (含10日逐日IC)", disc.get("ic_short", []))):
                    col_box.markdown(f"**{title_ic}**")
                    if ic_list:
                        ic_df = pd.DataFrame([{k: v for k, v in r.items() if k != "daily_ics"} for r in ic_list])
                        col_box.dataframe(ic_df, width="stretch", hide_index=True)
                        # Plot top factor's daily IC stability
                        top_f = ic_list[0]
                        d_ics = top_f.get("daily_ics", {})
                        xs = list(d_ics.keys())
                        ys = [d_ics[x] if d_ics[x] is not None else 0.0 for x in xs]
                        fig_ic = go.Figure(go.Bar(x=xs, y=ys, marker_color=["#00C896" if v >= 0 else "#FF4D6A" for v in ys]))
                        fig_ic.update_layout(height=220, title=f"Top因子 `{top_f['factor']}` 逐日 IC 稳定性", **PLOT_LAYOUT_BASE)
                        col_box.plotly_chart(fig_ic, width="stretch")

                # Candidate strategies with Train/Val/Test + 95% CI + Failure Graveyard
                st.subheader(f"{reg} 全部候选规则表现（含淘汰失败策略）")
                strats = disc.get("strategies", [])
                if strats:
                    m_key_tr = "train_metrics_vip" if is_vip else "train_metrics"
                    m_key_va = "val_metrics_vip" if is_vip else "val_metrics"
                    m_key_te = "test_metrics_vip" if is_vip else "test_metrics"
                    pass_k = "passed_oos_vip" if is_vip else "passed_oos"
                    fail_k = "failure_reasons_vip" if is_vip else "failure_reasons"

                    rows = []
                    names, tr_v, va_v, te_v, ci_err_hi, ci_err_lo = [], [], [], [], [], []
                    for s in strats:
                        trm, vam, tem = s[m_key_tr], s[m_key_va], s[m_key_te]
                        cond_str = " AND ".join(f"{c['feature']} {c['op']} {c['threshold']:.4g}" for c in s["entry_conditions"])
                        rows.append(
                            {
                                "策略": f"{s['strategy_id']} ({s['strategy_name']})",
                                "方向": s["direction"],
                                "结论": "✅ PASS" if s[pass_k] else "❌ FAIL",
                                "Train(bps)": f"{trm['avg_net_return_bps']:+.2f} (n={trm['trade_count']})",
                                "Val(bps)": f"{vam['avg_net_return_bps']:+.2f} (n={vam['trade_count']})",
                                "Test(bps)": f"{tem['avg_net_return_bps']:+.2f} (n={tem['trade_count']}, WR={tem['win_rate']*100:.0f}%)",
                                "Test毛收益": f"{s['test_metrics_gross']['avg_net_return_bps']:+.2f}",
                                "95% CI": f"[{tem['ci95_low_bps']:+.1f}, {tem['ci95_high_bps']:+.1f}]",
                                "规则逻辑": cond_str,
                                "失败/通过原因": "; ".join(s[fail_k]) if s[fail_k] else "Passed all checks",
                            }
                        )
                        names.append(s["strategy_id"])
                        tr_v.append(trm["avg_net_return_bps"])
                        va_v.append(vam["avg_net_return_bps"])
                        te_v.append(tem["avg_net_return_bps"])
                        ci_err_hi.append(max(tem["ci95_high_bps"] - tem["avg_net_return_bps"], 0.0))
                        ci_err_lo.append(max(tem["avg_net_return_bps"] - tem["ci95_low_bps"], 0.0))

                    fig_s = go.Figure()
                    fig_s.add_trace(go.Bar(x=names, y=tr_v, name="Train", marker_color="#64748B"))
                    fig_s.add_trace(go.Bar(x=names, y=va_v, name="Val", marker_color="#38BDF8"))
                    fig_s.add_trace(
                        go.Bar(
                            x=names, y=te_v, name="Test (95% CI)", marker_color="#FFB020",
                            error_y=dict(type="data", symmetric=False, array=ci_err_hi, arrayminus=ci_err_lo),
                        )
                    )
                    fig_s.add_hline(y=0, line_color="#E2E8F0", line_dash="dash")
                    fig_s.update_layout(height=340, barmode="group", yaxis_title="均净收益 (bps)", **PLOT_LAYOUT_BASE)
                    st.plotly_chart(fig_s, width="stretch")
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

                with st.expander("HistGBDT 非线性基准表现"):
                    st.json(disc.get("gbdt_benchmark", {}))

        with tabs[3]:
            all_rows = []
            for reg in ("EVENT_SHOCK", "UPTREND", "DOWNTREND"):
                for s in bundle["regime_discovery"].get(reg, {}).get("strategies", []):
                    all_rows.append(
                        {
                            "状态": reg,
                            "策略": s["strategy_name"],
                            "方向": s["direction"],
                            "12bps OOS": "✅" if s["passed_oos"] else "❌",
                            "4bps OOS": "✅" if s["passed_oos_vip"] else "❌",
                            "Test 12bps": s["test_metrics"]["avg_net_return_bps"],
                            "Test 4bps": s["test_metrics_vip"]["avg_net_return_bps"],
                            "Test Gross": s["test_metrics_gross"]["avg_net_return_bps"],
                            "Test n": s["test_metrics"]["trade_count"],
                        }
                    )
            st.dataframe(pd.DataFrame(all_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Page 6: Portfolio Backtest, Regime Attribution, Stress & 10-Day Rolling
    # ------------------------------------------------------------------
    elif page.startswith("Page 6"):
        st.title("Page 6 · 多状态组合回测、PnL 归因、压力测试与 10 日滚动验证")
        bt12 = bundle["portfolio_backtest_12bps"]
        bt4 = bundle["portfolio_backtest_4bps"]
        bt = bt4 if is_vip else bt12

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("测试集总成交", f"{bt['trade_count']} 笔")
        m2.metric("胜率", f"{bt['win_rate']*100:.1f}%")
        m3.metric("均净收益", f"{bt['avg_net_return_bps']:+.2f} bps")
        m4.metric("净盈亏 ($)", f"${bt['total_pnl_usd']:+.2f}", f"{bt['return_pct']:+.2f}%")
        m5.metric("最大回撤", f"{bt['max_drawdown_pct']:.2f}%")

        # Dual-Fee Equity Curve Overlay + Drawdown
        st.subheader("双费率净值曲线同屏对比（基准 12 bps vs VIP 4 bps）")
        eq12 = pd.DataFrame(bt12.get("equity_curve", []))
        eq4 = pd.DataFrame(bt4.get("equity_curve", []))
        fig_eq = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32], subplot_titles=("账户净值 ($)", "水下回撤 (%)"))
        if not eq12.empty:
            eq12["dt"] = pd.to_datetime(eq12["timestamp"], unit="ms", utc=True)
            fig_eq.add_trace(go.Scatter(x=eq12["dt"], y=eq12["equity_usd"], name="基准 12 bps", line=dict(color="#FF4D6A", width=2)), row=1, col=1)
            fig_eq.add_trace(go.Scatter(x=eq12["dt"], y=-eq12["drawdown_pct"], name="DD 12bps", fill="tozeroy", line=dict(color="#FF4D6A")), row=2, col=1)
        if not eq4.empty:
            eq4["dt"] = pd.to_datetime(eq4["timestamp"], unit="ms", utc=True)
            fig_eq.add_trace(go.Scatter(x=eq4["dt"], y=eq4["equity_usd"], name="VIP 4 bps", line=dict(color="#00C896", width=2)), row=1, col=1)
            fig_eq.add_trace(go.Scatter(x=eq4["dt"], y=-eq4["drawdown_pct"], name="DD 4bps", line=dict(color="#00C896", dash="dot")), row=2, col=1)
        fig_eq.update_layout(height=480, **PLOT_LAYOUT_BASE)
        st.plotly_chart(fig_eq, width="stretch")

        # Regime PnL Attribution + 10-Day Rolling 24h Waterfall side-by-side
        c_attr, c_roll = st.columns(2)
        with c_attr:
            st.subheader(f"按市场状态 PnL 归因 ({'4bps' if is_vip else '12bps'})")
            attr = bt.get("regime_attribution", {})
            regs = list(attr.keys())
            pnls = [attr[r]["total_pnl_usd"] for r in regs]
            fig_a = go.Figure(go.Bar(x=regs, y=pnls, marker_color=[REGIME_COLORS.get(r, "#94A3B8") for r in regs], text=[f"${v:+.2f} (n={attr[r]['trade_count']})" for r, v in zip(regs, pnls)], textposition="outside"))
            fig_a.add_hline(y=0, line_color="#E2E8F0", line_dash="dash")
            fig_a.update_layout(height=340, yaxis_title="净盈亏 ($)", **PLOT_LAYOUT_BASE)
            st.plotly_chart(fig_a, width="stretch")

        with c_roll:
            st.subheader("10日跨日 24h 滚动前向 OOS 瀑布图")
            folds = pd.DataFrame(bundle["multiday_rolling_24h"].get("folds", []))
            if not folds.empty:
                col_tot = "oos_total_net_4bps" if is_vip else "oos_total_net_12bps"
                fig_r = go.Figure(
                    go.Bar(
                        x=folds["forward_date"], y=folds[col_tot],
                        marker_color=["#00C896" if v > 0 else ("#FF4D6A" if v < 0 else "#64748B") for v in folds[col_tot]],
                        text=[f"{v:+.1f}" for v in folds[col_tot]], textposition="outside",
                    )
                )
                fig_r.add_hline(y=0, line_color="#E2E8F0", line_dash="dash")
                fig_r.update_layout(height=340, yaxis_title="当日累计 OOS 净收益 (bps)", **PLOT_LAYOUT_BASE)
                st.plotly_chart(fig_r, width="stretch")

        if not folds.empty:
            st.dataframe(folds, width="stretch", hide_index=True)

        st.subheader("14 项交易成本、延迟与丢单压力测试")
        st.dataframe(pd.DataFrame(bundle.get("stress_tests", [])), width="stretch", hide_index=True)

        st.subheader("测试集逐笔成交明细")
        if bt["trades"]:
            st.dataframe(pd.DataFrame(bt["trades"]), width="stretch", hide_index=True)


def render_v3_workbench(bundle: dict[str, Any]) -> None:
    meta = bundle["experiment_meta"]
    engs = bundle["engines"]
    port = bundle["portfolio_30d_oos"]
    wf = bundle["weekly_walk_forward"]
    contam = bundle["contamination_test"]

    st.sidebar.markdown("## 🚀 Alpha Miner v3 Pro")
    st.sidebar.caption(f"`{' · '.join(meta['symbols'])}`  \n`{meta['date_span']}` (90天)")
    page = st.sidebar.radio(
        "v3 研究工作台导航",
        [
            "V3-0 · 90日四币三引擎总览",
            "V3-1 · 三大引擎与 Meta-Labeling 诊断",
            "V3-2 · 30日跨月OOS净值与Maker/Taker对照",
            "V3-3 · 跨季度逐周滚动与逐笔明细",
        ],
    )
    st.sidebar.markdown("---")
    prof_label = st.sidebar.radio(
        "执行成本模型 (全站联动)",
        [
            "保守穿透 Maker (5 bps)",
            "VIP 保守穿透 Maker (2 bps)",
            "市价 Taker (12 bps)",
        ],
        index=0,
    )
    prof_key = {
        "保守穿透 Maker (5 bps)": "maker_penetrate_5bps",
        "VIP 保守穿透 Maker (2 bps)": "vip_maker_2bps",
        "市价 Taker (12 bps)": "taker_12bps",
    }[prof_label]
    st.sidebar.markdown(
        f"**多币防泄漏审计**: {'🟢 PASS (0 泄漏)' if contam['passed'] else '🔴 FAIL'}  \n"
        f"**样本切分**: 45d训练 / 15d验证 / **30d跨月测试**  \n"
        f"**多源面板**: `{meta['panel_rows']:,}` 行 × `{meta['panel_cols']}` 列  \n"
        f"**Coinbase现货**: `{'已接入' if meta.get('coinbase_available') else 'Binance Spot基差'}`"
    )

    p_cur = port[prof_key]
    all_c = p_cur["all_engines_combined"]
    vg_c = p_cur["val_gated_portfolio"]

    if page.startswith("V3-0"):
        st.title("Alpha Miner v3 · 90日 × 4主流币 × 三引擎研究总览")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("研究跨度", "90 天 × 4 币", f"{meta['panel_rows']/1e3:.0f}K 1m bars", delta_color="off")
        c2.metric("多币防泄漏", "PASS" if contam["passed"] else "FAIL", f"{contam['symbols_checked']}币×{contam['features_checked_per_symbol']}维", delta_color="normal")
        c3.metric("30d OOS (全引擎)", f"{all_c['avg_net_return_bps']:+.2f} bps", f"n={all_c['trade_count']} WR={all_c['win_rate']*100:.0f}%", delta_color="off")
        c4.metric("30d 累计盈亏", f"${all_c['total_pnl_usd']:+.2f}", f"PF={all_c['profit_factor']:.2f} DD={all_c['max_drawdown_pct']:.2f}%", delta_color="off")
        c5.metric("验证集门控组合", f"${vg_c['total_pnl_usd']:+.2f}", f"n={vg_c['trade_count']} 均={vg_c['avg_net_return_bps']:+.2f}bp", delta_color="off")

        # 90-day Normalized 4-Symbol Price Trajectory + Split Boundaries + Macro Events
        st.subheader("90日四币相对走势与严格时间切分（45d 训练 | 15d 验证 | 30d 跨月 OOS）")
        h_df = load_parquet_pd(meta.get("hourly_parquet", ""))
        if not h_df.empty:
            h_df["dt_utc"] = pd.to_datetime(h_df["hour_ts"], unit="ms", utc=True)
            fig = go.Figure()
            sym_colors = {"BTCUSDT": "#F8FAFC", "ETHUSDT": "#38BDF8", "SOLUSDT": "#A78BFA", "BNBUSDT": "#FFB020"}
            for sy in meta["symbols"]:
                sdf = h_df[h_df["symbol"] == sy].sort_values("dt_utc")
                if sdf.empty:
                    continue
                base_p = float(sdf["close"].iloc[0])
                fig.add_trace(
                    go.Scatter(
                        x=sdf["dt_utc"],
                        y=(sdf["close"] / base_p - 1.0) * 100.0,
                        name=sy,
                        line=dict(color=sym_colors.get(sy, "#94A3B8"), width=1.6),
                    )
                )
            val_dt = pd.to_datetime(meta["val_start_ts"], unit="ms", utc=True)
            te_dt = pd.to_datetime(meta["test_start_ts"], unit="ms", utc=True)
            fig.add_vline(x=val_dt, line_dash="dash", line_color="#38BDF8")
            fig.add_vline(x=te_dt, line_dash="dash", line_color="#00C896")
            fig.add_vrect(x0=te_dt, x1=h_df["dt_utc"].max(), fillcolor="rgba(0,200,150,0.08)", line_width=0)
            fig.update_layout(height=420, yaxis_title="相对90日前涨跌幅 (%)", **PLOT_LAYOUT_BASE)
            st.plotly_chart(fig, width="stretch")

        # Scoreboard across 3 Engines x 3 Execution Models
        st.subheader("三大引擎 × 三种执行模型 30日跨月 OOS 全景对照")
        rows = []
        for en in ("ENGINE_A_FADE", "ENGINE_B_TREND", "ENGINE_C_PAIR"):
            er = engs.get(en, {})
            if er.get("status") != "ok":
                continue
            for pk, plbl in (("taker_12bps", "Taker 12bp"), ("maker_penetrate_5bps", "Maker穿透 5bp"), ("vip_maker_2bps", "VIP Maker 2bp")):
                pr = er["profiles"][pk]
                te = pr["test_meta_filtered"]
                va = pr["val"]
                verdict = "✅ PASS (CI>0)" if pr["passed_oos"] else ("🟡 正均值" if pr["positive_oos_mean"] else "❌ FAIL")
                rows.append(
                    {
                        "引擎": en,
                        "执行模型": plbl,
                        "OOS结论": verdict,
                        "Val均净(bps)": va["avg_net_return_bps"],
                        "Test笔数": te["trade_count"],
                        "Test胜率": f"{te['win_rate']*100:.1f}%",
                        "Test毛收益": te.get("avg_gross_bps", 0.0),
                        "Test均净(bps)": te["avg_net_return_bps"],
                        "Profit Factor": te["profit_factor"],
                        "95% CI (bps)": f"[{te['ci95_low_bps']:+.2f}, {te['ci95_high_bps']:+.2f}]",
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    elif page.startswith("V3-1"):
        st.title("三大引擎逻辑、Meta-Labeling 过滤效果与因子权重")
        tabs = st.tabs(["⚡ 引擎A · 过热/强平反打", "📈 引擎B · 2h-12h趋势回踩", "⚖️ 引擎C · 四币强弱对冲"])
        for tb, en in zip(tabs, ("ENGINE_A_FADE", "ENGINE_B_TREND", "ENGINE_C_PAIR")):
            with tb:
                er = engs.get(en, {})
                if er.get("status") != "ok":
                    st.warning(f"状态: {er.get('status')}")
                    continue
                pr = er["profiles"][prof_key]
                te = pr["test_meta_filtered"]
                raw = pr.get("test_primary_unfiltered")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("30d OOS 笔数", te["trade_count"], f"Maker成交率 {te.get('maker_fill_rate', 1.0)*100:.0f}%", delta_color="off")
                m2.metric("Meta过滤后均净", f"{te['avg_net_return_bps']:+.2f} bps", f"毛利 {te.get('avg_gross_bps', 0):+.2f} bps", delta_color="off")
                m3.metric("胜率 / PF", f"{te['win_rate']*100:.1f}%", f"PF = {te['profit_factor']:.2f}", delta_color="off")
                if raw:
                    lift = te["avg_net_return_bps"] - raw["avg_net_return_bps"]
                    m4.metric("Meta过滤提升", f"{lift:+.2f} bps", f"未过滤 {raw['avg_net_return_bps']:+.2f} (n={raw['trade_count']})", delta_color="normal" if lift >= 0 else "inverse")
                else:
                    m4.metric("Conviction 分位", f"Q{int(er.get('selected_spread_quantile', 0)*100)}", f"Spread >= {er.get('spread_threshold', 0):.2f}", delta_color="off")

                # Top features bar chart
                feats = er.get("top_meta_features", [])
                if feats:
                    fdf = pd.DataFrame(feats)
                    val_c = "coef" if "coef" in fdf.columns else "weight"
                    fig_f = go.Figure(
                        go.Bar(
                            y=fdf["feature"],
                            x=fdf[val_c],
                            orientation="h",
                            marker_color=["#00C896" if v >= 0 else "#FF4D6A" for v in fdf[val_c]],
                        )
                    )
                    fig_f.update_layout(height=360, title=f"{en} 核心因子系数 (仅训练集拟合)", **PLOT_LAYOUT_BASE)
                    st.plotly_chart(fig_f, width="stretch")

    elif page.startswith("V3-2"):
        st.title("30日跨月独立 OOS 净值曲线（Maker 穿透 vs Taker 同屏对比）")
        fig_eq = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32], subplot_titles=("30天跨月测试集账户净值 ($)", "水下回撤 (%)"))
        style_map = {
            "taker_12bps": ("市价 Taker 12bp", "#FF4D6A", "solid"),
            "maker_penetrate_5bps": ("保守穿透 Maker 5bp", "#FFB020", "solid"),
            "vip_maker_2bps": ("VIP Maker 2bp", "#00C896", "solid"),
        }
        for pk, (lbl, col, dash) in style_map.items():
            ec = pd.DataFrame(port[pk]["all_engines_combined"]["equity_curve"])
            if not ec.empty:
                ec["dt"] = pd.to_datetime(ec["timestamp"], unit="ms", utc=True)
                fig_eq.add_trace(go.Scatter(x=ec["dt"], y=ec["equity_usd"], name=lbl, line=dict(color=col, width=2, dash=dash)), row=1, col=1)
                fig_eq.add_trace(go.Scatter(x=ec["dt"], y=-ec["drawdown_pct"], name=f"DD {lbl}", line=dict(color=col, width=1.2)), row=2, col=1)
        fig_eq.update_layout(height=520, **PLOT_LAYOUT_BASE)
        st.plotly_chart(fig_eq, width="stretch")

        st.subheader(f"按引擎 PnL 归因 ({prof_label})")
        attr = p_cur["engine_attribution"]
        a_rows = [{"引擎": k, **v} for k, v in attr.items()]
        st.dataframe(pd.DataFrame(a_rows), width="stretch", hide_index=True)

    elif page.startswith("V3-3"):
        st.title("跨季度逐周滚动 Walk-Forward OOS 与 30 日逐笔明细")
        folds = pd.DataFrame(wf.get("folds", []))
        if not folds.empty:
            col_tot = f"tot_{prof_key}"
            fig_w = go.Figure(
                go.Bar(
                    x=folds["oos_week"],
                    y=folds[col_tot],
                    marker_color=["#00C896" if v > 0 else "#FF4D6A" for v in folds[col_tot]],
                    text=[f"{v:+.1f}bp" for v in folds[col_tot]],
                    textposition="outside",
                )
            )
            fig_w.add_hline(y=0, line_color="#E2E8F0", line_dash="dash")
            fig_w.update_layout(height=360, title=f"逐周 Walk-Forward OOS 累计净收益 ({prof_label})", yaxis_title="周净收益 (bps)", **PLOT_LAYOUT_BASE)
            st.plotly_chart(fig_w, width="stretch")
            st.dataframe(folds, width="stretch", hide_index=True)

        st.subheader(f"30天跨月 OOS 完整交易记录 ({prof_label})")
        tr_df = pd.DataFrame(all_c.get("trades", []))
        if not tr_df.empty:
            tr_df["entry_utc"] = pd.to_datetime(tr_df["fill_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M")
            tr_df["exit_utc"] = pd.to_datetime(tr_df["exit_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M")
            st.dataframe(
                tr_df[["engine", "symbol", "direction", "entry_utc", "exit_utc", "meta_prob", "size_mult", "exit_reason", "gross_return_bps", "net_return_bps", "weighted_net_bps"]],
                width="stretch",
                hide_index=True,
            )


def main():
    cfg = load_config()
    exp_dir = resolve_path(cfg, cfg["data"]["experiments_dir"])
    v3_file = exp_dir / "latest_v3_experiment.json"
    v2_file = exp_dir / "latest_v2_experiment.json"
    v1_file = exp_dir / "latest_experiment.json"

    avail_modes = []
    if v3_file.exists():
        avail_modes.append("🚀 v3 · 90日×4币×三引擎 (Meta + Maker)")
    if v2_file.exists():
        avail_modes.append("⚡ v2 · 10日1.175亿笔逐笔显微镜")

    if avail_modes:
        mode = st.sidebar.selectbox("研究引擎版本切换", avail_modes, index=0)
        if mode.startswith("🚀"):
            b3 = load_json_cached(str(v3_file))
            if b3:
                render_v3_workbench(b3)
                return
        if mode.startswith("⚡"):
            b2 = load_json_cached(str(v2_file))
            if b2:
                render_v2_workbench(b2)
                return

    st.title("Alpha Miner 研究工作台")
    if v1_file.exists():
        st.info("当前仅检测到 v1 单日实验结果；运行 `python run_v3.py` 或 `python run_v2.py` 即可启用多日工作台。")
        st.json(load_json_cached(str(v1_file)).get("experiment_meta", {}))
    else:
        st.warning("尚未检测到实验结果，请先运行研究流水线。")


if __name__ == "__main__":
    main()
