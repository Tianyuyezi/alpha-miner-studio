# 6. Alpha Miner v2 — 10日多源多因子 × 四市场状态分层研究报告

> **实验周期**: `2026-12-04` → `2026-12-13`（共 **10 天**，**117,549,642** 笔真实逐笔成交）
> **多源数据**: BTCUSDT 逐笔成交 + 5m OI/大户多空比 + 1m 永续溢价 + 资金费率 + ETH/SOL 1m 广度 + 事前宏观日历（覆盖 NFP/CPI/PPI）
> **防泄漏审计**: Multi-Source Future Contamination Audit = **`PASSED=True`**（检查 551 维特征与状态标签，泄漏数=`0`）
> **总计通过严格 OOS 策略**: **12 bps 基准档 `0 / 22`** | **4 bps VIP 档 `0 / 22`**

## 6.1 四大市场状态分布与分状态核心表现

| 市场状态 | 样本数 (占比) | 中位5m波动 | 12bps通过 | 4bps通过 | 验证集第一策略测试集表现 (bps) |
| --- | --- | --- | --- | --- | --- |
| EVENT_SHOCK | 789 (2.7%) | 28.53 bps | 0 / 8 | 0 / 8 | event_impulse_short_breakdown (SHORT): 12bps=-14.55 | 4bps=-6.49 |
| UPTREND | 2,387 (8.3%) | 19.85 bps | 0 / 7 | 0 / 7 | uptrend_tree_short_1 (SHORT): 12bps=-8.48 | 4bps=-0.60 |
| DOWNTREND | 2,437 (8.5%) | 20.34 bps | 0 / 7 | 0 / 7 | downtrend_oi_build_continuation_short (SHORT): 12bps=-20.80 | 4bps=-12.90 |
| LOW_VOL_RANGE | 23,147 (80.5%) | 16.45 bps | 0 / 0 | 0 / 0 | NO_TRADE_GATE |


## 6.2 状态 × 持仓周期 × 成本档位 盈利空间热力矩阵

| 市场状态 | 持仓周期 | 样本数 | 中位绝对波动(bps) | P90波动(bps) | 突破4bps占比 | 突破12bps占比 |
| --- | --- | --- | --- | --- | --- | --- |
| EVENT_SHOCK | 60s | 789 | 10.39 | 41.60 | 76.0% | 44.0% |
| EVENT_SHOCK | 180s | 789 | 16.95 | 62.36 | 85.5% | 60.8% |
| EVENT_SHOCK | 300s | 789 | 21.00 | 77.62 | 89.3% | 70.2% |
| EVENT_SHOCK | 900s | 789 | 27.67 | 113.47 | 91.1% | 76.9% |
| EVENT_SHOCK | 1800s | 789 | 41.57 | 135.52 | 95.2% | 82.5% |
| UPTREND | 60s | 2,387 | 6.58 | 23.35 | 66.7% | 28.0% |
| UPTREND | 180s | 2,387 | 11.33 | 39.23 | 80.3% | 47.8% |
| UPTREND | 300s | 2,387 | 14.38 | 48.04 | 83.2% | 55.5% |
| UPTREND | 900s | 2,387 | 22.95 | 77.22 | 89.6% | 70.5% |
| UPTREND | 1800s | 2,387 | 28.13 | 99.15 | 91.6% | 75.8% |
| DOWNTREND | 60s | 2,437 | 6.45 | 22.94 | 66.0% | 27.0% |
| DOWNTREND | 180s | 2,437 | 10.74 | 38.14 | 78.7% | 45.8% |
| DOWNTREND | 300s | 2,436 | 14.01 | 46.58 | 84.0% | 55.4% |
| DOWNTREND | 900s | 2,421 | 25.45 | 74.18 | 90.8% | 73.5% |
| DOWNTREND | 1800s | 2,421 | 34.42 | 104.31 | 92.8% | 79.8% |
| LOW_VOL_RANGE | 60s | 23,145 | 5.33 | 19.29 | 60.1% | 21.6% |
| LOW_VOL_RANGE | 180s | 23,141 | 9.71 | 33.79 | 76.2% | 42.4% |
| LOW_VOL_RANGE | 300s | 23,138 | 12.28 | 43.58 | 80.8% | 50.8% |
| LOW_VOL_RANGE | 900s | 23,133 | 21.06 | 75.48 | 88.5% | 67.1% |
| LOW_VOL_RANGE | 1800s | 23,103 | 28.88 | 112.90 | 91.9% | 75.9% |


## 6.3 全部分状态候选策略明细（包含全部失败策略与双费率对照）

| 策略 | 状态 | 方向 | 结论 | 训练集12bps | 验证集12bps | 测试集12bps | 测试集4bps | 淘汰/通过说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EVE_02 (event_impulse_short_breakdown) | EVENT_SHOCK | SHORT | FAIL | +11.14 (n=25) | -9.83 (n=10) | -14.55 (n=15, WR=13%) | -6.49 (WR=27%) | val_neg (-9.8bps); test_neg (-14.5bps) |
| EVE_05 (event_shock_tree_long_1) | EVENT_SHOCK | LONG | FAIL | -9.29 (n=41) | -13.88 (n=29) | -17.84 (n=14, WR=14%) | -9.96 (WR=29%) | train_neg (-9.3bps); val_neg (-13.9bps); test_neg (-17.8bps) |
| EVE_01 (event_impulse_long_breakout) | EVENT_SHOCK | LONG | FAIL | -18.05 (n=30) | -14.67 (n=18) | -15.44 (n=5, WR=0%) | -7.60 (WR=20%) | train_neg (-18.1bps); val_neg (-14.7bps); test_n<8 (5); test_neg (-15.4bps) |
| EVE_06 (event_shock_tree_long_2) | EVENT_SHOCK | LONG | FAIL | -16.36 (n=98) | -17.80 (n=42) | -12.60 (n=26, WR=23%) | -4.66 (WR=35%) | train_neg (-16.4bps); val_neg (-17.8bps); test_neg (-12.6bps) |
| EVE_07 (event_shock_tree_short_1) | EVENT_SHOCK | SHORT | FAIL | +3.05 (n=38) | -21.40 (n=16) | -8.75 (n=21, WR=19%) | -2.79 (WR=43%) | val_neg (-21.4bps); test_neg (-8.7bps) |
| EVE_08 (event_shock_tree_short_2) | EVENT_SHOCK | SHORT | FAIL | -1.24 (n=30) | +21.10 (n=6) | +4.39 (n=4, WR=75%) | +12.40 (WR=100%) | train_neg (-1.2bps); val_n<8 (6); test_n<8 (4) |
| EVE_03 (event_climax_short_blowoff) | EVENT_SHOCK | SHORT | FAIL | -0.80 (n=21) | +8.31 (n=5) | +15.86 (n=1, WR=100%) | +24.79 (WR=100%) | train_neg (-0.8bps); val_n<8 (5); test_n<8 (1) |
| EVE_04 (event_climax_long_liquidation_rebound) | EVENT_SHOCK | LONG | FAIL | -4.44 (n=20) | +3.75 (n=5) | -7.85 (n=2, WR=0%) | -0.81 (WR=50%) | train_neg (-4.4bps); val_n<8 (5); test_n<8 (2); test_neg (-7.8bps) |
| UPT_06 (uptrend_tree_short_1) | UPTREND | SHORT | FAIL | -1.23 (n=67) | -10.89 (n=38) | -8.48 (n=31, WR=29%) | -0.60 (WR=52%) | train_neg (-1.2bps); val_neg (-10.9bps); test_neg (-8.5bps) |
| UPT_01 (uptrend_pullback_sell_absorption_long) | UPTREND | LONG | FAIL | -1.12 (n=24) | -14.73 (n=9) | -26.60 (n=7, WR=0%) | -18.52 (WR=14%) | train_neg (-1.1bps); val_neg (-14.7bps); test_n<8 (7); test_neg (-26.6bps) |
| UPT_04 (uptrend_tree_long_1) | UPTREND | LONG | FAIL | -4.94 (n=65) | -18.43 (n=32) | -9.45 (n=16, WR=31%) | -1.49 (WR=38%) | train_neg (-4.9bps); val_neg (-18.4bps); test_neg (-9.4bps) |
| UPT_02 (uptrend_momentum_oi_cross_confirm_long) | UPTREND | LONG | FAIL | -5.55 (n=20) | -23.31 (n=14) | -14.43 (n=10, WR=20%) | -6.50 (WR=30%) | train_neg (-5.5bps); val_neg (-23.3bps); test_neg (-14.4bps) |
| UPT_03 (uptrend_overheat_fade_short) | UPTREND | SHORT | FAIL | +15.05 (n=28) | +0.00 (n=0) | -3.07 (n=5, WR=60%) | +5.01 (WR=80%) | val_n<8 (0); val_neg (+0.0bps); test_n<8 (5); test_neg (-3.1bps) |
| UPT_07 (uptrend_tree_short_2) | UPTREND | SHORT | FAIL | -7.11 (n=27) | -14.18 (n=4) | -1.10 (n=5, WR=60%) | +6.90 (WR=80%) | train_neg (-7.1bps); val_n<8 (4); val_neg (-14.2bps); test_n<8 (5); test_neg (-1.1bps) |
| UPT_05 (uptrend_tree_long_2) | UPTREND | LONG | FAIL | -12.64 (n=29) | -19.47 (n=4) | -21.50 (n=3, WR=0%) | -13.50 (WR=33%) | train_neg (-12.6bps); val_n<8 (4); val_neg (-19.5bps); test_n<8 (3); test_neg (-21.5bps) |
| DOW_02 (downtrend_oi_build_continuation_short) | DOWNTREND | SHORT | FAIL | -9.45 (n=23) | -4.66 (n=8) | -20.80 (n=4, WR=0%) | -12.90 (WR=0%) | train_neg (-9.5bps); val_neg (-4.7bps); test_n<8 (4); test_neg (-20.8bps) |
| DOW_07 (downtrend_tree_short_2) | DOWNTREND | SHORT | FAIL | +0.08 (n=35) | -8.85 (n=15) | -12.15 (n=26, WR=27%) | -4.16 (WR=38%) | val_neg (-8.9bps); test_neg (-12.1bps) |
| DOW_05 (downtrend_tree_long_2) | DOWNTREND | LONG | FAIL | -6.38 (n=135) | -15.01 (n=39) | -13.41 (n=43, WR=26%) | -5.38 (WR=44%) | train_neg (-6.4bps); val_neg (-15.0bps); test_neg (-13.4bps) |
| DOW_04 (downtrend_tree_long_1) | DOWNTREND | LONG | FAIL | +2.51 (n=57) | -17.31 (n=17) | -4.22 (n=18, WR=44%) | +3.80 (WR=56%) | val_neg (-17.3bps); test_neg (-4.2bps) |
| DOW_01 (downtrend_rebound_buy_absorption_short) | DOWNTREND | SHORT | FAIL | +7.24 (n=26) | +0.00 (n=0) | -25.23 (n=4, WR=0%) | -17.23 (WR=0%) | val_n<8 (0); val_neg (+0.0bps); test_n<8 (4); test_neg (-25.2bps) |
| DOW_06 (downtrend_tree_short_1) | DOWNTREND | SHORT | FAIL | +9.58 (n=27) | -11.70 (n=7) | -3.25 (n=3, WR=33%) | +4.75 (WR=67%) | val_n<8 (7); val_neg (-11.7bps); test_n<8 (3); test_neg (-3.2bps) |
| DOW_03 (downtrend_capitulation_rebound_long) | DOWNTREND | LONG | FAIL | +9.62 (n=24) | -38.95 (n=3) | -12.30 (n=9, WR=44%) | -4.29 (WR=56%) | val_n<8 (3); val_neg (-39.0bps); test_neg (-12.3bps) |


## 6.4 组合事件驱动回测与按状态归因（完全未触碰跨日测试集）

- **基准 12 bps Taker 档**: 成交 `54` 笔 | 胜率 `25.9%` | 均净收益 `-10.19 bps` | 净盈亏 `$-55.03` (`-0.55%`) | 最大回撤 `0.61%`
- **VIP 4 bps 对照档**: 成交 `54` 笔 | 胜率 `44.4%` | 均净收益 `-2.39 bps` | 净盈亏 `$-12.92` (`-0.13%`) | 最大回撤 `0.25%`
- **按状态 PnL 归因 (12 bps)**: `EVENT_SHOCK={'trade_count': 14, 'win_rate': 0.1429, 'avg_net_return_bps': -15.326, 'total_pnl_usd': -21.4561}` | `UPTREND={'trade_count': 36, 'win_rate': 0.3333, 'avg_net_return_bps': -7.016, 'total_pnl_usd': -25.258}` | `DOWNTREND={'trade_count': 4, 'win_rate': 0.0, 'avg_net_return_bps': -20.801, 'total_pnl_usd': -8.3204}`

### 执行成本与延迟压力测试 (组合回测)

| 压力场景 | Taker | Slip | 延迟 | 成交数 | 胜率 | 均净(bps) | 总盈亏($) | 最大回撤 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fee_x1.00 | 5.00 | 1.00 | 100ms | 54 | 25.9% | -10.19 | $-55.03 | 0.61% |
| fee_x1.25 | 6.25 | 1.00 | 100ms | 54 | 18.5% | -12.69 | $-68.53 | 0.74% |
| fee_x1.50 | 7.50 | 1.00 | 100ms | 54 | 16.7% | -15.19 | $-82.03 | 0.87% |
| fee_x2.00 | 10.00 | 1.00 | 100ms | 54 | 14.8% | -20.19 | $-109.03 | 1.13% |
| vip_4bps | 1.50 | 0.50 | 50ms | 54 | 44.4% | -2.39 | $-12.92 | 0.25% |
| slippage_x1.25 | 5.00 | 1.25 | 100ms | 54 | 25.9% | -10.69 | $-57.73 | 0.63% |
| slippage_x1.50 | 5.00 | 1.50 | 100ms | 54 | 24.1% | -11.19 | $-60.43 | 0.66% |
| slippage_x2.00 | 5.00 | 2.00 | 100ms | 54 | 22.2% | -12.19 | $-65.84 | 0.71% |
| latency_200ms | 5.00 | 1.00 | 200ms | 54 | 27.8% | -10.03 | $-54.13 | 0.60% |
| latency_500ms | 5.00 | 1.00 | 500ms | 55 | 23.6% | -9.95 | $-54.74 | 0.60% |
| latency_1000ms | 5.00 | 1.00 | 1000ms | 55 | 25.4% | -9.81 | $-53.96 | 0.59% |
| signal_drop_10pct | 5.00 | 1.00 | 100ms | 52 | 28.8% | -8.52 | $-44.32 | 0.50% |
| signal_drop_25pct | 5.00 | 1.00 | 100ms | 46 | 28.3% | -8.07 | $-37.14 | 0.46% |
| fill_fail_20pct | 5.00 | 1.00 | 100ms | 48 | 27.1% | -8.25 | $-39.61 | 0.49% |


## 6.5 10天跨日 24 小时滚动前向验证（3天训练冻结 → 下1个完整UTC日 OOS）

- **12 bps 汇总 OOS**: 笔数=`81` | 胜率=`34.6%` | 均净=`-16.70 bps` | 95% CI=`[-23.78, -8.90]`
- **4 bps VIP 汇总 OOS**: 笔数=`162` | 胜率=`44.4%` | 均净=`-3.82 bps` | 95% CI=`[-7.88, +1.05]`

| 前向测试日 | 训练窗口 | 12bps入选部署策略 | 12bps当日OOS | 4bps当日OOS |
| --- | --- | --- | --- | --- |
| 2026-12-07 | 2026-12-04..2026-12-06 | EV:event_shock_tree_long_1, UP:uptrend_momentum_oi_cross_confirm_long, DO:downtrend_tree_short_2 | 21 | WR=19% | -25.34 bps | 21 | WR=24% | -17.17 bps |
| 2026-12-08 | 2026-12-05..2026-12-07 | UP:uptrend_pullback_sell_absorption_long, DO:downtrend_tree_long_1 | 29 | WR=52% | -4.21 bps | 29 | WR=62% | +3.79 bps |
| 2026-12-09 | 2026-12-06..2026-12-08 | NO_TRADE_DEPLOYED | 0 | WR=0% | +0.00 bps | 29 | WR=59% | +5.57 bps |
| 2026-12-10 | 2026-12-07..2026-12-09 | UP:uptrend_tree_long_1, DO:downtrend_capitulation_rebound_long | 19 | WR=16% | -31.46 bps | 30 | WR=27% | -13.75 bps |
| 2026-12-11 | 2026-12-08..2026-12-10 | UP:uptrend_tree_short_2, DO:downtrend_oi_build_continuation_short | 6 | WR=50% | -9.32 bps | 13 | WR=38% | -2.91 bps |
| 2026-12-12 | 2026-12-09..2026-12-11 | UP:uptrend_overheat_fade_short | 6 | WR=50% | -7.53 bps | 15 | WR=47% | -0.49 bps |
| 2026-12-13 | 2026-12-10..2026-12-12 | NO_TRADE_DEPLOYED | 0 | WR=0% | +0.00 bps | 25 | WR=48% | -2.90 bps |

