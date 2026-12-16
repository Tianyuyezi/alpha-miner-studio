# 4. 自动策略发现、样本外验证与压力测试报告

> **核心研究结论**: **科学实验结论：在当前手续费、滑点、延迟与样本外统计检验标准下，未发现具备稳健正期望收益的可执行策略（0 / 16 候选策略通过）。** 根据项目研究原则，如实保留并展示全部失败候选策略，绝不降低检验标准或使用未来数据。

## 4.1 严防未来数据泄漏与切分隔离审计

- **未来数据污染测试 (Section 17)**: `PASSED=True`（篡改时间点 T 之后 25,716 笔逐笔成交，检查 509 个因果特征，泄漏特征数=`0`）
- **Purged & Embargoed 时间序列切分校验**: `PASSED=True`（Errors: `[]`）
- **实验版本**: Code=`src-55f5c816f9eb` | ConfigHash=`a28e884d7e70e383` | Seed=`42`

## 4.2 单因子研究排名 (仅在训练集计算)

### 做多方向 (LONG) Top-12 单因子

| 因子 | Spearman IC | p值 | IC_IR | 跨时段一致 | Q5均净收益 | Q1均净收益 | 最优分位表现 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| buy_notional_120s | -0.1253 | 0 | -1.30 | 75% | -13.21 | -11.43 | BOT_Q1 (0.5%, n=204) |
| buy_velocity_120s | -0.1253 | 0 | -1.30 | 75% | -13.21 | -11.43 | BOT_Q1 (0.5%, n=204) |
| buy_notional_30s | -0.1214 | 0 | -3.58 | 100% | -13.09 | -11.77 | BOT_Q1 (0.3%, n=312) |
| buy_velocity_30s | -0.1214 | 0 | -3.58 | 100% | -13.09 | -11.77 | BOT_Q1 (0.3%, n=312) |
| buy_peak_velocity_120s | -0.1148 | 0 | -1.39 | 75% | -13.16 | -11.38 | BOT_Q1 (0.4%, n=236) |
| buy_notional_60s | -0.1141 | 0 | -2.10 | 100% | -13.10 | -11.38 | BOT_Q1 (0.8%, n=256) |
| buy_velocity_60s | -0.1141 | 0 | -2.10 | 100% | -13.10 | -11.38 | BOT_Q1 (0.8%, n=256) |
| inferred_order_count_10s | -0.1138 | 0 | -7.86 | 100% | -13.02 | -11.42 | BOT_Q1 (1.4%, n=287) |
| inferred_order_count_60s | -0.1135 | 0 | -5.00 | 100% | -13.05 | -11.40 | BOT_Q1 (0.5%, n=193) |
| trades_per_sec_30s | -0.1090 | 0 | -2.25 | 100% | -12.71 | -11.46 | BOT_Q1 (0.6%, n=316) |
| trades_per_sec_120s | -0.1071 | 0 | -1.05 | 75% | -13.37 | -11.15 | BOT_Q1 (0.0%, n=203) |
| trades_per_sec_60s | -0.1064 | 0 | -1.60 | 75% | -13.05 | -11.40 | BOT_Q1 (1.2%, n=252) |


### 做空方向 (SHORT) Top-12 单因子

| 因子 | Spearman IC | p值 | IC_IR | 跨时段一致 | Q5均净收益 | Q1均净收益 | 最优分位表现 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| buy_notional_120s | +0.1206 | 0 | +1.26 | 75% | -10.68 | -12.67 | TOP_Q5 (6.6%, n=181) |
| buy_velocity_120s | +0.1206 | 0 | +1.26 | 75% | -10.68 | -12.67 | TOP_Q5 (6.6%, n=181) |
| buy_notional_30s | +0.1153 | 0 | +3.37 | 100% | -11.03 | -12.23 | TOP_Q5 (6.3%, n=255) |
| buy_velocity_30s | +0.1153 | 0 | +3.37 | 100% | -11.03 | -12.23 | TOP_Q5 (6.3%, n=255) |
| buy_peak_velocity_120s | +0.1102 | 0 | +1.34 | 75% | -10.80 | -12.65 | TOP_Q5 (6.3%, n=189) |
| buy_notional_60s | +0.1085 | 0 | +1.97 | 100% | -11.19 | -12.60 | TOP_Q5 (6.2%, n=193) |
| buy_velocity_60s | +0.1085 | 0 | +1.97 | 100% | -11.19 | -12.60 | TOP_Q5 (6.2%, n=193) |
| inferred_order_count_60s | +0.1085 | 0 | +5.01 | 100% | -10.88 | -12.67 | TOP_Q5 (7.4%, n=188) |
| inferred_order_count_10s | +0.1079 | 0 | +6.49 | 100% | -10.94 | -12.64 | TOP_Q5 (6.0%, n=285) |
| trades_per_sec_30s | +0.1033 | 0 | +2.27 | 100% | -11.22 | -12.58 | TOP_Q5 (6.5%, n=247) |
| trades_per_sec_120s | +0.1029 | 0 | +1.03 | 75% | -10.66 | -12.93 | TOP_Q5 (8.6%, n=185) |
| trades_per_sec_60s | +0.1015 | 0 | +1.59 | 75% | -10.87 | -12.63 | TOP_Q5 (7.0%, n=201) |


## 4.3 候选多因子规则完整表现 (包含全部失败策略)

| 策略 | 方向 | OOS结论 | 训练集(bps) | 验证集(bps) | 独立测试集(bps) | 测试集95%CI | 失败/通过原因 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| STRAT_006 (motif_sell_momentum_impact_breakdown) | SHORT | FAIL | -11.04 (n=27, WR=7%) | -7.90 (n=13, WR=15%) | -11.01 (n=22, WR=9%, PF=0.06) | [-14.14, -7.90] | negative_train_net_return (-11.04 bps); negative_val_net_return (-7.90 bps); negative_test_net_return (-11.01 bps) |
| STRAT_001 (motif_buy_absorption_sell_reversal) | SHORT | FAIL | -12.25 (n=28, WR=0%) | -9.11 (n=12, WR=17%) | -11.66 (n=28, WR=0%, PF=0.00) | [-13.02, -10.05] | negative_train_net_return (-12.25 bps); negative_val_net_return (-9.11 bps); negative_test_net_return (-11.66 bps) |
| STRAT_003 (motif_buy_exhaustion_large_sell) | SHORT | FAIL | -10.09 (n=26, WR=4%) | -10.00 (n=13, WR=0%) | -10.51 (n=17, WR=6%, PF=0.04) | [-13.07, -7.34] | negative_train_net_return (-10.09 bps); negative_val_net_return (-10.00 bps); negative_test_net_return (-10.51 bps) |
| STRAT_014 (tree_short_rule_2) | SHORT | FAIL | -10.96 (n=114, WR=10%) | -10.89 (n=63, WR=6%) | -13.77 (n=25, WR=4%, PF=0.02) | [-16.60, -10.78] | negative_train_net_return (-10.96 bps); negative_val_net_return (-10.89 bps); negative_test_net_return (-13.77 bps) |
| STRAT_012 (tree_long_rule_4) | LONG | FAIL | -13.03 (n=141, WR=1%) | -11.29 (n=70, WR=7%) | -12.24 (n=17, WR=6%, PF=0.04) | [-15.23, -8.67] | negative_train_net_return (-13.03 bps); negative_val_net_return (-11.29 bps); negative_test_net_return (-12.24 bps) |
| STRAT_009 (tree_long_rule_1) | LONG | FAIL | -11.70 (n=366, WR=1%) | -11.31 (n=77, WR=1%) | -12.27 (n=242, WR=0%, PF=0.00) | [-12.81, -11.76] | negative_train_net_return (-11.70 bps); negative_val_net_return (-11.31 bps); negative_test_net_return (-12.27 bps) |
| STRAT_015 (tree_short_rule_3) | SHORT | FAIL | -11.47 (n=113, WR=4%) | -11.49 (n=20, WR=5%) | -8.99 (n=26, WR=12%, PF=0.07) | [-11.48, -6.29] | negative_train_net_return (-11.47 bps); negative_val_net_return (-11.49 bps); negative_test_net_return (-8.99 bps) |
| STRAT_007 (motif_multiscale_flow_alignment_long) | LONG | FAIL | -11.98 (n=33, WR=0%) | -11.52 (n=11, WR=9%) | -12.19 (n=23, WR=4%, PF=0.03) | [-14.33, -9.57] | negative_train_net_return (-11.98 bps); negative_val_net_return (-11.52 bps); negative_test_net_return (-12.19 bps) |
| STRAT_013 (tree_short_rule_1) | SHORT | FAIL | -10.61 (n=209, WR=7%) | -11.66 (n=125, WR=7%) | -12.40 (n=47, WR=2%, PF=0.01) | [-14.52, -10.34] | negative_train_net_return (-10.61 bps); negative_val_net_return (-11.66 bps); negative_test_net_return (-12.40 bps) |
| STRAT_011 (tree_long_rule_3) | LONG | FAIL | -12.00 (n=373, WR=2%) | -11.74 (n=126, WR=4%) | -12.30 (n=92, WR=2%, PF=0.01) | [-13.71, -10.88] | negative_train_net_return (-12.00 bps); negative_val_net_return (-11.74 bps); negative_test_net_return (-12.30 bps) |
| STRAT_010 (tree_long_rule_2) | LONG | FAIL | -11.83 (n=242, WR=0%) | -12.17 (n=144, WR=3%) | -11.63 (n=137, WR=2%, PF=0.01) | [-12.58, -10.70] | negative_train_net_return (-11.83 bps); negative_val_net_return (-12.17 bps); negative_test_net_return (-11.63 bps) |
| STRAT_016 (tree_short_rule_4) | SHORT | FAIL | -11.88 (n=198, WR=1%) | -12.57 (n=50, WR=2%) | -11.38 (n=21, WR=0%, PF=0.00) | [-13.42, -9.82] | negative_train_net_return (-11.88 bps); negative_val_net_return (-12.57 bps); negative_test_net_return (-11.38 bps) |
| STRAT_002 (motif_sell_absorption_buy_reversal) | LONG | FAIL | -11.32 (n=32, WR=0%) | -13.59 (n=10, WR=0%) | -12.33 (n=24, WR=0%, PF=0.00) | [-13.69, -10.80] | negative_train_net_return (-11.32 bps); negative_val_net_return (-13.59 bps); negative_test_net_return (-12.33 bps) |
| STRAT_008 (motif_multiscale_flow_alignment_short) | SHORT | FAIL | -12.14 (n=33, WR=3%) | -10.92 (n=7, WR=14%) | -12.10 (n=20, WR=5%, PF=0.00) | [-13.89, -10.51] | negative_train_net_return (-12.14 bps); insufficient_val_trades (7 < 10); negative_val_net_return (-10.92 bps); negative_test_net_return (-12.10 bps) |
| STRAT_004 (motif_sell_exhaustion_large_buy) | LONG | FAIL | -11.21 (n=27, WR=7%) | -11.70 (n=8, WR=0%) | -11.81 (n=21, WR=0%, PF=0.00) | [-13.87, -9.90] | negative_train_net_return (-11.21 bps); insufficient_val_trades (8 < 10); negative_val_net_return (-11.70 bps); negative_test_net_return (-11.81 bps) |
| STRAT_005 (motif_buy_momentum_impact_breakout) | LONG | FAIL | -12.69 (n=25, WR=4%) | -14.95 (n=9, WR=0%) | -13.40 (n=15, WR=0%, PF=0.00) | [-16.07, -10.89] | negative_train_net_return (-12.69 bps); insufficient_val_trades (9 < 10); negative_val_net_return (-14.95 bps); negative_test_net_return (-13.40 bps) |


### 代表性候选规则逻辑定义

- **STRAT_006 (motif_sell_momentum_impact_breakdown, SHORT)**: `imbalance_30s < -0.2626` AND `sell_acceleration_10s > 0.12829` AND `price_impact_per_100k_30s > 0.51712` AND `trades_per_sec_10s > 49.4`
- **STRAT_001 (motif_buy_absorption_sell_reversal, SHORT)**: `buy_absorption_proxy > 0.33084` AND `cvd_price_divergence_60s > 0.46991` AND `sell_acceleration_5s > 8.5717`
- **STRAT_003 (motif_buy_exhaustion_large_sell, SHORT)**: `buy_exhaustion_score > 0` AND `buy_push_efficiency_60s < 0.067061` AND `large_trade_ratio_10s > 0.55701` AND `imbalance_5s < -0.18049`
- **STRAT_014 (tree_short_rule_2, SHORT)**: `trades_per_sec_120s > 42.804` AND `buy_notional_30s > 8.2747e+05` AND `trades_per_sec_15s > 93.1`
- **STRAT_012 (tree_long_rule_4, LONG)**: `mean_intertrade_ms_60s > 13.193` AND `inferred_order_count_10s > 48.5` AND `buy_peak_velocity_120s > 2.0187e+05`
- **STRAT_009 (tree_long_rule_1, LONG)**: `mean_intertrade_ms_60s > 13.193` AND `inferred_order_count_10s <= 48.5` AND `trades_per_sec_120s <= 27.167`

## 4.4 非线性基准模型 (LightGBM 严格时间顺序验证)

- **LightGBM LONG**: Val AUC=`0.4987` | Test AUC=`0.7237` | Val Top-10% 均净收益=`-11.76 bps` (n=69) | Test Top-10% 均净收益=`-11.39 bps` (n=32, WR=3.1%, 95% CI=[-12.95, -9.65])
- **LightGBM SHORT**: Val AUC=`0.6514` | Test AUC=`0.4892` | Val Top-10% 均净收益=`-11.23 bps` (n=69) | Test Top-10% 均净收益=`-13.75 bps` (n=25, WR=0.0%, 95% CI=[-15.84, -11.69])

## 4.5 独立事件驱动回测 (样本外测试期)

- **回测策略**: `STRAT_006` (motif_sell_momentum_impact_breakdown / SHORT) — 仅在严格未知样本外测试集执行
- **成交次数**: 20 (信号总数 20)
- **胜率**: 10.00% | **平均净收益**: -11.15 bps | **Profit Factor**: 0.04
- **净盈亏**: $-22.31 (-0.22%) | **最大回撤**: $22.31 (0.22%)
- **成本明细**: 手续费=$20.00, 滑点=$4.00, 资金费率=$0.0040
- **成交模拟局限性声明**: Trade-tape approximation only: fills are simulated at the first observed trade at/after `event_time + latency_ms` plus conservative adverse slippage. No L2 order-book queue position or market-impact replay is modeled.


### 交易成本与执行压力测试

| 压力场景 | Taker(bps) | Slip(bps) | 延迟 | 交易数 | 胜率 | 均净收益(bps) | 总盈亏($) | 最大回撤 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fee_x1.00 | 5.00 | 1.00 | 100ms | 20 | 10.0% | -11.15 | $-22.31 | 0.22% |
| fee_x1.25 | 6.25 | 1.00 | 100ms | 20 | 10.0% | -13.65 | $-27.31 | 0.27% |
| fee_x1.50 | 7.50 | 1.00 | 100ms | 20 | 5.0% | -16.15 | $-32.31 | 0.32% |
| fee_x2.00 | 10.00 | 1.00 | 100ms | 20 | 0.0% | -21.15 | $-42.31 | 0.42% |
| slippage_x1.25 | 5.00 | 1.25 | 100ms | 20 | 10.0% | -11.65 | $-23.31 | 0.23% |
| slippage_x1.50 | 5.00 | 1.50 | 100ms | 20 | 10.0% | -12.15 | $-24.31 | 0.24% |
| slippage_x2.00 | 5.00 | 2.00 | 100ms | 20 | 10.0% | -13.15 | $-26.31 | 0.26% |
| latency_200ms | 5.00 | 1.00 | 200ms | 20 | 10.0% | -11.20 | $-22.40 | 0.22% |
| latency_500ms | 5.00 | 1.00 | 500ms | 20 | 10.0% | -11.31 | $-22.63 | 0.23% |
| latency_1000ms | 5.00 | 1.00 | 1000ms | 21 | 9.5% | -12.38 | $-26.00 | 0.26% |
| signal_drop_10pct | 5.00 | 1.00 | 100ms | 19 | 10.5% | -11.23 | $-21.34 | 0.21% |
| signal_drop_25pct | 5.00 | 1.00 | 100ms | 17 | 11.8% | -9.89 | $-16.81 | 0.17% |
| fill_fail_10pct | 5.00 | 1.00 | 100ms | 19 | 10.5% | -11.23 | $-21.34 | 0.21% |
| fill_fail_25pct | 5.00 | 1.00 | 100ms | 17 | 11.8% | -9.89 | $-16.81 | 0.17% |


## 4.6 滚动前向学习实验 (Rolling Strategy Discovery)

- **运行模式**: `intraday_rolling_single_day`（数据跨度 23.83 小时 | 训练窗 6.0h → 前向验证 60.0m）
- **说明**: Single-day dataset: executed intraday chronological rolling validation; download additional consecutive dates for 24h+ multi-day rolling.
- **汇总样本外表现**: 折数=17（触发部署=0） | 总交易=0 | 胜率=0.0% | 均净收益=+0.00 bps | 95% CI=[+0.00, +0.00] bps

| Fold | 前向起点(UTC) | 验证集入选策略 | 方向 | 验证集均净(bps) | 前向OOS笔数 | 前向胜率 | 前向均净(bps) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fold 0 | 2026-12-13 06:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 1 | 2026-12-13 07:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 2 | 2026-12-13 08:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 3 | 2026-12-13 09:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 4 | 2026-12-13 10:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 5 | 2026-12-13 11:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 6 | 2026-12-13 12:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 7 | 2026-12-13 13:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 8 | 2026-12-13 14:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 9 | 2026-12-13 15:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 10 | 2026-12-13 16:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 11 | 2026-12-13 17:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 12 | 2026-12-13 18:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 13 | 2026-12-13 19:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 14 | 2026-12-13 20:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 15 | 2026-12-13 21:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |
| Fold 16 | 2026-12-13 22:10:05.000 UTC | NO_TRADE_DEPLOYED | NONE | +0.00 | 0 | 0.0% | +0.00 |

