# 1. 24小时市场逐笔成交与微观结构分析报告

> **实验元数据**: Symbol=`BTCUSDT` | Market=`futures_um` | Date=`2026-12-13` | Code=`src-55f5c816f9eb` | ConfigHash=`a28e884d7e70e383` | Seed=`42`
>
> **方法论声明**: 本文所有推断订单（Level 2）与吸收/衰竭代理指标均基于公开逐笔成交（Level 1）行为聚类与统计推断，**不代表确认的真实母订单、冰山订单或单一交易者行为**。

## 1.1 数据完整性与基础成交统计

- **原始记录数**: 3,410,126
- **清洗后有效逐笔成交数**: 3,410,126（去除重复 `trade_id`: 0）
- **SHA-256 校验**: `True`
- **自动识别时间戳单位**: `ms`（统一归一化为毫秒）
- **时间覆盖范围**: 2026-12-13 00:00:00.005 UTC → 2026-12-13 23:59:59.623 UTC（24.00 小时）
- **价格区间**: $47,412.80 — $48,723.00
- **总成交量**: 156,297.7520
- **总成交金额**: $7,499,148,555.93
- **主动买入金额**: $3,760,882,895.02 (50.15%)
- **主动卖出金额**: $3,738,265,660.90 (49.85%)
- **净主动买盘 (Day CVD)**: $22,617,234.12
- **数据质量告警**: 原始乱序=0 | 超阈值时间缺口=15 (最大 7,215 ms) | 极端单笔跳变标记(保留未删)=0

## 1.2 买卖力量、成交频率与价格冲击分布 (60s 滚动窗口)

| 因子 | 均值 | P10 | 中位数 | P90 | P99 |
| --- | --- | --- | --- | --- | --- |
| imbalance_60s | 0.0087 | -0.4621 | 0.0165 | 0.4731 | 0.7240 |
| trades_per_sec_60s | 39.5256 | 12.7500 | 28.6167 | 73.7367 | 196.3847 |
| buy_velocity_60s | 43647.5910 | 7792.5201 | 24774.6380 | 92425.4444 | 269357.5506 |
| sell_velocity_60s | 43390.5380 | 8092.5253 | 23681.0580 | 92455.4398 | 345518.1489 |
| price_impact_per_100k_60s | 0.3868 | 0.1018 | 0.3211 | 0.7636 | 1.4058 |
| realized_vol_bps_60s | 4.0576 | 1.8765 | 3.3648 | 7.0093 | 13.4018 |
| large_trade_ratio_60s | 0.5736 | 0.4309 | 0.5807 | 0.7031 | 0.8049 |
| buy_absorption_proxy | 0.0922 | 0.0000 | 0.0029 | 0.2916 | 0.9208 |
| sell_absorption_proxy | 0.0901 | 0.0000 | 0.0000 | 0.2915 | 0.9446 |
| buy_exhaustion_score | 0.0370 | 0.0000 | 0.0000 | 0.1371 | 0.5079 |
| sell_exhaustion_score | 0.0356 | 0.0000 | 0.0000 | 0.1294 | 0.5050 |
| momentum_reversal_score | 0.1252 | -0.6316 | 0.0350 | 1.0034 | 1.3984 |


## 1.3 Level 2 推断订单行为统计与时间间隔敏感性测试

| 聚合间隔 | 推断订单数 | 压缩比 | 多笔聚合占比 | 均笔数 | 中位金额 | P99金额 | 均持续时间 | 均绝对冲击 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 ms | 573,347 | 5.95x | 42.7% | 5.95 | $1,007.18 | $208,147.18 | 0.16 ms | 0.0532 bps |
| 5 ms | 475,917 | 7.17x | 37.3% | 7.17 | $1,068.90 | $250,178.34 | 0.78 ms | 0.0664 bps |
| 10 ms | 448,476 | 7.60x | 37.0% | 7.60 | $1,098.95 | $267,459.90 | 1.29 ms | 0.0709 bps |
| 50 ms | 384,605 | 8.87x | 42.8% | 8.87 | $1,341.20 | $306,874.24 | 6.01 ms | 0.0829 bps |
| 100 ms | 343,102 | 9.94x | 48.0% | 9.94 | $1,578.79 | $340,333.00 | 15.61 ms | 0.0932 bps |
| 500 ms | 248,015 | 13.75x | 61.3% | 13.75 | $2,774.02 | $445,310.00 | 110.59 ms | 0.1295 bps |
| 1000 ms | 230,948 | 14.77x | 63.8% | 14.77 | $3,166.65 | $473,933.10 | 169.17 ms | 0.1392 bps |


## 1.4 市场短期状态分布与状态转移概率

| 市场状态 (推断) | 样本数 | 时间占比 |
| --- | --- | --- |
| FLOW_REVERSAL | 3630 | 21.16% |
| BALANCED_QUIET | 3172 | 18.49% |
| BREAKOUT_UP | 1384 | 8.07% |
| BUY_ABSORPTION_PROXY | 1364 | 7.95% |
| SELL_ABSORPTION_PROXY | 1361 | 7.93% |
| BREAKOUT_DOWN | 1273 | 7.42% |
| BUY_EXHAUSTION_PROXY | 1217 | 7.09% |
| SELL_EXHAUSTION_PROXY | 1151 | 6.71% |
| BUY_INITIATION | 1003 | 5.85% |
| SELL_INITIATION | 828 | 4.83% |
| BUY_ACCELERATION | 405 | 2.36% |
| SELL_ACCELERATION | 371 | 2.16% |


### 状态转移矩阵 (Top-3 下一状态转移概率)

| 当前状态 | 最可能转移至 |
| --- | --- |
| BALANCED_QUIET | BALANCED_QUIET: 51.9%, FLOW_REVERSAL: 22.7%, BUY_INITIATION: 7.4% |
| BREAKOUT_DOWN | BREAKOUT_DOWN: 44.2%, SELL_EXHAUSTION_PROXY: 26.6%, FLOW_REVERSAL: 20.3% |
| BREAKOUT_UP | BREAKOUT_UP: 44.1%, BUY_EXHAUSTION_PROXY: 24.6%, FLOW_REVERSAL: 21.8% |
| BUY_ABSORPTION_PROXY | BUY_ABSORPTION_PROXY: 72.4%, FLOW_REVERSAL: 7.0%, BALANCED_QUIET: 5.9% |
| BUY_ACCELERATION | BUY_ACCELERATION: 27.4%, FLOW_REVERSAL: 21.2%, BREAKOUT_UP: 16.8% |
| BUY_EXHAUSTION_PROXY | BUY_EXHAUSTION_PROXY: 34.1%, BREAKOUT_UP: 22.6%, FLOW_REVERSAL: 19.2% |
| BUY_INITIATION | BUY_INITIATION: 27.9%, FLOW_REVERSAL: 24.2%, BREAKOUT_UP: 14.4% |
| FLOW_REVERSAL | BALANCED_QUIET: 29.2%, FLOW_REVERSAL: 27.6%, BUY_EXHAUSTION_PROXY: 6.4% |
| SELL_ABSORPTION_PROXY | SELL_ABSORPTION_PROXY: 74.0%, FLOW_REVERSAL: 8.2%, BALANCED_QUIET: 4.9% |
| SELL_ACCELERATION | FLOW_REVERSAL: 23.7%, SELL_ACCELERATION: 22.9%, BREAKOUT_DOWN: 19.4% |
| SELL_EXHAUSTION_PROXY | SELL_EXHAUSTION_PROXY: 34.4%, BREAKOUT_DOWN: 21.7%, FLOW_REVERSAL: 20.6% |
| SELL_INITIATION | FLOW_REVERSAL: 30.6%, SELL_INITIATION: 25.6%, BALANCED_QUIET: 10.2% |


## 1.5 显著异常订单流代理事件 (Top-5 买盘/卖盘吸收代理)

| 事件类型 | 发生时间 (UTC) | 价格 | 代理得分 | 上下文特征 |
| --- | --- | --- | --- | --- |
| BUY_ABSORPTION_PROXY (Inferred) | 2026-12-13 14:21:45.000 UTC | 47829.50 | 2.5851 | imb60=0.742, ret60=-10.40bps |
| BUY_ABSORPTION_PROXY (Inferred) | 2026-12-13 14:21:40.000 UTC | 47831.20 | 2.4628 | imb60=0.708, ret60=-11.69bps |
| BUY_ABSORPTION_PROXY (Inferred) | 2026-12-13 14:21:15.000 UTC | 47821.60 | 2.2905 | imb60=0.673, ret60=-11.03bps |
| BUY_ABSORPTION_PROXY (Inferred) | 2026-12-13 14:21:20.000 UTC | 47822.80 | 2.2622 | imb60=0.682, ret60=-9.46bps |
| BUY_ABSORPTION_PROXY (Inferred) | 2026-12-13 14:21:30.000 UTC | 47833.30 | 2.1569 | imb60=0.729, ret60=-6.27bps |
| SELL_ABSORPTION_PROXY (Inferred) | 2026-12-13 04:26:05.000 UTC | 47908.60 | 1.7347 | imb60=-0.607, ret60=1.63bps |
| SELL_ABSORPTION_PROXY (Inferred) | 2026-12-13 04:26:10.000 UTC | 47908.50 | 1.7120 | imb60=-0.607, ret60=1.61bps |
| SELL_ABSORPTION_PROXY (Inferred) | 2026-12-13 03:49:55.000 UTC | 47998.10 | 1.6973 | imb60=-0.870, ret60=0.02bps |
| SELL_ABSORPTION_PROXY (Inferred) | 2026-12-13 03:49:45.000 UTC | 47998.00 | 1.6479 | imb60=-0.878, ret60=0.00bps |
| SELL_ABSORPTION_PROXY (Inferred) | 2026-12-13 04:26:15.000 UTC | 47908.50 | 1.6427 | imb60=-0.609, ret60=1.61bps |

