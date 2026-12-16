# 5. 实际运行性能测试报告

> 所有耗时与内存指标均为本次真实执行实测值（由 `time.perf_counter()` 与 OS `resource.getrusage` / `psutil` 采集），无任何虚构数据。

## 5.1 硬件与运行环境

- **操作系统**: `macOS-27.0.1-arm64-arm-64bit`
- **架构**: `arm64` (arm)
- **Python**: `3.12.12`
- **逻辑 CPU 核心数**: 8
- **总物理内存**: 16.0 GB
- **本次任务整体峰值 RSS 内存**: **1176.0 MB**
- **数据规模**: `BTCUSDT` `2026-12-13` (3,410,126 笔真实逐笔成交)

## 5.2 分阶段实测耗时与吞吐

| 阶段 | 耗时 | 处理规模 | 吞吐速率 | RSS 变化 | 峰值 RSS | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| 1_download_clean_load | 1.461 s | 3,410,126 | 2,334,743 rows/s | 199.3 → 916.8 MB | 1176.0 MB | 1 day(s), checksum_ok=True |
| 2_order_inference_and_sensitivity | 0.738 s | 3,410,126 | 4,618,264 rows/s | 917.2 → 1050.8 MB | 1176.0 MB | 448,476 inferred orders at 10ms + 7 gap sweeps |
| 3_oracle_trade_engine | 2.473 s | 86,399 | 34,937 rows/s | 1050.8 → 632.5 MB | 1176.0 MB | Modes A/B/C; DP trades=275, DP ceiling=2,689.6 bps |
| 4_causal_features_and_regimes | 1.115 s | 17,159 | 15,382 rows/s | 632.9 → 741.5 MB | 1176.0 MB | 510 columns across 12 causal windows |
| 5_labels_dynamics_hard_negatives | 2.438 s | 17,159 | 7,038 rows/s | 741.5 → 940.1 MB | 1176.0 MB | train=9305, val=3300, test=4278, purged=264 |
| 6_future_contamination_audit | 0.047 s | 72,937 | 1,555,160 rows/s | 940.1 → 932.3 MB | 1176.0 MB | PASSED=True, checked=509 features |
| 7_alpha_discovery | 10.992 s | 17,159 | 1,561 rows/s | 932.3 → 981.2 MB | 1176.0 MB | candidates=16, passed_oos=0 |
| 8_rolling_forward_discovery | 73.936 s | 17 | 0 rows/s | 981.2 → 613.0 MB | 1176.0 MB | mode=intraday_rolling_single_day, folds=17 |
| 9_event_driven_backtest_and_stress | 0.176 s | 4,278 | 24,279 rows/s | 613.3 → 635.1 MB | 1176.0 MB | stress_cases=14 |

