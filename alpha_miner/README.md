# Alpha Miner — 高频量化逐笔成交逆向分析引擎

基于 Binance 官方公开历史逐笔成交数据（`https://data.binance.vision/`）的量化微观结构逆向研究引擎。

## 核心研究原则

1. **严格三层数据隔离**：Level 1 真实逐笔成交 / Level 2 推断订单行为聚类 / Level 3 事后理论盈利订单（上限与标签）。
2. **严防未来数据泄漏**：所有特征严格采用因果网格与滞后确认，并通过自动化「未来数据污染测试」（篡改时间点 `T` 之后的全部逐笔成交，验证 `T` 时刻所有特征与信号零变化）。
3. **严格时间顺序验证**：采用 Purged & Embargoed Chronological Split，禁止随机打乱，禁止使用测试集调参，如实展示全部失败候选策略。
4. **高性能实现**：Polars + DuckDB + Parquet + NumPy + Numba JIT 前缀和、单调队列与动态规划。

## 目录结构

```text
alpha_miner/
├── configs/default.yaml          # 全参数配置
├── data/{raw,processed,features} # 原始与清洗数据分离存储
├── src/
│   ├── data_engine/              # Binance Vision 下载、校验、清洗与 DuckDB 查询
│   ├── trade_engine/             # 列式 TradeArrays 与精确时间二分查找
│   ├── order_inference/          # Level 2 推断订单聚类与间隔敏感性
│   ├── oracle_engine/            # Level 3 理论交易挖掘 (Mode A / B / C DP)
│   ├── feature_engine/           # 12窗口严格因果微观结构因子与吸收/衰竭代理
│   ├── market_state/             # 入场前10分钟动力学演化、DTW聚类与状态转移
│   ├── label_engine/             # Triple Barrier 标签、重叠权重与相似反例挖掘
│   ├── validation/               # Purged+Embargo 切分与未来数据污染审计
│   ├── alpha_discovery/          # 单因子、多因子规则搜索、LightGBM/GBDT、滚动前向验证
│   ├── backtest_engine/          # 独立事件驱动回测与压力测试
│   ├── reporting/                # 自动化 Markdown 研究报告与性能报告
│   └── utils/                    # 配置、数据结构与硬件性能追踪
├── dashboard/app.py              # 6页面 Streamlit 轻量研究工作台
├── tests/test_alpha_miner.py     # 16项单元测试（含未来数据污染测试）
└── main.py                       # 一键命令行研究流水线
```

## 快速运行

```bash
cd alpha_miner
# 1. 运行全量单元测试（含未来数据污染测试）
.venv/bin/pytest -v

# 2. 运行真实24小时历史数据完整研究流水线
.venv/bin/python main.py --symbol BTCUSDT --market futures_um --n-days 1

# 3. 运行多日滚动24小时样本外验证实验（例如最近2天）
.venv/bin/python main.py --symbol BTCUSDT --market futures_um --n-days 2

# 4. 启动 6 页面 Streamlit 研究工作台
.venv/bin/streamlit run dashboard/app.py
```
