# Alpha Miner & Alpha Miner Studio

> **News Intelligence × Multi-Factor Quantitative Research × High-Frequency Auto-Evolving Engine & L2 Paper Trading Platform**

Alpha Miner 是一个严格遵循科学实验与**零未来数据泄漏（Zero Future Leakage）**原则构建的端到端加密货币量化研究与模拟交易系统，包含两大核心子项目：

1. **`alpha_miner/`** — 逐笔成交逆向微结构研究引擎（Tick-Level Oracle Trade Mining、推断订单聚类、入场前 10 分钟订单流动力学、Triple Barrier 标签、事件驱动回测与 Streamlit 研究工作台）。
2. **`alpha_miner_studio/`** — 标准化全栈量化研究与模拟交易终端（FastAPI + SQLite WAL + Parquet 数据湖 + React 18 / TypeScript / Ant Design 5 / TradingView Lightweight Charts / Apache ECharts），完整覆盖：
   - **三层消息面情报 × 15 币种 180 天免费多源数据湖**（Binance USDT-M 永续 + Coinbase 现货 + 宏观/链上/公告衰减因子）
   - **每日买卖信号与本地两阶段黑盒路由模型**（5 类市场状态分类 → 按类型自动策略选型）
   - **L2 订单簿深度撮合与 8h 资金费率模拟盘**（支持延迟漂移、Maker 超时转 Taker 回退、15 币种 L2 流动性探测）
   - **超低费率（`0.3bp` / `1.0bp`）高频非对称盈亏比引擎**
   - **每 6 小时 10 方向并发自进化黑盒引擎（保优淘汰 + Bonferroni 多重检验护栏）+ 实盘 1 分钟实时行情买卖监控台**

---

## 核心研究原则

- **严禁未来数据泄漏**：所有特征严格基于 $T$ 时刻及之前可得数据；跨样本分割采用 Purged Time-Series Split；禁止使用含起点时间戳泄漏的指标（如 `taker_ls_5m`）；盘中模拟严格采用次根 `open[i+1]` 成交与保守的 **先止损后止盈（SL-before-TP）** 顺序。
- **诚实呈现全部实验结果**：系统不隐藏失败策略、不针对 OOS 调参、所有收益均扣除真实双边手续费与滑点。
- **安全边界（只读行情 · 无实盘资金下单）**：全部行情数据来自 100% 免费公共只读接口（Binance Public Data / Binance Futures Public REST / Coinbase Public Exchange API），**不保存任何交易所私钥、不执行真实资金自动下单**。

---

## 项目结构

```text
.
├── alpha_miner/                  # 第一阶段：逐笔成交逆向分析与 Oracle 研究引擎
│   ├── configs/                  # YAML 实验配置
│   ├── dashboard/                # Streamlit 轻量化研究工作台
│   ├── reports/                  # 自动生成的市场分析、Oracle、逆向与压力测试报告
│   ├── src/
│   │   ├── data_engine/          # Binance 历史数据下载、清洗与多源对齐
│   │   ├── order_inference/      # 连续成交聚合推断订单 (Numba)
│   │   ├── oracle_engine/        # 固定周期 / 最优出场 / DP 全局最优路径
│   │   ├── feature_engine/       # 买卖动力、CVD、价格冲击、吸收与衰竭因子
│   │   ├── market_state/         # 5-10 分钟市场动力演化与状态切换
│   │   ├── label_engine/         # Triple Barrier 与 Hard Negative 挖掘
│   │   ├── alpha_discovery/      # 单因子 IC、多因子规则与树模型发现
│   │   ├── backtest_engine/      # 事件驱动回测与成本压力测试
│   │   └── validation/           # Purged 滚动验证与未来数据污染测试
│   └── tests/                    # 逐笔引擎单元测试
│
└── alpha_miner_studio/           # 第二阶段：标准化量化研究与模拟交易平台
    ├── backend/                  # FastAPI REST API 与静态前端托管
    ├── engine/
    │   ├── data_hub/             # 15 币种免费多源数据湖下载器
    │   ├── news_intel/           # 三层消息面（宏观/加密/免费 RSS & 公告）与因果衰减
    │   ├── factors/              # 15m/1h 截面与跨所因子引擎 (Numba)
    │   ├── strategies/           # 截面中性与波段策略引擎
    │   ├── execution/            # Top-20 L2 订单簿吃穿撮合与延迟模拟
    │   ├── paper_trader/         # 实时模拟盘引擎、8h 资金费率结算与风控熔断
    │   ├── blackbox/             # 每日买卖指令 + 5 类型本地黑盒 3 模型路由
    │   └── hft/                  # 超低费率高频引擎、10 方向自进化竞技场 & 实盘 1m 监控台
    ├── frontend/                 # React 18 + TypeScript + Ant Design 5 + TradingView + ECharts
    └── tests/                    # 15 项端到端与零泄漏 pytest 套件
```

---

## 实测样本外（OOS）基准结果（严格冻结盲测）

| 模块 / 策略 | 盲测区间 | 成本假设 | OOS 均净 | 胜率 / 盈亏比 | PF | 最大回撤 | 年化夏普 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `STRAT_XS_WF_RIDGE`（15币种截面中性） | 90 天 OOS | 混合执行 ~7bp | `+52.00 bp` | — | `1.71` | `-2.85%` | — |
| `PORTFOLIO_XS_ENSEMBLE`（截面组合） | 90 天 OOS | 混合执行 ~7bp | `+33.01 bp` | — | `1.42` | `-2.54%` | — |
| `HFT_XS_2H_SNAPBACK`（低费率日内） | 90 天 OOS | `0.3bp/边` | `+1.13 bp` | 日胜率 `56.0%` | `1.11` | `-1.44%` | `+2.61` |
| `HFT_CASCADE_RUNNER`（非对称长尾） | 30 天 OOS | `0.3bp/边` | `+2.67 bp` | `42.0% / 1.49x` | — | `-5.12%` | `+1.69` |
| **`HFT_5M_WICK_ABSORB`**（5分钟插针吸收反转 · 4个月全正） | **61.5 天 OOS** | **抹茶 `0.0bp` Maker + `0.1bp`** | **`+3.13 bp`** | **`59.8%`** | — | **`-1.42%`** | **`+6.45`** |
| **`HFT_5M_XS_SNAPBACK`**（5分钟4币相对回归） | **61.5 天 OOS** | **抹茶 `0.0bp` Maker / `1.0bp` Taker** | **`+3.69 / +1.29 bp`** | **`59.0%`** | **`1.40`** | **`-0.29%`** | **`+7.63 / +2.7`** |
| **`HFT_10M_HIGH_VOL`**（10分钟高波吸收反转） | **61.5 天 OOS** | **抹茶 `1.0bp` Taker + `0.3bp`** | **`+3.79 bp`** | **`61.1%`** | — | **`-2.17%`** | **`+4.53`** |
| **10 方向保优自进化 (`CHAMP_V1_09_HIGH_EDGE_SNIPER`)** | **61.5 天 OOS** | **抹茶 `1.0bp` Taker + `0.3bp`** | **`+4.47 bp`** | **`44.5% / 1.40x`** | **`1.12`** | **`-5.90%`** | **`+1.97`** |
| **10 方向保优自进化（同模型 Maker 挂单对照）** | **61.5 天 OOS** | **抹茶 `0.0bp` Maker + `0.3bp`** | **`+6.47 bp`** | **`44.9% / 1.45x`** | **`1.18`** | **`-5.35%`** | **`+2.80`** |

> 说明：历史与样本外回测表现不代表未来实盘盈利承诺。本仓库仅用于金融市场微观结构与量化算法研究。

---

## 快速开始（Clone 即用 · 已内置历史行情与预训练模型）

> 本仓库已直接配备开箱即用的压缩历史行情与预训练模型（全部文件均 `< 45 MB`，无需 Git LFS）：
> - `alpha_miner_studio/storage/parquet/studio_master_panel_15m.parquet`（180 天 × 15 币种 15m 多因子面板，259,215 行）
> - `alpha_miner_studio/storage/parquet/studio_candles_1h.parquet`（180 天 × 15 币种 1h K 线）
> - `alpha_miner_studio/storage/parquet/hft_1m_live_master.parquet`（91.5 天 × 4 主流币 1m 高频行情，533,215 行）
> - `alpha_miner_studio/storage/studio.db` + `storage/models/`（历史实验台账、三层消息面事件、预训练黑盒模型、永久盈利策略库）
> - `alpha_miner_studio/frontend/dist/`（已预编译前端静态包，无需手动 `npm build` 即可直接访问）

### 1. 安装 Python 依赖（Python 3.11+）

```bash
git clone https://github.com/Tianyuyezi/alpha-miner-studio.git
cd alpha-miner-studio

python3 -m venv .venv
source .venv/bin/activate
pip install -e ./alpha_miner
pip install fastapi uvicorn joblib requests
```

### 2. 直接启动 Alpha Miner Studio（开箱即用，含实盘 1 分钟实时行情监控）

```bash
uvicorn backend.app:app --app-dir alpha_miner_studio --host 127.0.0.1 --port 8010
```

浏览器访问 `http://127.0.0.1:8010` 即可立即查看全部历史行情、策略回测、永久盈利策略库与实时实盘监控台！

> 如需二次开发前端（Node.js 18+）：
> ```bash
> cd alpha_miner_studio/frontend && npm install && npm run build
> ```

### 3. 运行自动化测试

```bash
# Alpha Miner Studio 15 项全量测试（含零泄漏、L2 撮合、黑盒与 10 方向自进化）
cd alpha_miner_studio
PYTHONPATH=. ../alpha_miner/.venv/bin/pytest tests/test_studio.py -v

# Alpha Miner 逐笔引擎测试
cd ../alpha_miner
.venv/bin/pytest tests/ -v
```

---

## 免责声明

本项目仅供量化研究、教学与模拟盘实验使用，不构成任何投资建议，且不包含任何真实资金自动下单模块。加密货币衍生品交易存在高波动与本金亏损风险。
