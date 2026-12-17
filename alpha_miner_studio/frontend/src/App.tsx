import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Alert,
  Badge,
  Button,
  Card,
  Col,
  Descriptions,
  Drawer,
  Empty,
  Form,
  Input,
  InputNumber,
  Layout,
  Menu,
  Modal,
  Progress,
  Radio,
  Row,
  Select,
  Space,
  Spin,
  Statistic,
  Switch,
  Table,
  Tabs,
  Tag,
  Typography,
  message,
} from "antd";
import {
  BellOutlined,
  BookOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  CloudSyncOutlined,
  ControlOutlined,
  DashboardOutlined,
  DatabaseOutlined,
  DownloadOutlined,
  ExperimentOutlined,
  FireOutlined,
  LineChartOutlined,
  PauseCircleOutlined,
  PlayCircleOutlined,
  PlusOutlined,
  RadarChartOutlined,
  ReloadOutlined,
  RobotOutlined,
  SafetyCertificateOutlined,
  SettingOutlined,
  ThunderboltOutlined,
} from "@ant-design/icons";
import { api } from "./api";
import { EChartBox } from "./components/EChartBox";
import { ChartMarker, TradingViewChart } from "./components/TradingViewChart";

const { Header, Sider, Content } = Layout;
const { Title, Text } = Typography;

const EXEC_LABELS: Record<string, string> = {
  hybrid_taker_maker_7bps: "混合执行 Taker+Maker (~7 bps)",
  taker_12bps: "纯 Taker 吃单 (12 bps)",
  vip_4bps: "VIP 费率档 (4 bps)",
};

const EXEC_SHORT: Record<string, string> = {
  hybrid_taker_maker_7bps: "Hybrid 7bp",
  taker_12bps: "Taker 12bp",
  vip_4bps: "VIP 4bp",
};

const STATUS_COLORS: Record<string, string> = {
  DRAFT: "default",
  BACKTESTED: "processing",
  OOS_PASSED: "success",
  PAPER_READY: "cyan",
  RETIRED: "error",
};

const LAYER_META: Record<string, { label: string; color: string }> = {
  MACRO_CALENDAR: { label: "宏观日历", color: "gold" },
  CRYPTO_NEWS: { label: "加密实时新闻", color: "cyan" },
  ENDOGENOUS_SHOCK: { label: "内生异动雷达", color: "magenta" },
  CUSTOM: { label: "自定义事件", color: "purple" },
};

const fmtSigned = (v: number | undefined | null, digits = 2, suffix = "") => {
  if (v === undefined || v === null || Number.isNaN(v)) return "-";
  const sign = v > 0 ? "+" : "";
  return `${sign}${v.toFixed(digits)}${suffix}`;
};

const fmtUtc = (ms: number | undefined) => {
  if (!ms) return "-";
  return new Date(ms).toISOString().replace("T", " ").slice(0, 16) + "Z";
};

const valColor = (v: number | undefined | null) =>
  v === undefined || v === null ? "#94a3b8" : v > 0 ? "#00c896" : v < 0 ? "#ff4d6a" : "#94a3b8";

export default function App() {
  const [activeTab, setActiveTab] = useState<string>("signals");
  const [execProfile, setExecProfile] = useState<string>("hybrid_taker_maker_7bps");
  const [msgApi, contextHolder] = message.useMessage();

  // ---- Page 0 (Default): Daily Signals, Historical Buy/Sell Chart & Local Black-Box ----
  const [signalSubTab, setSignalSubTab] = useState<string>("daily");
  const [dailyCapital, setDailyCapital] = useState<number>(10000);
  const [dailyExposure, setDailyExposure] = useState<number>(20);
  const [dailySignals, setDailySignals] = useState<any>(null);
  const [loadingDaily, setLoadingDaily] = useState<boolean>(false);
  const [sopDrawerOpen, setSopDrawerOpen] = useState<boolean>(false);

  const [histSymbol, setHistSymbol] = useState<string>("BTCUSDT");
  const [histDays, setHistDays] = useState<number>(90);
  const [histSource, setHistSource] = useState<string>("BLACKBOX_ROUTER");
  const [histChart, setHistChart] = useState<any>(null);
  const [loadingHist, setLoadingHist] = useState<boolean>(false);

  const [blackBox, setBlackBox] = useState<any>(null);
  const [bbThreshold, setBbThreshold] = useState<number>(0.56);
  const [trainingBb, setTrainingBb] = useState<boolean>(false);

  // ---- Page HFT: Ultra-Low-Fee High-Frequency Research + Local 6h Auto-Evolver ----
  const [hftSubTab, setHftSubTab] = useState<string>("evolver");
  const [hftData, setHftData] = useState<any>(null);
  const [loadingHft, setLoadingHft] = useState<boolean>(false);
  const [hftTier, setHftTier] = useState<string>("fee_0.3bps");
  const [hftSelectedName, setHftSelectedName] = useState<string>("HFT_CASCADE_RUNNER");
  const [hftCustomFee, setHftCustomFee] = useState<number>(0.3);
  const [hftCustomSlip, setHftCustomSlip] = useState<number>(0.2);
  const [hftSlMult, setHftSlMult] = useState<number>(0.75);
  const [hftTpMult, setHftTpMult] = useState<number>(3.2);

  const [evolverData, setEvolverData] = useState<any>(null);
  const [loadingEvolver, setLoadingEvolver] = useState<boolean>(false);
  const [evoFee, setEvoFee] = useState<number>(1.0);
  const [evoHours, setEvoHours] = useState<number>(6);
  const [evoEdge, setEvoEdge] = useState<number>(15.6);
  const [evoLiveSymbol, setEvoLiveSymbol] = useState<string>("BTCUSDT");
  const [evoLiveData, setEvoLiveData] = useState<any>(null);
  const [loadingEvoLive, setLoadingEvoLive] = useState<boolean>(false);
  const [evoLiveAuto, setEvoLiveAuto] = useState<boolean>(false);
  const [showReplayRef, setShowReplayRef] = useState<boolean>(false);
  const [liveLedgerTab, setLiveLedgerTab] = useState<string>("forward");

  // ---- Page 1: Overview ----
  const [overview, setOverview] = useState<any>(null);
  const [loadingOverview, setLoadingOverview] = useState<boolean>(true);

  // ---- Page 2: Market & News Radar ----
  const [marketSymbol, setMarketSymbol] = useState<string>("BTCUSDT");
  const [marketDays, setMarketDays] = useState<number>(90);
  const [marketData, setMarketData] = useState<any>(null);
  const [loadingMarket, setLoadingMarket] = useState<boolean>(false);
  const [newsLayer, setNewsLayer] = useState<string>("ALL");
  const [newsList, setNewsList] = useState<any[]>([]);
  const [eventDrawerOpen, setEventDrawerOpen] = useState<boolean>(false);
  const [eventImpact, setEventImpact] = useState<any>(null);
  const [loadingImpact, setLoadingImpact] = useState<boolean>(false);
  const [addNewsOpen, setAddNewsOpen] = useState<boolean>(false);
  const [newsForm] = Form.useForm();

  // ---- Page 3: Strategy Registry ----
  const [registryFilterExec, setRegistryFilterExec] = useState<string>("ALL");

  // ---- Page 4: Backtest & Stress Lab ----
  const [selectedStrategyId, setSelectedStrategyId] = useState<string>("");
  const [strategyDetail, setStrategyDetail] = useState<any>(null);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [tradeDrawerOpen, setTradeDrawerOpen] = useState<boolean>(false);
  const [selectedTrade, setSelectedTrade] = useState<any>(null);
  const [tradeContext, setTradeContext] = useState<any>(null);
  const [loadingTradeCtx, setLoadingTradeCtx] = useState<boolean>(false);
  const [tradeFilterSym, setTradeFilterSym] = useState<string>("ALL");

  // ---- Page 5: Data Lake & Jobs ----
  const [catalogData, setCatalogData] = useState<any>({ catalog: [], experiments: [] });
  const [catalogSymFilter, setCatalogSymFilter] = useState<string>("ALL");
  const [jobs, setJobs] = useState<any[]>([]);

  // ---- Page 6: Phase 2 Real-Time Paper Trading & L2 Execution Audit ----
  const [paperState, setPaperState] = useState<any>(null);
  const [loadingPaper, setLoadingPaper] = useState<boolean>(false);
  const [paperCfgOpen, setPaperCfgOpen] = useState<boolean>(false);
  const [paperCfgForm] = Form.useForm();
  const [paperSubTab, setPaperSubTab] = useState<string>("desk");
  const [l2Probe, setL2Probe] = useState<any>(null);
  const [l2Notional, setL2Notional] = useState<number>(2000);
  const [l2Latency, setL2Latency] = useState<number>(250);
  const [loadingProbe, setLoadingProbe] = useState<boolean>(false);

  const loadOverview = useCallback(
    async (prof: string) => {
      setLoadingOverview(true);
      try {
        const res = await api.getOverview(prof);
        setOverview(res);
        if (res?.strategies?.length && !selectedStrategyId) {
          setSelectedStrategyId(res.strategies[0].strategy_id);
        }
      } catch (e: any) {
        msgApi.error(`加载总览失败: ${e.message}`);
      } finally {
        setLoadingOverview(false);
      }
    },
    [msgApi, selectedStrategyId]
  );

  const loadMarket = useCallback(
    async (sym: string, days: number) => {
      setLoadingMarket(true);
      try {
        const res = await api.getCandles(sym, days);
        setMarketData(res);
      } catch (e: any) {
        msgApi.error(`加载行情失败: ${e.message}`);
      } finally {
        setLoadingMarket(false);
      }
    },
    [msgApi]
  );

  const loadNews = useCallback(
    async (layer: string) => {
      try {
        const res = await api.getNews(layer === "ALL" ? undefined : layer);
        setNewsList(res.events || []);
      } catch (e: any) {
        msgApi.error(`加载消息列表失败: ${e.message}`);
      }
    },
    [msgApi]
  );

  const loadStrategyDetail = useCallback(
    async (sid: string) => {
      if (!sid) return;
      setLoadingDetail(true);
      try {
        const res = await api.getStrategyDetail(sid);
        setStrategyDetail(res);
      } catch (e: any) {
        msgApi.error(`加载策略明细失败: ${e.message}`);
      } finally {
        setLoadingDetail(false);
      }
    },
    [msgApi]
  );

  const loadCatalogAndJobs = useCallback(async () => {
    try {
      const [cat, jb] = await Promise.all([api.getCatalog(), api.getJobs()]);
      setCatalogData(cat);
      setJobs(jb.jobs || []);
    } catch (e: any) {
      msgApi.error(`加载数据目录失败: ${e.message}`);
    }
  }, [msgApi]);

  const loadPaperState = useCallback(async () => {
    setLoadingPaper(true);
    try {
      const res = await api.getPaperState();
      setPaperState(res);
    } catch (e: any) {
      msgApi.error(`加载模拟盘状态失败: ${e.message}`);
    } finally {
      setLoadingPaper(false);
    }
  }, [msgApi]);

  const loadL2Probe = useCallback(
    async (notional = l2Notional, latency = l2Latency) => {
      setLoadingProbe(true);
      try {
        const res = await api.probeL2Liquidity(notional, latency);
        setL2Probe(res);
      } catch (e: any) {
        msgApi.error(`L2 盘口探测失败: ${e.message}`);
      } finally {
        setLoadingProbe(false);
      }
    },
    [l2Notional, l2Latency, msgApi]
  );

  const loadDailySignals = useCallback(
    async (cap = dailyCapital, expPct = dailyExposure) => {
      setLoadingDaily(true);
      try {
        const res = await api.getDailySignals(cap, expPct);
        setDailySignals(res);
      } catch (e: any) {
        msgApi.error(`加载今日买卖建议失败: ${e.message}`);
      } finally {
        setLoadingDaily(false);
      }
    },
    [dailyCapital, dailyExposure, msgApi]
  );

  const loadHistoryChart = useCallback(
    async (sym = histSymbol, days = histDays, src = histSource) => {
      setLoadingHist(true);
      try {
        const res = await api.getHistoryBuySellChart(sym, days, src);
        setHistChart(res);
      } catch (e: any) {
        msgApi.error(`加载历史买卖点图失败: ${e.message}`);
      } finally {
        setLoadingHist(false);
      }
    },
    [histSymbol, histDays, histSource, msgApi]
  );

  const loadBlackBox = useCallback(async () => {
    try {
      const res = await api.getBlackBoxSummary();
      setBlackBox(res);
    } catch (e: any) {
      msgApi.error(`加载本地黑盒模型失败: ${e.message}`);
    }
  }, [msgApi]);

  const loadEvoLive = useCallback(
    async (sym = evoLiveSymbol, refresh = false) => {
      setLoadingEvoLive(true);
      try {
        const res = await api.getHftEvolverLive(sym, refresh);
        setEvoLiveData(res);
      } catch (e: any) {
        msgApi.error(`拉取实盘 1 分钟行情失败: ${e.message}`);
      } finally {
        setLoadingEvoLive(false);
      }
    },
    [evoLiveSymbol, msgApi]
  );

  const loadHft = useCallback(async () => {
    setLoadingHft(true);
    try {
      const [hRes, eRes, lvRes] = await Promise.all([
        api.getHftSummary(),
        api.getHftEvolverStatus(),
        api.getHftEvolverLive(evoLiveSymbol, false),
      ]);
      setHftData(hRes);
      setEvolverData(eRes);
      setEvoLiveData(lvRes);
    } catch (e: any) {
      msgApi.error(`加载高频研究模型失败: ${e.message}`);
    } finally {
      setLoadingHft(false);
    }
  }, [evoLiveSymbol, msgApi]);

  const handleEvoLiveTick = async () => {
    setLoadingEvoLive(true);
    try {
      const slip = evoFee >= 1.0 ? 0.3 : 0.2;
      const res = await api.tickHftEvolverLive(evoLiveSymbol, evoFee, slip);
      setEvoLiveData(res);
      const summaryTxt = (res.tick_actions || []).slice(0, 2).join(" | ");
      msgApi.success(summaryTxt || "前向示范模拟巡检完成");
    } catch (e: any) {
      msgApi.error(`前向模拟撮合失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleEvoLiveDaemonToggle = async (start: boolean) => {
    setLoadingEvoLive(true);
    try {
      const slip = evoFee >= 1.0 ? 0.3 : 0.2;
      const res = start
        ? await api.startHftLiveDaemon(evoLiveSymbol, evoFee, slip)
        : await api.stopHftLiveDaemon(evoLiveSymbol);
      setEvoLiveData(res);
      if (start) setEvoLiveAuto(true);
      msgApi.success(start ? "24/7 前向示范模拟守护已启动（每 60s 实时采集并前向记账）" : "24/7 前向示范模拟守护已暂停");
    } catch (e: any) {
      msgApi.error(`切换前向守护失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleSyncLiveData = async () => {
    setLoadingEvolver(true);
    try {
      const res = await api.syncHftLiveTrainingData();
      msgApi.success(res.note || `同步完成 (+${res.added_rows} 条 1m K线)`);
      loadHft();
    } catch (e: any) {
      msgApi.error(`增量同步实时训练库失败: ${e.message}`);
    } finally {
      setLoadingEvolver(false);
    }
  };

  const handleSelectVaultStrategy = async (vaultId: string, strategyName: string) => {
    setLoadingEvoLive(true);
    try {
      const res = await api.selectHftVaultStrategy(vaultId, evoLiveSymbol);
      setEvoLiveData(res);
      msgApi.success(`已聚焦主图视图并纳入并行监控：${strategyName}`);
    } catch (e: any) {
      msgApi.error(`切换策略失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleToggleVaultStrategy = async (vaultId: string, enabled: boolean, strategyName: string) => {
    setLoadingEvoLive(true);
    try {
      const res = await api.toggleHftVaultStrategy(vaultId, enabled, evoLiveSymbol);
      setEvoLiveData(res);
      msgApi.success(enabled ? `已加入多策略并行运行：${strategyName}` : `已从并行运行中停用：${strategyName}`);
    } catch (e: any) {
      msgApi.error(`切换并行状态失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleRefreshVault5m = async () => {
    setLoadingEvoLive(true);
    try {
      await api.refreshHftVault5m();
      const lv = await api.getHftEvolverLive(evoLiveSymbol, false);
      setEvoLiveData(lv);
      msgApi.success("已基于最新实时 1m 数据湖刷新 5m/10m 策略库成绩（历史已存策略完整保留）");
    } catch (e: any) {
      msgApi.error(`刷新策略库失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleEvoLiveClose = async (pid: string) => {
    setLoadingEvoLive(true);
    try {
      const res = await api.closeHftEvolverLivePos(pid, evoLiveSymbol);
      setEvoLiveData(res);
      msgApi.success(`已平仓 ${pid}`);
    } catch (e: any) {
      msgApi.error(`平仓失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleEvoLiveReset = async () => {
    setLoadingEvoLive(true);
    try {
      const slip = evoFee >= 1.0 ? 0.3 : 0.2;
      const res = await api.resetHftEvolverLive(evoLiveSymbol, evoFee, slip);
      setEvoLiveData(res);
      msgApi.info("已重置示范模拟前向账户 ($10,000)");
    } catch (e: any) {
      msgApi.error(`重置失败: ${e.message}`);
    } finally {
      setLoadingEvoLive(false);
    }
  };

  const handleEvolverToggle = async (start: boolean) => {
    setLoadingEvolver(true);
    try {
      const res = start ? await api.startHftEvolver(evoFee, evoHours) : await api.stopHftEvolver();
      setEvolverData(res);
      msgApi.success(start ? `本地每 ${evoHours}h 自动进化守护进程已启动` : "本地自动进化守护进程已暂停");
    } catch (e: any) {
      msgApi.error(`进化守护操作失败: ${e.message}`);
    } finally {
      setLoadingEvolver(false);
    }
  };

  const handleEvolverRunNow = async () => {
    setLoadingEvolver(true);
    try {
      const slip = evoFee >= 1.0 ? 0.3 : 0.2;
      const res = await api.runHftEvolverNow({
        fee_oneway_bps: evoFee,
        slip_oneway_bps: slip,
        retrain_hours: evoHours,
        edge_threshold_bps: evoEdge,
        max_dd_veto_pct: 6.0,
      });
      setEvolverData(res);
      loadEvoLive(evoLiveSymbol, false);
      msgApi.success(`抹茶 ${evoFee}bp 费率 10 方向进化验证完成 (${res.summary?.elapsed_seconds}s)`);
    } catch (e: any) {
      msgApi.error(`执行进化训练失败: ${e.message}`);
    } finally {
      setLoadingEvolver(false);
    }
  };

  const handleRunHftCustom = async () => {
    setLoadingHft(true);
    try {
      const res = await api.runHftCustom({
        fee_oneway_bps: hftCustomFee,
        slip_oneway_bps: hftCustomSlip,
        sl_mult: hftSlMult,
        tp_mult: hftTpMult,
      });
      setHftData(res);
      setHftTier("custom");
      msgApi.success(`高频模型重跑完成 (${res.elapsed_seconds}s · 单边费率 ${hftCustomFee}bp + 滑点 ${hftCustomSlip}bp)`);
    } catch (e: any) {
      msgApi.error(`重跑高频模型失败: ${e.message}`);
    } finally {
      setLoadingHft(false);
    }
  };

  const handleRetrainBlackBox = async () => {
    setTrainingBb(true);
    try {
      const res = await api.trainBlackBox(bbThreshold, 24);
      setBlackBox(res);
      msgApi.success(`本地 3 模型黑盒集成重训完成 (${res.elapsed_seconds}s)，已刷新今日买卖建议与历史标注！`);
      loadDailySignals(dailyCapital, dailyExposure);
      loadHistoryChart(histSymbol, histDays, histSource);
    } catch (e: any) {
      msgApi.error(`黑盒模型训练失败: ${e.message}`);
    } finally {
      setTrainingBb(false);
    }
  };

  const handleBrowserNotifyTest = () => {
    const buys = (dailySignals?.signals || []).filter((s: any) => s.action === "BUY").map((s: any) => s.symbol).join("/");
    const sells = (dailySignals?.signals || []).filter((s: any) => s.action === "SELL").map((s: any) => s.symbol).join("/");
    const body = `今日建议做多: ${buys || "无"} | 建议做空: ${sells || "无"}`;
    if (typeof window !== "undefined" && "Notification" in window) {
      if (Notification.permission === "granted") {
        new Notification("Alpha Miner 每日买卖提醒", { body });
        msgApi.success(`已推送桌面买卖提醒: ${body}`);
      } else if (Notification.permission !== "denied") {
        Notification.requestPermission().then((p) => {
          if (p === "granted") {
            new Notification("Alpha Miner 每日买卖提醒", { body });
          }
          msgApi.info(`买卖提醒已触发: ${body}`);
        });
      } else {
        msgApi.info(`当前买入/卖出提醒: ${body}`);
      }
    } else {
      msgApi.info(`当前买入/卖出提醒: ${body}`);
    }
  };

  const handleExportSignalsJson = () => {
    if (!dailySignals) return;
    const blob = new Blob([JSON.stringify(dailySignals, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `alpha_miner_daily_signals_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    msgApi.success("已导出今日交易指令单 JSON");
  };

  useEffect(() => {
    loadOverview(execProfile);
  }, [execProfile, loadOverview]);

  useEffect(() => {
    if (activeTab === "signals") {
      loadDailySignals(dailyCapital, dailyExposure);
      loadHistoryChart(histSymbol, histDays, histSource);
      loadBlackBox();
    } else if (activeTab === "hft") {
      if (!hftData) loadHft();
    } else if (activeTab === "market") {
      loadMarket(marketSymbol, marketDays);
      loadNews(newsLayer);
    } else if (activeTab === "backtest" && selectedStrategyId) {
      loadStrategyDetail(selectedStrategyId);
    } else if (activeTab === "data") {
      loadCatalogAndJobs();
    } else if (activeTab === "paper") {
      loadPaperState();
      if (!l2Probe) loadL2Probe(l2Notional, l2Latency);
    }
  }, [activeTab, marketSymbol, marketDays, newsLayer, selectedStrategyId, loadMarket, loadNews, loadStrategyDetail, loadCatalogAndJobs, loadPaperState, loadL2Probe, l2Probe, l2Notional, l2Latency, loadDailySignals, loadHistoryChart, loadBlackBox, dailyCapital, dailyExposure, histSymbol, histDays, histSource]);

  // Auto-refresh Live 1m HFT Evolver Monitor every 15s when enabled
  useEffect(() => {
    if (activeTab !== "hft" || !evoLiveAuto) return;
    const t = setInterval(() => {
      api.getHftEvolverLive(evoLiveSymbol, true).then(setEvoLiveData).catch(() => {});
    }, 15000);
    return () => clearInterval(t);
  }, [activeTab, evoLiveAuto, evoLiveSymbol]);

  // Reload live 1m K-line when switching HFT live coin
  useEffect(() => {
    if (activeTab === "hft" && hftData) {
      loadEvoLive(evoLiveSymbol, false);
    }
  }, [activeTab, evoLiveSymbol, hftData, loadEvoLive]);

  // Auto-refresh Paper Trading page every 10s when live daemon is running
  useEffect(() => {
    if (activeTab !== "paper" || !paperState?.account?.is_running) return;
    const t = setInterval(() => {
      api.getPaperState().then(setPaperState).catch(() => {});
    }, 10000);
    return () => clearInterval(t);
  }, [activeTab, paperState?.account?.is_running]);

  // Auto-poll jobs while any job is active
  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === "QUEUED" || j.status === "RUNNING");
    if (!hasActive) return;
    const t = setInterval(async () => {
      try {
        const jb = await api.getJobs();
        const nextJobs = jb.jobs || [];
        setJobs(nextJobs);
        const stillActive = nextJobs.some((j: any) => j.status === "QUEUED" || j.status === "RUNNING");
        if (!stillActive) {
          loadOverview(execProfile);
          loadCatalogAndJobs();
          if (activeTab === "market") loadNews(newsLayer);
        }
      } catch {
        // ignore transient poll error
      }
    }, 2500);
    return () => clearInterval(t);
  }, [jobs, execProfile, activeTab, newsLayer, loadOverview, loadCatalogAndJobs, loadNews]);

  const openEventImpact = async (ev: any) => {
    setEventDrawerOpen(true);
    setLoadingImpact(true);
    try {
      const sym = ev.symbols && ev.symbols !== "ALL" && !ev.symbols.includes(",") ? ev.symbols : marketSymbol || "BTCUSDT";
      const res = await api.getEventImpact(ev.event_id, sym);
      setEventImpact(res);
    } catch (e: any) {
      msgApi.error(`加载事件冲击分析失败: ${e.message}`);
    } finally {
      setLoadingImpact(false);
    }
  };

  const openTradeReplay = async (trade: any) => {
    setSelectedTrade(trade);
    setTradeDrawerOpen(true);
    setLoadingTradeCtx(true);
    try {
      const res = await api.getTradeContext(trade.symbol, trade.entry_time, trade.exit_time);
      setTradeContext(res);
    } catch (e: any) {
      msgApi.error(`加载成交回放上下文失败: ${e.message}`);
    } finally {
      setLoadingTradeCtx(false);
    }
  };

  const handleStatusChange = async (strategyId: string, newStatus: string) => {
    try {
      await api.patchStrategyStatus(strategyId, newStatus);
      msgApi.success(`策略状态已更新为 ${newStatus}`);
      loadOverview(execProfile);
      if (selectedStrategyId === strategyId) {
        loadStrategyDetail(strategyId);
      }
    } catch (e: any) {
      msgApi.error(`更新状态失败: ${e.message}`);
    }
  };

  const handleRunJob = async (jobType: "REFRESH_NEWS" | "RUN_EXPERIMENT") => {
    try {
      const res = await api.runJob(jobType);
      msgApi.info(`后台任务 ${res.job_id} (${jobType}) 已启动`);
      const jb = await api.getJobs();
      setJobs(jb.jobs || []);
    } catch (e: any) {
      msgApi.error(`启动任务失败: ${e.message}`);
    }
  };

  const handleCreateNews = async (values: any) => {
    try {
      await api.addNews({
        ...values,
        forecast_val: values.forecast_val ?? null,
        actual_val: values.actual_val ?? null,
      });
      msgApi.success("自定义事件已写入 SQLite 情报库");
      setAddNewsOpen(false);
      newsForm.resetFields();
      loadNews(newsLayer);
      loadOverview(execProfile);
    } catch (e: any) {
      msgApi.error(`添加事件失败: ${e.message}`);
    }
  };

  const handlePaperAction = async (action: "start" | "stop" | "tick" | "reset") => {
    setLoadingPaper(true);
    try {
      const fn =
        action === "start"
          ? api.startPaper
          : action === "stop"
          ? api.stopPaper
          : action === "tick"
          ? api.tickPaper
          : api.resetPaper;
      const res = await fn();
      setPaperState(res);
      const label = { start: "24/7 模拟盘已启动", stop: "模拟盘已暂停", tick: "已完成一轮实时行情扫描与模拟撮合", reset: "模拟账户已重置为 $10,000" }[action];
      msgApi.success(label);
    } catch (e: any) {
      msgApi.error(`模拟盘操作失败: ${e.message}`);
    } finally {
      setLoadingPaper(false);
    }
  };

  const handleManualClosePaper = async (positionId: string) => {
    setLoadingPaper(true);
    try {
      const res = await api.closePaperPosition(positionId);
      setPaperState(res);
      msgApi.success("已完成模拟市价平仓");
    } catch (e: any) {
      msgApi.error(`平仓失败: ${e.message}`);
    } finally {
      setLoadingPaper(false);
    }
  };

  const handleSavePaperCfg = async (values: any) => {
    try {
      const res = await api.updatePaperConfig(values);
      setPaperState(res);
      setPaperCfgOpen(false);
      msgApi.success("模拟盘风控与 L2 撮合配置已保存");
    } catch (e: any) {
      msgApi.error(`保存配置失败: ${e.message}`);
    }
  };

  const handleRunReplayVerify = async (steps = 12) => {
    setLoadingPaper(true);
    try {
      const res = await api.runPaperReplayVerify(steps);
      setPaperState(res);
      msgApi.success(`已完成 ${steps} 周期 (${steps * 2}天) L2 盘口撮合 + 8h 资金费全链路演练！`);
    } catch (e: any) {
      msgApi.error(`回放演练失败: ${e.message}`);
    } finally {
      setLoadingPaper(false);
    }
  };

  const exp = overview?.experiment;
  const strategies: any[] = overview?.strategies || [];
  const allStrategies: any[] = overview?.all_strategies || [];

  // Best strategy in current profile for KPI display
  const bestStrat = useMemo(() => {
    if (!strategies.length) return null;
    return [...strategies].sort((a, b) => (b.oos_avg_net_bps || -999) - (a.oos_avg_net_bps || -999))[0];
  }, [strategies]);

  // ---- ECharts Option: 3-Execution-Tier Equity Curve Overlay ----
  const overviewEquityOption = useMemo(() => {
    const curves = overview?.curves_by_profile || {};
    const defs = [
      { key: "vip_4bps", name: "VIP 4bps 组合净值", color: "#38bdf8" },
      { key: "hybrid_taker_maker_7bps", name: "Hybrid 7bps 组合净值", color: "#00c896" },
      { key: "taker_12bps", name: "纯 Taker 12bps 组合净值", color: "#f59e0b" },
    ];
    const series: any[] = [];
    let xDates: string[] = [];
    for (const d of defs) {
      const c = curves[d.key]?.equity_curve || [];
      if (c.length > xDates.length) {
        xDates = c.map((p: any) => p.date_utc?.slice(5, 16) || "");
      }
      if (c.length > 0) {
        series.push({
          name: `${d.name} (${fmtSigned(curves[d.key]?.oos_return_pct, 2, "%")})`,
          type: "line",
          showSymbol: false,
          smooth: false,
          lineStyle: { width: d.key === execProfile ? 2.5 : 1.5, color: d.color },
          itemStyle: { color: d.color },
          data: c.map((p: any) => p.equity_usd),
        });
      }
    }
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, type: "scroll", textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 62, right: 20, top: 46, bottom: 28 },
      xAxis: { type: "category", data: xDates, axisLine: { lineStyle: { color: "#334155" } }, axisLabel: { color: "#94a3b8", fontSize: 10 } },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" },
        splitLine: { lineStyle: { color: "rgba(30,41,59,0.7)" } },
      },
      series,
    };
  }, [overview, execProfile]);

  // ---- ECharts Option: Monthly 90d OOS Breakdown across Strategies ----
  const monthlyOosOption = useMemo(() => {
    const core = strategies.filter((s) => !s.name.startsWith("PORTFOLIO"));
    const months = Array.from(
      new Set(core.flatMap((s) => (s.metrics?.monthly_oos || []).map((m: any) => m.month)))
    ).sort();
    const palette = ["#00c896", "#38bdf8", "#f59e0b", "#a78bfa"];
    const series = core.map((s, idx) => {
      const mMap = new Map((s.metrics?.monthly_oos || []).map((m: any) => [m.month, m.avg_net_bps]));
      return {
        name: s.name.replace("STRAT_", ""),
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette[idx % palette.length], borderRadius: [3, 3, 0, 0] },
        data: months.map((mo) => Number(mMap.get(mo) ?? 0)),
      };
    });
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, type: "scroll", textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 54, right: 16, top: 46, bottom: 28 },
      xAxis: { type: "category", data: months, axisLine: { lineStyle: { color: "#334155" } }, axisLabel: { color: "#94a3b8", fontSize: 11 } },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value} bp" },
        splitLine: { lineStyle: { color: "rgba(30,41,59,0.7)" } },
      },
      series,
    };
  }, [strategies]);

  // ---- ECharts Option: Market Sub-Panel (Basis / Funding / Event Decay) ----
  const marketSubOption = useMemo(() => {
    const c = marketData?.candles || [];
    const x = c.map((r: any) => new Date(r.time * 1000).toISOString().slice(5, 16).replace("T", " "));
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 50, right: 50, top: 32, bottom: 24 },
      xAxis: { type: "category", data: x, axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: [
        { type: "value", name: "bps", nameTextStyle: { color: "#64748b", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.6)" } } },
        { type: "value", name: "Event Decay", nameTextStyle: { color: "#64748b", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { show: false } },
      ],
      series: [
        { name: "永续溢价(bps)", type: "line", showSymbol: false, lineStyle: { width: 1.4, color: "#38bdf8" }, data: c.map((r: any) => r.perp_prem_bps) },
        { name: "资金费率(bps)", type: "line", showSymbol: false, lineStyle: { width: 1.4, color: "#f59e0b" }, data: c.map((r: any) => r.funding_rate_bps) },
        { name: "Coinbase溢价(bps)", type: "line", showSymbol: false, lineStyle: { width: 1.2, color: "#a78bfa" }, data: c.map((r: any) => r.cb_prem_bps) },
        { name: "消息衰减分", type: "bar", yAxisIndex: 1, itemStyle: { color: "rgba(0, 200, 150, 0.45)" }, data: c.map((r: any) => r.event_decay_score) },
      ],
    };
  }, [marketData]);

  // ---- ECharts Option: Event Impact (-24h -> +48h) ----
  const eventImpactOption = useMemo(() => {
    const win = eventImpact?.window || [];
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 52, right: 48, top: 34, bottom: 26 },
      xAxis: { type: "category", data: win.map((w: any) => `${w.rel_hours >= 0 ? "+" : ""}${w.rel_hours}h`), axisLabel: { color: "#94a3b8", fontSize: 10 } },
      yAxis: [
        { type: "value", name: "相对涨跌(bps)", axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.6)" } } },
        { type: "value", name: "消息衰减", axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { show: false } },
      ],
      series: [
        {
          name: "事件后累计涨跌(bps)",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#00c896" },
          areaStyle: { color: "rgba(0, 200, 150, 0.12)" },
          data: win.map((w: any) => w.ret_from_event_bps),
        },
        { name: "永续溢价(bps)", type: "line", showSymbol: false, lineStyle: { width: 1.3, color: "#38bdf8" }, data: win.map((w: any) => w.perp_prem_bps) },
        { name: "事件衰减分", type: "bar", yAxisIndex: 1, itemStyle: { color: "rgba(245, 158, 11, 0.45)" }, data: win.map((w: any) => w.event_decay_score) },
      ],
    };
  }, [eventImpact]);

  // ---- ECharts Option: Single Strategy Equity + Drawdown ----
  const detailEquityOption = useMemo(() => {
    const eq = strategyDetail?.equity_curve || [];
    const x = eq.map((p: any) => p.date_utc?.slice(5, 16) || "");
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 60, right: 74, top: 42, bottom: 32 },
      xAxis: { type: "category", data: x, axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: [
        { type: "value", scale: true, name: "净值($)", axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } } },
        { type: "value", inverse: true, name: "回撤(%)", axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "-{value}%" }, splitLine: { show: false } },
      ],
      series: [
        { name: "账户净值($)", type: "line", showSymbol: false, lineStyle: { width: 2.2, color: "#00c896" }, data: eq.map((p: any) => p.equity_usd) },
        {
          name: "回撤(%)",
          type: "line",
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { width: 1.2, color: "#ff4d6a" },
          areaStyle: { color: "rgba(255, 77, 106, 0.16)" },
          data: eq.map((p: any) => p.drawdown_pct),
        },
      ],
    };
  }, [strategyDetail]);

  // ---- ECharts Option: Phase 2 Paper Trading Live Equity Curve ----
  const paperEquityOption = useMemo(() => {
    const snaps: any[] = paperState?.snapshots || [];
    const x = snaps.map((s) => (s.ts_utc ? s.ts_utc.slice(5, 16).replace("T", " ") : ""));
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 62, right: 62, top: 46, bottom: 28 },
      xAxis: { type: "category", data: x, axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: [
        { type: "value", scale: true, name: "USD", nameTextStyle: { color: "#64748b", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } } },
        { type: "value", inverse: true, name: "DD%", nameTextStyle: { color: "#64748b", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "-{value}%" }, splitLine: { show: false } },
      ],
      series: [
        { name: "模拟总权益($)", type: "line", showSymbol: snaps.length < 15, lineStyle: { width: 2.2, color: "#00c896" }, data: snaps.map((s) => s.equity_usd) },
        { name: "实时回撤(%)", type: "line", yAxisIndex: 1, showSymbol: false, lineStyle: { width: 1.2, color: "#ff4d6a" }, areaStyle: { color: "rgba(255,77,106,0.16)" }, data: snaps.map((s) => s.drawdown_pct) },
      ],
    };
  }, [paperState]);

  // ---- ECharts Option: 15-Coin L2 Spread & Sweep Impact Probe ----
  const l2ProbeOption = useMemo(() => {
    const rows: any[] = l2Probe?.rows || [];
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 52, right: 20, top: 42, bottom: 32 },
      xAxis: { type: "category", data: rows.map((r) => r.symbol.replace("USDT", "")), axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: { type: "value", axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value} bp" }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } } },
      series: [
        { name: "买卖价差(bps)", type: "bar", barMaxWidth: 16, itemStyle: { color: "#38bdf8", borderRadius: [3, 3, 0, 0] }, data: rows.map((r) => r.spread_bps) },
        { name: "L2吃穿冲击(bps)", type: "bar", barMaxWidth: 16, itemStyle: { color: "#f59e0b", borderRadius: [3, 3, 0, 0] }, data: rows.map((r) => r.avg_impact_bps) },
      ],
    };
  }, [l2Probe]);

  // ---- ECharts Option: Black-Box Top Feature Importances ----
  const bbFeatImpOption = useMemo(() => {
    const fis: any[] = (blackBox?.feature_importances || []).slice(0, 12).reverse();
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      grid: { left: 130, right: 26, top: 14, bottom: 26 },
      xAxis: { type: "value", axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } } },
      yAxis: { type: "category", data: fis.map((f) => f.feature), axisLabel: { color: "#cbd5e1", fontSize: 11 }, axisLine: { lineStyle: { color: "#334155" } } },
      series: [
        {
          name: "黑盒特征重要度",
          type: "bar",
          barMaxWidth: 14,
          itemStyle: { color: "#a78bfa", borderRadius: [0, 3, 3, 0] },
          data: fis.map((f) => f.importance),
        },
      ],
    };
  }, [blackBox]);

  // ---- ECharts Option: Black-Box 90d OOS Neutral Equity Curve ----
  const bbOosEquityOption = useMemo(() => {
    const eq: any[] = blackBox?.oos_equity_curve || [];
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 60, right: 56, top: 42, bottom: 26 },
      xAxis: { type: "category", data: eq.map((p) => p.date_utc?.slice(5) || ""), axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: [
        { type: "value", scale: true, name: "USD", nameTextStyle: { color: "#64748b", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" }, splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } } },
        { type: "value", inverse: true, name: "DD%", nameTextStyle: { color: "#64748b", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "-{value}%" }, splitLine: { show: false } },
      ],
      series: [
        { name: "黑盒模型 90d OOS 净值($)", type: "line", showSymbol: false, lineStyle: { width: 2.2, color: "#00c896" }, data: eq.map((p) => p.equity_usd) },
        { name: "回撤(%)", type: "line", yAxisIndex: 1, showSymbol: false, lineStyle: { width: 1.2, color: "#ff4d6a" }, areaStyle: { color: "rgba(255,77,106,0.16)" }, data: eq.map((p) => p.drawdown_pct) },
      ],
    };
  }, [blackBox]);

  // ---- HFT Selected Strategy & 3-Fee-Tier Comparison Charts ----
  const hftTierRows: any[] = hftData?.results_by_tier?.[hftTier] || hftData?.results_by_tier?.["fee_0.3bps"] || [];
  const hftActiveStrat = useMemo(
    () => hftTierRows.find((r) => r.name === hftSelectedName) || hftTierRows[0] || null,
    [hftTierRows, hftSelectedName]
  );

  const hftTierCompareOption = useMemo(() => {
    const byTier = hftData?.results_by_tier || {};
    const defs = [
      { key: "custom", name: `自定义 (${hftCustomFee}bp)`, color: "#a78bfa" },
      { key: "fee_0.3bps", name: "十万分之3 (0.3bp/边)", color: "#00c896" },
      { key: "fee_1.0bps", name: "万分之1 (1.0bp/边)", color: "#38bdf8" },
      { key: "fee_5.0bps_ref", name: "万分之5 (散户对照)", color: "#ff4d6a" },
    ];
    let xDates: string[] = [];
    const series: any[] = [];
    for (const d of defs) {
      const list = byTier[d.key];
      if (!list) continue;
      const rec = list.find((r: any) => r.name === hftSelectedName) || list[0];
      const curve = rec?.daily_curve || [];
      if (curve.length > xDates.length) {
        xDates = curve.map((p: any) => p.date?.slice(5) || "");
      }
      if (curve.length > 0) {
        series.push({
          name: `${d.name} (${fmtSigned(rec.return_oos_pct, 2, "%")})`,
          type: "line",
          showSymbol: false,
          lineStyle: { width: d.key === hftTier ? 2.6 : 1.5, color: d.color },
          itemStyle: { color: d.color },
          data: curve.map((p: any) => p.equity_usd),
        });
      }
    }
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, type: "scroll", textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 62, right: 20, top: 44, bottom: 26 },
      xAxis: { type: "category", data: xDates, axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" },
        splitLine: { lineStyle: { color: "rgba(30,41,59,0.7)" } },
      },
      series,
    };
  }, [hftData, hftSelectedName, hftTier, hftCustomFee]);

  const hftDailyPnlOption = useMemo(() => {
    const curve: any[] = hftActiveStrat?.daily_curve || [];
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      grid: { left: 56, right: 16, top: 28, bottom: 26 },
      xAxis: { type: "category", data: curve.map((p) => p.date?.slice(5) || ""), axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" },
        splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } },
      },
      series: [
        {
          name: "单日净盈亏($)",
          type: "bar",
          barMaxWidth: 16,
          data: curve.map((p) => ({
            value: p.day_pnl_usd,
            itemStyle: { color: p.day_pnl_usd >= 0 ? "#00c896" : "#ff4d6a", borderRadius: p.day_pnl_usd >= 0 ? [3, 3, 0, 0] : [0, 0, 3, 3] },
          })),
        },
      ],
    };
  }, [hftActiveStrat]);

  const evolverEquityOption = useMemo(() => {
    const evoC: any[] = evolverData?.summary?.evolving_oos?.daily_curve || [];
    const stC: any[] = evolverData?.summary?.static_oos?.daily_curve || [];
    const xDates = Array.from(new Set([...evoC.map((p) => p.date), ...stC.map((p) => p.date)])).sort();
    const evoMap = new Map(evoC.map((p) => [p.date, p.equity_usd]));
    const stMap = new Map(stC.map((p) => [p.date, p.equity_usd]));
    let lastE = 10000;
    let lastS = 10000;
    const eVals = xDates.map((d) => {
      if (evoMap.has(d)) lastE = Number(evoMap.get(d));
      return lastE;
    });
    const sVals = xDates.map((d) => {
      if (stMap.has(d)) lastS = Number(stMap.get(d));
      return lastS;
    });
    const eRet = evolverData?.summary?.evolving_oos?.return_pct;
    const sRet = evolverData?.summary?.static_oos?.return_pct;
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      legend: { top: 2, type: "scroll", textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 62, right: 20, top: 44, bottom: 26 },
      xAxis: { type: "category", data: xDates.map((d) => d.slice(5)), axisLabel: { color: "#94a3b8", fontSize: 10 }, axisLine: { lineStyle: { color: "#334155" } } },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "${value}" },
        splitLine: { lineStyle: { color: "rgba(30,41,59,0.7)" } },
      },
      series: [
        { name: `10方向 6h 自进化冠军 (${fmtSigned(eRet, 2, "%")})`, type: "line", showSymbol: false, lineStyle: { width: 2.6, color: "#00c896" }, itemStyle: { color: "#00c896" }, data: eVals },
        { name: `静态冻结基准 V0 (${fmtSigned(sRet, 2, "%")})`, type: "line", showSymbol: false, lineStyle: { width: 1.8, type: "dashed", color: "#38bdf8" }, itemStyle: { color: "#38bdf8" }, data: sVals },
      ],
    };
  }, [evolverData]);

  const evolverDirectionsOption = useMemo(() => {
    const rows: any[] = [...(evolverData?.summary?.directions_60d_ranking || [])].reverse();
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#161f30", borderColor: "#334155", textStyle: { color: "#e2e8f0", fontSize: 12 } },
      grid: { left: 148, right: 32, top: 14, bottom: 24 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "rgba(30,41,59,0.65)" } },
      },
      yAxis: {
        type: "category",
        data: rows.map((r) => String(r.label || r.direction_id).replace(/^方向\d+\s*·\s*/, "")),
        axisLabel: { color: "#cbd5e1", fontSize: 11 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      series: [
        {
          name: "60天OOS收益(%)",
          type: "bar",
          barMaxWidth: 16,
          data: rows.map((r) => ({
            value: r.return_60d_pct,
            itemStyle: {
              color: r.return_60d_pct >= 0 ? "#00c896" : "#ff4d6a",
              borderRadius: r.return_60d_pct >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3],
            },
          })),
        },
      ],
    };
  }, [evolverData]);

  const tradeReplayMarkers: ChartMarker[] = useMemo(() => {
    if (!selectedTrade || !tradeContext?.candles?.length) return [];
    const enSec = Math.floor(selectedTrade.entry_time / 3_600_000) * 3600;
    const exSec = Math.floor(selectedTrade.exit_time / 3_600_000) * 3600;
    const isLong = selectedTrade.direction === "LONG";
    return [
      {
        time: enSec,
        position: isLong ? "belowBar" : "aboveBar",
        color: isLong ? "#00c896" : "#ff4d6a",
        shape: isLong ? "arrowUp" : "arrowDown",
        text: `ENTRY ${selectedTrade.direction}`,
      },
      {
        time: exSec,
        position: isLong ? "aboveBar" : "belowBar",
        color: "#f59e0b",
        shape: "circle",
        text: `EXIT ${fmtSigned(selectedTrade.net_bps, 1, "bp")}`,
      },
    ];
  }, [selectedTrade, tradeContext]);

  const filteredRegistryStrategies = useMemo(() => {
    if (registryFilterExec === "ALL") return allStrategies;
    return allStrategies.filter((s) => s.exec_profile === registryFilterExec);
  }, [allStrategies, registryFilterExec]);

  const filteredTrades = useMemo(() => {
    const raw: any[] = strategyDetail?.trades || [];
    if (tradeFilterSym === "ALL") return raw;
    return raw.filter((t) => t.symbol === tradeFilterSym);
  }, [strategyDetail, tradeFilterSym]);

  const tradeSymbols = useMemo(() => {
    const raw: any[] = strategyDetail?.trades || [];
    return Array.from(new Set(raw.map((t) => t.symbol))).sort();
  }, [strategyDetail]);

  const filteredCatalog = useMemo(() => {
    const rows: any[] = catalogData?.catalog || [];
    if (catalogSymFilter === "ALL") return rows;
    return rows.filter((r) => r.symbol === catalogSymFilter);
  }, [catalogData, catalogSymFilter]);

  const catalogSymbols = useMemo(() => {
    const rows: any[] = catalogData?.catalog || [];
    return Array.from(new Set(rows.map((r) => r.symbol))).sort();
  }, [catalogData]);

  // ---- Shared Strategy Columns ----
  const overviewStratCols = [
    {
      title: "策略名称",
      dataIndex: "name",
      width: 215,
      render: (v: string, r: any) => (
        <Space direction="vertical" size={0}>
          <Text strong style={{ color: "#f1f5f9" }}>{v}</Text>
          <Text type="secondary" style={{ fontSize: 11 }}>{r.family} · {r.horizon_label}</Text>
        </Space>
      ),
    },
    {
      title: "状态",
      dataIndex: "status",
      width: 110,
      render: (s: string) => <Tag color={STATUS_COLORS[s] || "default"}>{s}</Tag>,
    },
    {
      title: "90d样本内(bps)",
      key: "is_avg",
      align: "right" as const,
      render: (_: any, r: any) => {
        const v = r.metrics?.in_sample_90d?.avg_net_bps;
        const n = r.metrics?.in_sample_90d?.trade_count ?? 0;
        return (
          <span className="tabular-nums" style={{ color: valColor(v) }}>
            {fmtSigned(v, 2)} <Text type="secondary" style={{ fontSize: 11 }}>({n})</Text>
          </span>
        );
      },
    },
    { title: "OOS笔数", dataIndex: "oos_trades", align: "right" as const, className: "tabular-nums" },
    {
      title: "OOS胜率",
      dataIndex: "oos_win_rate",
      align: "right" as const,
      className: "tabular-nums",
      render: (v: number) => `${(v * 100).toFixed(1)}%`,
    },
    {
      title: "OOS均净(bps)",
      dataIndex: "oos_avg_net_bps",
      align: "right" as const,
      render: (v: number) => (
        <Text strong className="tabular-nums" style={{ color: valColor(v) }}>
          {fmtSigned(v, 2)}
        </Text>
      ),
    },
    {
      title: "Profit Factor",
      dataIndex: "oos_profit_factor",
      align: "right" as const,
      className: "tabular-nums",
      render: (v: number) => <span style={{ color: v >= 1.05 ? "#00c896" : "#ff4d6a" }}>{v.toFixed(2)}</span>,
    },
    {
      title: "OOS累计收益",
      dataIndex: "oos_return_pct",
      align: "right" as const,
      className: "tabular-nums",
      render: (v: number) => <span style={{ color: valColor(v) }}>{fmtSigned(v, 2, "%")}</span>,
    },
    {
      title: "最大回撤",
      dataIndex: "oos_max_dd_pct",
      align: "right" as const,
      className: "tabular-nums",
      render: (v: number) => <span style={{ color: "#f59e0b" }}>-{v.toFixed(2)}%</span>,
    },
    {
      title: "95% CI (bps)",
      key: "ci",
      align: "right" as const,
      className: "tabular-nums",
      render: (_: any, r: any) => `[${r.oos_ci95_low.toFixed(1)}, ${r.oos_ci95_high.toFixed(1)}]`,
    },
  ];

  return (
    <Layout style={{ minHeight: "100vh", background: "#0a0e17" }}>
      {contextHolder}
      <Sider width={218} className="studio-sider" style={{ background: "#0d1320" }}>
        <div style={{ padding: "14px 16px", borderBottom: "1px solid #1e293b" }}>
          <Space align="center" size={8}>
            <ThunderboltOutlined style={{ fontSize: 20, color: "#00c896" }} />
            <div>
              <div style={{ fontWeight: 700, fontSize: 15, color: "#f8fafc", letterSpacing: 0.3 }}>Alpha Miner Studio</div>
              <div style={{ fontSize: 11, color: "#64748b" }}>Phase 1+2 · 15币 + 模拟盘</div>
            </div>
          </Space>
        </div>

        <Menu
          mode="inline"
          selectedKeys={[activeTab]}
          onClick={(e) => setActiveTab(e.key)}
          style={{ background: "transparent", borderRight: 0, marginTop: 8 }}
          items={[
            { key: "signals", icon: <RobotOutlined />, label: "每日买卖与黑盒选型" },
            { key: "hft", icon: <FireOutlined />, label: "高频低费率研究" },
            { key: "overview", icon: <DashboardOutlined />, label: "总览与组合看板" },
            { key: "market", icon: <RadarChartOutlined />, label: "行情与消息情报台" },
            { key: "registry", icon: <ExperimentOutlined />, label: "策略注册中心" },
            { key: "backtest", icon: <LineChartOutlined />, label: "回测明细与压力实验室" },
            { key: "paper", icon: <ControlOutlined />, label: "实时模拟盘与风控" },
            { key: "data", icon: <DatabaseOutlined />, label: "数据湖与任务中心" },
          ]}
        />

        <div style={{ position: "absolute", bottom: 14, left: 14, right: 14 }}>
          <Card size="small" style={{ background: "#111827", borderColor: "#1e293b" }}>
            <Space direction="vertical" size={4} style={{ width: "100%" }}>
              <Text type="secondary" style={{ fontSize: 11 }}>防泄漏安全闸门</Text>
              {exp?.contamination_passed ? (
                <Tag icon={<SafetyCertificateOutlined />} color="success" style={{ margin: 0 }}>
                  ZERO LEAKAGE · 15×64
                </Tag>
              ) : (
                <Tag icon={<CloseCircleOutlined />} color="error" style={{ margin: 0 }}>
                  AUDIT PENDING
                </Tag>
              )}
              <Text type="secondary" style={{ fontSize: 10 }}>
                {exp?.date_span || "加载中..."}
              </Text>
            </Space>
          </Card>
        </div>
      </Sider>

      <Layout style={{ background: "#0a0e17" }}>
        <Header className="studio-header" style={{ gap: 12, overflow: "hidden" }}>
          <Space size={8} style={{ minWidth: 0, overflow: "hidden" }}>
            <Title level={5} style={{ margin: 0, color: "#f8fafc", whiteSpace: "nowrap", fontSize: 15 }}>
              {activeTab === "signals" && "每日买卖指令 · 历史复盘 · 本地黑盒选型"}
              {activeTab === "hft" && "高频低费率与 6h 黑盒自进化"}
              {activeTab === "overview" && "总览与组合看板"}
              {activeTab === "market" && "行情与三层消息情报台"}
              {activeTab === "registry" && "策略注册中心"}
              {activeTab === "backtest" && "回测明细与压力实验室"}
              {activeTab === "paper" && "Phase 2 实时模拟盘与风控中心"}
              {activeTab === "data" && "免费数据湖与任务中心"}
            </Title>
            {exp && <Tag color="blue" style={{ margin: 0 }}>{exp.experiment_id}</Tag>}
          </Space>

          <Space size={8} style={{ flexShrink: 0, whiteSpace: "nowrap" }}>
            <Text type="secondary" style={{ fontSize: 12, whiteSpace: "nowrap" }}>执行档:</Text>
            <Radio.Group
              size="small"
              value={execProfile}
              onChange={(e) => setExecProfile(e.target.value)}
              optionType="button"
              buttonStyle="solid"
              style={{ whiteSpace: "nowrap" }}
              options={[
                { label: "Hybrid 7bp", value: "hybrid_taker_maker_7bps" },
                { label: "Taker 12bp", value: "taker_12bps" },
                { label: "VIP 4bp", value: "vip_4bps" },
              ]}
            />
            <Button size="small" icon={<ReloadOutlined />} onClick={() => loadOverview(execProfile)}>
              刷新
            </Button>
          </Space>
        </Header>

        <Content style={{ padding: 18, overflowY: "auto" }}>
          {loadingOverview && !overview ? (
            <div style={{ textAlign: "center", padding: 80 }}>
              <Spin size="large" tip="正在加载 180 天 × 15 币种实验与情报库..." />
            </div>
          ) : !overview?.has_data ? (
            <Empty description="暂无实验数据，请前往「数据湖与任务中心」启动 180 天实验" />
          ) : (
            <>
              {/* ==================== PAGE 0: DAILY SIGNALS, HISTORICAL BUY/SELL CHART & LOCAL BLACK-BOX ==================== */}
              {activeTab === "signals" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Card size="small" className="studio-card">
                    <Row gutter={[12, 12]} align="middle" justify="space-between">
                      <Col>
                        <Space wrap size={[8, 6]}>
                          <Tag color="green" style={{ fontSize: 12, padding: "2px 8px" }}>
                            今日建议买入: {dailySignals?.buy_count ?? 3} 币
                          </Tag>
                          <Tag color="red" style={{ fontSize: 12, padding: "2px 8px" }}>
                            今日建议卖出: {dailySignals?.sell_count ?? 3} 币
                          </Tag>
                          <Tag color="purple" style={{ fontSize: 12, padding: "2px 8px" }}>
                            当前主导交易类型: {dailySignals?.dominant_trade_type_label || "加载中..."}
                          </Tag>
                          <Tag color="cyan" style={{ fontSize: 12, padding: "2px 8px" }}>
                            黑盒选型主策略: {dailySignals?.dominant_recommended_strategy || "-"}
                          </Tag>
                        </Space>
                      </Col>
                      <Col>
                        <Space wrap>
                          <Button size="small" icon={<BellOutlined />} onClick={handleBrowserNotifyTest}>
                            推送买卖提醒
                          </Button>
                          <Button size="small" icon={<BookOutlined />} onClick={() => setSopDrawerOpen(true)}>
                            实盘执行手册 SOP
                          </Button>
                          <Button size="small" icon={<DownloadOutlined />} onClick={handleExportSignalsJson}>
                            导出指令单
                          </Button>
                          <Button
                            size="small"
                            type="primary"
                            icon={<ThunderboltOutlined />}
                            onClick={async () => {
                              setActiveTab("paper");
                              await handlePaperAction("tick");
                            }}
                          >
                            一键同步到模拟盘下单
                          </Button>
                        </Space>
                      </Col>
                    </Row>
                  </Card>

                  <Tabs
                    activeKey={signalSubTab}
                    onChange={setSignalSubTab}
                    items={[
                      {
                        key: "daily",
                        label: "今日买入 / 卖出操作清单（日频执行台）",
                        children: (
                          <Space direction="vertical" size={14} style={{ width: "100%" }}>
                            <Card size="small" className="studio-card">
                              <Row gutter={[12, 12]} align="middle" justify="space-between">
                                <Col>
                                  <Space wrap>
                                    <Text type="secondary">账户总资金($):</Text>
                                    <InputNumber
                                      size="small"
                                      min={1000}
                                      max={500000}
                                      step={1000}
                                      value={dailyCapital}
                                      onChange={(v) => setDailyCapital(v || 10000)}
                                    />
                                    <Text type="secondary">双边总仓位比例(%):</Text>
                                    <InputNumber
                                      size="small"
                                      min={10}
                                      max={200}
                                      step={10}
                                      value={dailyExposure}
                                      onChange={(v) => setDailyExposure(v || 20)}
                                    />
                                    <Button size="small" type="primary" loading={loadingDaily} onClick={() => loadDailySignals(dailyCapital, dailyExposure)}>
                                      重算今日仓位与买卖建议
                                    </Button>
                                  </Space>
                                </Col>
                                <Col>
                                  <Text type="secondary" style={{ fontSize: 12 }}>
                                    建议双边总名义: <Text strong style={{ color: "#00c896" }}>${dailySignals?.gross_notional_usd ?? 2000}</Text>（多空 50% / 50% 美元中性 · 48h 调仓）
                                  </Text>
                                </Col>
                              </Row>
                            </Card>

                            {/* Highlighted Top-6 Actionable BUY / SELL Cards */}
                            <Row gutter={[12, 12]}>
                              {(dailySignals?.signals || [])
                                .filter((s: any) => s.action !== "HOLD")
                                .map((s: any) => {
                                  const isBuy = s.action === "BUY";
                                  return (
                                    <Col xs={24} md={12} lg={8} key={s.symbol}>
                                      <Card
                                        size="small"
                                        className="studio-kpi-card"
                                        style={{
                                          borderLeft: `3px solid ${isBuy ? "#00c896" : "#ff4d6a"}`,
                                        }}
                                        title={
                                          <Space>
                                            <Tag color={isBuy ? "success" : "error"} style={{ fontWeight: 700, margin: 0 }}>
                                              {isBuy ? "买入做多 BUY" : "卖出做空 SELL"}
                                            </Tag>
                                            <Text strong style={{ fontSize: 15, color: "#f8fafc" }}>{s.symbol}</Text>
                                          </Space>
                                        }
                                        extra={
                                          <Button
                                            type="link"
                                            size="small"
                                            onClick={() => {
                                              setHistSymbol(s.symbol);
                                              setSignalSubTab("history");
                                            }}
                                          >
                                            看历史买卖点 →
                                          </Button>
                                        }
                                      >
                                        <Row gutter={[8, 6]}>
                                          <Col span={12}>
                                            <Text type="secondary" style={{ fontSize: 11 }}>当前参考价</Text>
                                            <div className="tabular-nums" style={{ fontSize: 15, fontWeight: 600 }}>{s.ref_price}</div>
                                          </Col>
                                          <Col span={12}>
                                            <Text type="secondary" style={{ fontSize: 11 }}>建议 Maker 挂单价</Text>
                                            <div className="tabular-nums" style={{ fontSize: 15, fontWeight: 600, color: "#38bdf8" }}>{s.limit_entry_price}</div>
                                          </Col>
                                          <Col span={8}>
                                            <Text type="secondary" style={{ fontSize: 11 }}>止盈 TP1</Text>
                                            <div className="tabular-nums" style={{ color: "#00c896", fontSize: 12 }}>{s.tp1_price}</div>
                                          </Col>
                                          <Col span={8}>
                                            <Text type="secondary" style={{ fontSize: 11 }}>止损 SL</Text>
                                            <div className="tabular-nums" style={{ color: "#ff4d6a", fontSize: 12 }}>{s.sl_price}</div>
                                          </Col>
                                          <Col span={8}>
                                            <Text type="secondary" style={{ fontSize: 11 }}>建议金额</Text>
                                            <div className="tabular-nums" style={{ color: "#f59e0b", fontWeight: 600, fontSize: 12 }}>${s.suggested_usd}</div>
                                          </Col>
                                        </Row>
                                        <div style={{ marginTop: 8, paddingTop: 6, borderTop: "1px solid #1e293b", fontSize: 11, color: "#94a3b8" }}>
                                          <Space size={4} wrap>
                                            <Tag style={{ fontSize: 10, margin: 0 }}>{s.trade_type_label}</Tag>
                                            <Tag color="geekblue" style={{ fontSize: 10, margin: 0 }}>{s.selected_strategy}</Tag>
                                            <span>置信度 {s.confidence_pct}%</span>
                                          </Space>
                                        </div>
                                      </Card>
                                    </Col>
                                  );
                                })}
                            </Row>

                            <Card size="small" className="studio-card" title="全 15 币种每日交易操作建议总表（点击币种查看历史买卖点 K 线图）">
                              <Table
                                size="small"
                                rowKey="symbol"
                                loading={loadingDaily}
                                dataSource={dailySignals?.signals || []}
                                pagination={false}
                                scroll={{ x: "max-content" }}
                                rowClassName="clickable-row"
                                onRow={(rec) => ({
                                  onClick: () => {
                                    setHistSymbol(rec.symbol);
                                    setSignalSubTab("history");
                                  },
                                })}
                                columns={[
                                  { title: "币种", dataIndex: "symbol", width: 92, render: (s: string) => <Text strong>{s}</Text> },
                                  {
                                    title: "今日操作建议",
                                    dataIndex: "action",
                                    width: 135,
                                    render: (a: string, r: any) => (
                                      <Tag color={a === "BUY" ? "success" : a === "SELL" ? "error" : "default"} style={{ fontWeight: 600 }}>
                                        {r.action_cn}
                                      </Tag>
                                    ),
                                  },
                                  { title: "1. 交易类型分类", dataIndex: "trade_type_label", width: 175, render: (v: string) => <Tag>{v}</Tag> },
                                  { title: "2. 按类型选型策略", dataIndex: "selected_strategy", width: 165, render: (v: string) => <Tag color="geekblue">{v}</Tag> },
                                  { title: "参考价", dataIndex: "ref_price", width: 88, align: "right" as const, className: "tabular-nums" },
                                  { title: "建议挂单价", dataIndex: "limit_entry_price", width: 95, align: "right" as const, className: "tabular-nums" },
                                  { title: "止盈 TP1", dataIndex: "tp1_price", width: 88, align: "right" as const, className: "tabular-nums", render: (v: any) => v ?? "-" },
                                  { title: "止损 SL", dataIndex: "sl_price", width: 88, align: "right" as const, className: "tabular-nums", render: (v: any) => v ?? "-" },
                                  {
                                    title: "建议仓位($)",
                                    dataIndex: "suggested_usd",
                                    width: 98,
                                    align: "right" as const,
                                    className: "tabular-nums",
                                    render: (v: number) => (v > 0 ? <Text strong style={{ color: "#f59e0b" }}>${v.toFixed(0)}</Text> : "-"),
                                  },
                                  {
                                    title: "黑盒置信度",
                                    dataIndex: "confidence_pct",
                                    width: 100,
                                    render: (v: number) => <Progress percent={Math.round(v)} size="small" />,
                                  },
                                  { title: "依据说明", dataIndex: "reason", ellipsis: true },
                                ]}
                              />
                            </Card>
                          </Space>
                        ),
                      },
                      {
                        key: "history",
                        label: "历史买卖点 K 线复盘图（什么时候买 / 什么时候卖）",
                        children: (
                          <Space direction="vertical" size={14} style={{ width: "100%" }}>
                            <Card size="small" className="studio-card">
                              <Row gutter={[12, 12]} align="middle" justify="space-between">
                                <Col>
                                  <Space wrap>
                                    <Text type="secondary">选择币种:</Text>
                                    <Select
                                      size="small"
                                      style={{ width: 125 }}
                                      value={histSymbol}
                                      onChange={setHistSymbol}
                                      options={(exp?.symbols || ["BTCUSDT"]).map((s: string) => ({ label: s, value: s }))}
                                    />
                                    <Text type="secondary">复盘周期:</Text>
                                    <Radio.Group
                                      size="small"
                                      value={histDays}
                                      onChange={(e) => setHistDays(e.target.value)}
                                      optionType="button"
                                      options={[
                                        { label: "30天", value: 30 },
                                        { label: "90天(OOS)", value: 90 },
                                        { label: "180天全量", value: 180 },
                                      ]}
                                    />
                                    <Text type="secondary">买卖点信号源:</Text>
                                    <Select
                                      size="small"
                                      style={{ width: 210 }}
                                      value={histSource}
                                      onChange={setHistSource}
                                      options={[
                                        { label: "本地黑盒 3 模型综合买卖点", value: "BLACKBOX_ROUTER" },
                                        { label: "STRAT_MACRO_TREND_V2 买卖点", value: "STRAT_MACRO_TREND_V2" },
                                        { label: "STRAT_TREND_PULLBACK 买卖点", value: "STRAT_TREND_PULLBACK" },
                                      ]}
                                    />
                                  </Space>
                                </Col>
                                <Col>
                                  <Space>
                                    <Tag color="blue">信号数: {histChart?.signals_count ?? 0}</Tag>
                                    <Tag color="cyan">胜率: {histChart?.win_rate_pct ?? 0}%</Tag>
                                    <Tag color={(histChart?.avg_net_bps ?? 0) >= 0 ? "success" : "error"}>
                                      均净: {fmtSigned(histChart?.avg_net_bps, 1, "bp")}
                                    </Tag>
                                  </Space>
                                </Col>
                              </Row>
                            </Card>

                            <Card
                              size="small"
                              className="studio-card"
                              title={`${histSymbol} 历史 K 线买卖点全景复盘（绿箭=买入 BUY · 红箭=卖出 SELL · 附带 24h 后扣费净收益 bps）`}
                            >
                              {loadingHist ? (
                                <div style={{ textAlign: "center", padding: 60 }}><Spin /></div>
                              ) : (
                                <TradingViewChart
                                  candles={histChart?.candles || []}
                                  markers={histChart?.markers || []}
                                  height={410}
                                />
                              )}
                            </Card>

                            <Card size="small" className="studio-card" title={`${histSymbol} 历史逐笔买入/卖出明细与当时交易类型 (${(histChart?.history || []).length} 条)`}>
                              <Table
                                size="small"
                                rowKey={(r: any, i) => `${r.entry_time}_${r.action}_${i}`}
                                dataSource={histChart?.history || []}
                                pagination={{ pageSize: 12 }}
                                scroll={{ x: "max-content" }}
                                columns={[
                                  { title: "触发时间 UTC", dataIndex: "entry_utc", width: 145, className: "tabular-nums" },
                                  {
                                    title: "买卖信号",
                                    dataIndex: "action",
                                    width: 90,
                                    render: (a: string) => <Tag color={a === "BUY" ? "success" : "error"}>{a === "BUY" ? "买入 BUY" : "卖出 SELL"}</Tag>,
                                  },
                                  { title: "区间", dataIndex: "is_oos", width: 85, render: (v: boolean) => <Tag color={v ? "purple" : "default"}>{v ? "90d OOS" : "90d 样本内"}</Tag> },
                                  { title: "当时交易类型", dataIndex: "trade_type_label", width: 175, render: (t: string) => <Tag>{t}</Tag> },
                                  { title: "选型策略", dataIndex: "selected_strategy", width: 165, render: (s: string) => <Tag color="geekblue">{s}</Tag> },
                                  { title: "入场价", dataIndex: "entry_price", width: 95, align: "right" as const, className: "tabular-nums" },
                                  { title: "出场价", dataIndex: "exit_price", width: 95, align: "right" as const, className: "tabular-nums" },
                                  { title: "置信度", dataIndex: "confidence_pct", width: 78, align: "right" as const, render: (v: number) => `${v}%` },
                                  {
                                    title: "扣费净收益(bp)",
                                    dataIndex: "net_bps",
                                    width: 110,
                                    align: "right" as const,
                                    render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 1, "bp")}</Text>,
                                  },
                                ]}
                              />
                            </Card>
                          </Space>
                        ),
                      },
                      {
                        key: "blackbox",
                        label: "本地黑盒模型（1. 交易分类 → 2. 按类型策略选型）",
                        children: (
                          <Space direction="vertical" size={14} style={{ width: "100%" }}>
                            <Alert
                              type="info"
                              showIcon
                              style={{ background: "#111c2e", borderColor: "#1e3a5f" }}
                              message={
                                <span>
                                  <strong>{blackBox?.model_name || "AlphaMiner Local Black-Box Router"}</strong>：
                                  纯本地 CPU 训练（HistGradientBoosting + RandomForest + 神经网络 MLP 三模型融合，模型落盘至 <code>storage/models/blackbox_router.joblib</code>）。
                                  采用严格 Purged 切分：仅用前 90 天训练分类与选型，后 90 天完全未知盲测，零未来数据泄漏。
                                </span>
                              }
                            />

                            <Card size="small" className="studio-card">
                              <Row gutter={[12, 12]} align="middle" justify="space-between">
                                <Col>
                                  <Space wrap>
                                    <Text type="secondary">信号置信度阈值:</Text>
                                    <InputNumber
                                      size="small"
                                      min={0.45}
                                      max={0.75}
                                      step={0.02}
                                      value={bbThreshold}
                                      onChange={(v) => setBbThreshold(v || 0.56)}
                                    />
                                    <Button type="primary" size="small" icon={<RobotOutlined />} loading={trainingBb} onClick={handleRetrainBlackBox}>
                                      本地重新训练黑盒模型（继续优化）
                                    </Button>
                                    <Text type="secondary" style={{ fontSize: 11 }}>
                                      上次训练: {blackBox?.trained_at || "-"} ({blackBox?.elapsed_seconds ?? "-"}s · 训练样本 {blackBox?.train_samples ?? 0} / OOS {blackBox?.oos_samples ?? 0})
                                    </Text>
                                  </Space>
                                </Col>
                              </Row>
                            </Card>

                            <Row gutter={[12, 12]}>
                              <Col xs={12} md={6}>
                                <Card size="small" className="studio-kpi-card">
                                  <Statistic
                                    title="黑盒 48h 中性组合 OOS 均净"
                                    value={fmtSigned(blackBox?.portfolio_48h_oos?.avg_net_bps, 2, " bp")}
                                    valueStyle={{ color: valColor(blackBox?.portfolio_48h_oos?.avg_net_bps), fontSize: 19 }}
                                  />
                                  <Text type="secondary" style={{ fontSize: 11 }}>
                                    胜率 {((blackBox?.portfolio_48h_oos?.win_rate ?? 0) * 100).toFixed(1)}% · PF {(blackBox?.portfolio_48h_oos?.profit_factor ?? 0).toFixed(2)} · 回撤 -{(blackBox?.portfolio_48h_oos?.max_dd_pct ?? 0).toFixed(2)}%
                                  </Text>
                                </Card>
                              </Col>
                              <Col xs={12} md={6}>
                                <Card size="small" className="studio-kpi-card">
                                  <Statistic
                                    title="黑盒离散买卖点 OOS 均净"
                                    value={fmtSigned(blackBox?.discrete_signals_oos?.avg_net_bps, 2, " bp")}
                                    valueStyle={{ color: valColor(blackBox?.discrete_signals_oos?.avg_net_bps), fontSize: 19 }}
                                  />
                                  <Text type="secondary" style={{ fontSize: 11 }}>
                                    OOS 信号 {blackBox?.discrete_signals_oos?.trade_count ?? 0} 笔 · Sharpe {(blackBox?.discrete_signals_oos?.sharpe ?? 0).toFixed(2)} · 累计 {fmtSigned(blackBox?.discrete_signals_oos?.return_pct, 1, "%")}
                                  </Text>
                                </Card>
                              </Col>
                              <Col xs={12} md={6}>
                                <Card size="small" className="studio-kpi-card">
                                  <Statistic
                                    title="Stage 1 交易类型划分"
                                    value="5 大盘面类型"
                                    valueStyle={{ color: "#38bdf8", fontSize: 19 }}
                                  />
                                  <Text type="secondary" style={{ fontSize: 11 }}>
                                    多头趋势 / 空头恐慌 / 消息冲击 / 拥挤基差 / 低波震荡
                                  </Text>
                                </Card>
                              </Col>
                              <Col xs={12} md={6}>
                                <Card size="small" className="studio-kpi-card">
                                  <Statistic
                                    title="Stage 2 自动策略路由"
                                    value="按类型动态选型"
                                    valueStyle={{ color: "#a78bfa", fontSize: 19 }}
                                  />
                                  <Text type="secondary" style={{ fontSize: 11 }}>
                                    纯样本内优选冠军策略（含 CASH_DEFENSE 空仓保护）
                                  </Text>
                                </Card>
                              </Col>
                            </Row>

                            <Card size="small" className="studio-card" title="Stage 1 → Stage 2：交易分类型 & 按类型自动策略选型矩阵（样本内优选 → 90d 未知 OOS 透明检验）">
                              <Table
                                size="small"
                                rowKey="trade_type"
                                dataSource={blackBox?.trade_type_matrix || []}
                                pagination={false}
                                scroll={{ x: "max-content" }}
                                columns={[
                                  {
                                    title: "1. 交易类型",
                                    dataIndex: "label",
                                    width: 190,
                                    render: (v: string, r: any) => (
                                      <Space direction="vertical" size={0}>
                                        <Tag color={r.color} style={{ fontWeight: 600, margin: 0 }}>{v}</Tag>
                                        <Text type="secondary" style={{ fontSize: 11 }}>{r.desc}</Text>
                                      </Space>
                                    ),
                                  },
                                  { title: "占比", dataIndex: "share_pct", width: 68, align: "right" as const, render: (v: number) => `${v}%` },
                                  {
                                    title: "2. 黑盒自动选型策略",
                                    dataIndex: "selected_strategy",
                                    width: 185,
                                    render: (s: string) => <Tag color={s === "CASH_DEFENSE" ? "default" : "geekblue"} style={{ fontWeight: 600 }}>{s}</Tag>,
                                  },
                                  {
                                    title: "样本内均净(bp)",
                                    dataIndex: "is_selected_avg_bps",
                                    width: 115,
                                    align: "right" as const,
                                    render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 1)}</span>,
                                  },
                                  {
                                    title: "未知 OOS 均净(bp)",
                                    dataIndex: "oos_selected_avg_bps",
                                    width: 125,
                                    align: "right" as const,
                                    render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 1)}</Text>,
                                  },
                                  { title: "OOS 胜率", dataIndex: "oos_selected_wr_pct", width: 82, align: "right" as const, render: (v: number) => `${v}%` },
                                  {
                                    title: "各候选策略样本内横向评分 (bp)",
                                    dataIndex: "candidate_is_bps",
                                    render: (mp: Record<string, number>) => (
                                      <Space size={[4, 4]} wrap>
                                        {Object.entries(mp || {}).map(([k, val]) => (
                                          <Tag key={k} style={{ fontSize: 10 }}>
                                            {k.replace("STRAT_", "")}: {val <= -90 ? "样本不足" : fmtSigned(val, 0)}
                                          </Tag>
                                        ))}
                                      </Space>
                                    ),
                                  },
                                ]}
                              />
                            </Card>

                            <Row gutter={[12, 12]}>
                              <Col xs={24} lg={13}>
                                <Card size="small" className="studio-card" title="本地黑盒 3 模型集成 90 天完全未知 OOS 净值与回撤">
                                  <EChartBox option={bbOosEquityOption} height={300} />
                                </Card>
                              </Col>
                              <Col xs={24} lg={11}>
                                <Card size="small" className="studio-card" title="本地黑盒模型 Top-12 核心特征重要度（零泄漏自动提炼）">
                                  <EChartBox option={bbFeatImpOption} height={300} />
                                </Card>
                              </Col>
                            </Row>
                          </Space>
                        ),
                      },
                    ]}
                  />
                </Space>
              )}

              {/* ==================== PAGE HFT: ULTRA-LOW-FEE HFT + 6H LOCAL BLACK-BOX AUTO-EVOLVER ==================== */}
              {activeTab === "hft" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Tabs
                    activeKey={hftSubTab}
                    onChange={setHftSubTab}
                    items={[
                      {
                        key: "evolver",
                        label: "本地 6h 黑盒自进化引擎（抹茶 1bp 优化 + 前向示范模拟验收）",
                        children: (() => {
                          const dmn = evolverData?.daemon;
                          const sm = evolverData?.summary;
                          const eo = sm?.evolving_oos;
                          const mo = sm?.mexc_maker_0bp_oos;
                          const so = sm?.static_oos;
                          const lv = evoLiveData;
                          const pa = lv?.paper_account;
                          const ld = lv?.live_daemon;
                          const chartMarkers = showReplayRef
                            ? [...(lv?.live_paper_markers || []), ...(lv?.replay_markers || [])].sort((a, b) => a.time - b.time)
                            : (lv?.live_paper_markers || []);
                          return (
                            <Space direction="vertical" size={14} style={{ width: "100%" }}>
                              <Alert
                                type="info"
                                showIcon
                                style={{ background: "#111c2e", borderColor: "#1e3a5f" }}
                                message={
                                  <span>
                                    <strong>抹茶（MEXC）真实 1.0bp 费率高频优化版 + 实时增量训练 + 24/7 前向示范模拟验收</strong>：
                                    已升级为 <strong>毛收益目标 3 种子 Bagging 集成 + 宏观事件防插针门控（CPI/FOMC 前暂停开仓）+ 经济边际门槛</strong>；训练库已增量接通至最新实时 1 分钟交易行情。下方监控台默认<strong>只展示前向示范模拟真实开平仓</strong>，与事后 6 小时回放彻底隔离！
                                  </span>
                                }
                              />

                              <Card size="small" className="studio-card">
                                <Row gutter={[12, 12]} align="middle" justify="space-between">
                                  <Col>
                                    <Space wrap size={[6, 6]}>
                                      {sm?.uses_realtime_lake ? (
                                        <Tag color="success">实时增量训练库 · 至 {sm.training_data_latest_utc?.slice(0, 16)}Z ({Number(sm.training_total_bars || 0).toLocaleString()}行)</Tag>
                                      ) : (
                                        <Tag color="warning">静态历史训练库</Tag>
                                      )}
                                      <Tag color="purple">现任冠军: {sm?.active_champion || "-"}</Tag>
                                      <Tag color="blue">{sm?.directions_count ?? 10} 方向 · 门槛 {sm?.edge_threshold_bps ?? evoEdge}bp</Tag>
                                      <Tag color="cyan">晋级 {sm?.promotions_count ?? 0} 次 · 宏观防插针拦截 {sm?.news_macro_paused_eval_bars ?? 0} 根</Tag>
                                    </Space>
                                  </Col>
                                  <Col>
                                    <Space wrap size={6}>
                                      <Text type="secondary" style={{ fontSize: 12 }}>费率档:</Text>
                                      <Select
                                        size="small"
                                        style={{ width: 138 }}
                                        value={evoFee}
                                        onChange={(v) => {
                                          setEvoFee(v);
                                          setEvoEdge(v >= 1.0 ? 15.6 : v <= 0.05 ? 15.6 : 6.0);
                                        }}
                                        options={[
                                          { label: "1.0bp (抹茶API万1)", value: 1.0 },
                                          { label: "0.0bp (抹茶Maker)", value: 0.0 },
                                          { label: "0.3bp (做市档)", value: 0.3 },
                                        ]}
                                      />
                                      <Text type="secondary" style={{ fontSize: 12 }}>毛边际门槛(bp):</Text>
                                      <InputNumber size="small" style={{ width: 62 }} min={4} max={30} step={1} value={evoEdge} onChange={(v) => setEvoEdge(v ?? 15.6)} />
                                      <Button size="small" icon={<CloudSyncOutlined />} loading={loadingEvolver} onClick={handleSyncLiveData}>
                                        同步实时训练库
                                      </Button>
                                      {!dmn?.is_running ? (
                                        <Button size="small" icon={<PlayCircleOutlined />} loading={loadingEvolver} onClick={() => handleEvolverToggle(true)}>
                                          启动 6h 自进化
                                        </Button>
                                      ) : (
                                        <Button size="small" danger icon={<PauseCircleOutlined />} loading={loadingEvolver} onClick={() => handleEvolverToggle(false)}>
                                          暂停 6h 自进化
                                        </Button>
                                      )}
                                      <Button size="small" type="primary" icon={<RobotOutlined />} loading={loadingEvolver} onClick={handleEvolverRunNow}>
                                        重跑 10 方向盲测
                                      </Button>
                                    </Space>
                                  </Col>
                                </Row>
                              </Card>

                              {/* ==================== SECTION 0: PERSISTENT PROFITABLE STRATEGY VAULT (NEVER OVERWRITTEN!) ==================== */}
                              <Card
                                size="small"
                                className="studio-card"
                                title={
                                  <Space wrap size={8}>
                                    <Text strong style={{ color: "#f8fafc" }}>永久保存 · 稳定盈利策略库（每次 10 方向进化只增不删，历史最佳全保留）</Text>
                                    <Tag color="gold">已永久保存 {lv?.vault?.total_saved ?? 0} 套盈利策略</Tag>
                                    {lv?.active_strategy && (
                                      <Tag color="success">当前选中: {lv.active_strategy.strategy_name}</Tag>
                                    )}
                                  </Space>
                                }
                                extra={
                                  <Button size="small" icon={<ReloadOutlined />} loading={loadingEvoLive} onClick={handleRefreshVault5m}>
                                    用最新数据复核 5m/10m 策略
                                  </Button>
                                }
                              >
                                <Table
                                  size="small"
                                  rowKey="vault_id"
                                  dataSource={lv?.vault?.strategies || []}
                                  pagination={false}
                                  scroll={{ x: "max-content" }}
                                  columns={[
                                    {
                                      title: "收录时间 (UTC)",
                                      dataIndex: "created_at_utc",
                                      width: 150,
                                      className: "tabular-nums",
                                      render: (t: string) => <Text type="secondary" style={{ fontSize: 11 }}>{t}</Text>,
                                    },
                                    {
                                      title: "策略名称 / 类型",
                                      dataIndex: "strategy_name",
                                      width: 280,
                                      render: (name: string, r: any) => (
                                        <Space direction="vertical" size={0}>
                                          <Space size={5} wrap>
                                            <Text strong style={{ color: r.is_enabled ? "#00c896" : "#f1f5f9" }}>{name}</Text>
                                            <Tag color={r.holding_label === "5分钟" ? "cyan" : r.holding_label === "10分钟" ? "blue" : "purple"} style={{ fontSize: 10, margin: 0 }}>
                                              {r.holding_label}
                                            </Tag>
                                            {r.is_legacy_schema && (
                                              <Tag color="default" style={{ fontSize: 10, margin: 0 }}>旧18因子归档</Tag>
                                            )}
                                          </Space>
                                          <Text type="secondary" style={{ fontSize: 11 }}>{r.desc}</Text>
                                        </Space>
                                      ),
                                    },
                                    {
                                      title: "日均笔",
                                      key: "tpd",
                                      width: 68,
                                      align: "right" as const,
                                      className: "tabular-nums",
                                      render: (_: any, r: any) => `${r.oos_metrics?.trades_per_day ?? 0}/天`,
                                    },
                                    {
                                      title: "胜率",
                                      key: "wr",
                                      width: 60,
                                      align: "right" as const,
                                      className: "tabular-nums",
                                      render: (_: any, r: any) => `${r.oos_metrics?.win_rate_pct ?? 0}%`,
                                    },
                                    {
                                      title: "OOS毛收益",
                                      key: "gr",
                                      width: 82,
                                      align: "right" as const,
                                      render: (_: any, r: any) => <Text strong className="tabular-nums" style={{ color: valColor(r.oos_metrics?.avg_gross_bps) }}>{fmtSigned(r.oos_metrics?.avg_gross_bps, 2, "bp")}</Text>,
                                    },
                                    {
                                      title: "抹茶0bp Maker",
                                      key: "mk",
                                      width: 115,
                                      align: "right" as const,
                                      render: (_: any, r: any) => (
                                        <span className="tabular-nums" style={{ color: valColor(r.oos_metrics?.net_maker_0bp) }}>
                                          <strong>{fmtSigned(r.oos_metrics?.net_maker_0bp, 2)}bp</strong>{" "}
                                          <Text type="secondary" style={{ fontSize: 10 }}>(Sh {fmtSigned(r.oos_metrics?.sharpe_maker_0bp, 1)})</Text>
                                        </span>
                                      ),
                                    },
                                    {
                                      title: "抹茶1bp Taker",
                                      key: "tk",
                                      width: 115,
                                      align: "right" as const,
                                      render: (_: any, r: any) => (
                                        <span className="tabular-nums" style={{ color: valColor(r.oos_metrics?.net_taker_1bp) }}>
                                          <strong>{fmtSigned(r.oos_metrics?.net_taker_1bp, 2)}bp</strong>{" "}
                                          <Text type="secondary" style={{ fontSize: 10 }}>(Sh {fmtSigned(r.oos_metrics?.sharpe_taker_1bp, 1)})</Text>
                                        </span>
                                      ),
                                    },
                                    {
                                      title: "最大回撤",
                                      key: "dd",
                                      width: 70,
                                      align: "right" as const,
                                      className: "tabular-nums",
                                      render: (_: any, r: any) => `-${r.oos_metrics?.max_dd_pct ?? 0}%`,
                                    },
                                    {
                                      title: "多策略并行 / 主图",
                                      key: "sel",
                                      width: 168,
                                      fixed: "right" as const,
                                      render: (_: any, r: any) => (
                                        <Space size={6}>
                                          <Switch
                                            size="small"
                                            checked={Boolean(r.is_enabled)}
                                            disabled={Boolean(r.is_legacy_schema) || loadingEvoLive}
                                            checkedChildren="并行"
                                            unCheckedChildren="停"
                                            onChange={(checked) => handleToggleVaultStrategy(r.vault_id, checked, r.strategy_name)}
                                          />
                                          {r.is_active ? (
                                            <Tag color="success" icon={<CheckCircleOutlined />} style={{ fontWeight: 600, margin: 0 }}>
                                              主图聚焦
                                            </Tag>
                                          ) : (
                                            <Button size="small" type="primary" ghost disabled={Boolean(r.is_legacy_schema)} loading={loadingEvoLive} onClick={() => handleSelectVaultStrategy(r.vault_id, r.strategy_name)}>
                                              聚焦
                                            </Button>
                                          )}
                                        </Space>
                                      ),
                                    },
                                  ]}
                                />
                              </Card>

                              {/* ==================== SECTION A: LIVE MEXC+BINANCE FORWARD PAPER TRADING DESK ==================== */}
                              <Card
                                size="small"
                                className="studio-card"
                                title={
                                  <Space wrap size={8}>
                                    <Text strong style={{ color: "#f8fafc" }}>示范模拟验收台</Text>
                                    {lv?.enabled_strategies?.length ? (
                                      <Tag color="purple">多策略并行中: {lv.enabled_strategies.length} 套</Tag>
                                    ) : null}
                                    {lv?.active_strategy && (
                                      <Tag color="cyan">主图聚焦: {lv.active_strategy.strategy_name}</Tag>
                                    )}
                                    {lv ? (
                                      lv.feed_health === "LIVE_OK" ? (
                                        <Tag color="success">
                                          实时增量 · {lv.ring_buffer_bars ? `${lv.ring_buffer_bars}根` : ""} · {lv.fetch_latency_ms ? `${Math.round(lv.fetch_latency_ms)}ms` : ""}
                                        </Tag>
                                      ) : lv.feed_health === "DEGRADED_RETRY" ? (
                                        <Tag color="warning">网络瞬断 · 保留缓存等待恢复</Tag>
                                      ) : (
                                        <Tag color="warning">离线缓存 · {lv.feed_source}</Tag>
                                      )
                                    ) : null}
                                    {ld?.is_running ? (
                                      <Tag color="processing">前向自动跟盘运行中 (每60s)</Tag>
                                    ) : (
                                      <Tag color="default">前向自动跟盘待机</Tag>
                                    )}
                                    {lv?.latest_bar_utc && (
                                      <Text type="secondary" style={{ fontSize: 11 }}>
                                        最新 K 线 UTC: <code>{lv.latest_bar_utc}</code>
                                      </Text>
                                    )}
                                  </Space>
                                }
                                extra={
                                  <Space wrap size={6}>
                                    <Radio.Group
                                      size="small"
                                      value={evoLiveSymbol}
                                      onChange={(e) => setEvoLiveSymbol(e.target.value)}
                                      optionType="button"
                                      buttonStyle="solid"
                                      options={["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"].map((s) => ({
                                        label: s.replace("USDT", ""),
                                        value: s,
                                      }))}
                                    />
                                    {!ld?.is_running ? (
                                      <Button size="small" type="primary" icon={<PlayCircleOutlined />} loading={loadingEvoLive} onClick={() => handleEvoLiveDaemonToggle(true)}>
                                        启动前向示范模拟(60s)
                                      </Button>
                                    ) : (
                                      <Button size="small" danger icon={<PauseCircleOutlined />} loading={loadingEvoLive} onClick={() => handleEvoLiveDaemonToggle(false)}>
                                        暂停前向跟盘
                                      </Button>
                                    )}
                                    <Button size="small" icon={<ThunderboltOutlined />} loading={loadingEvoLive} onClick={handleEvoLiveTick}>
                                      单次前向巡检
                                    </Button>
                                    <Button size="small" icon={<ReloadOutlined />} loading={loadingEvoLive} onClick={() => loadEvoLive(evoLiveSymbol, true)}>
                                      刷新行情
                                    </Button>
                                    <Button size="small" onClick={handleEvoLiveReset}>
                                      重置账本
                                    </Button>
                                  </Space>
                                }
                              >
                                {!lv ? (
                                  <div style={{ textAlign: "center", padding: 36 }}><Spin tip="正在拉取抹茶/币安 1 分钟实时行情并运行冠军模型推理..." /></div>
                                ) : (
                                  <Space direction="vertical" size={12} style={{ width: "100%" }}>
                                    <Alert
                                      type={lv.is_live_exchange ? "success" : "warning"}
                                      showIcon
                                      style={{ padding: "6px 12px" }}
                                      message={
                                        <Row justify="space-between" align="middle" gutter={[8, 4]}>
                                          <Col flex="auto">
                                            <span style={{ fontSize: 12 }}>{lv.feed_note}</span>
                                          </Col>
                                          <Col>
                                            <Space size={10}>
                                              <Space size={4}>
                                                <Text type="secondary" style={{ fontSize: 11 }}>界面15s刷新</Text>
                                                <Switch size="small" checked={evoLiveAuto} onChange={setEvoLiveAuto} />
                                              </Space>
                                              <Space size={4}>
                                                <Text type="secondary" style={{ fontSize: 11 }}>叠加6h回放参考(非实盘)</Text>
                                                <Switch size="small" checked={showReplayRef} onChange={setShowReplayRef} />
                                              </Space>
                                            </Space>
                                          </Col>
                                        </Row>
                                      }
                                    />

                                    {/* Multi-Strategy Parallel Live Strip */}
                                    {(lv.parallel_signals || []).length > 0 && (
                                      <Row gutter={[8, 8]}>
                                        {(lv.parallel_signals || []).map((ps: any) => {
                                          const pSum = (lv.paper_account?.per_strategy_summary || []).find(
                                            (x: any) => x.strategy_id === ps.vault_id
                                          );
                                          const isFoc = lv.active_strategy?.vault_id === ps.vault_id;
                                          return (
                                            <Col xs={24} md={12} key={ps.vault_id}>
                                              <div
                                                onClick={() => handleSelectVaultStrategy(ps.vault_id, ps.strategy_name)}
                                                style={{
                                                  padding: "8px 12px",
                                                  borderRadius: 6,
                                                  background: isFoc ? "#12263a" : "#0d1524",
                                                  border: `1px solid ${isFoc ? "#38bdf8" : "#1e293b"}`,
                                                  cursor: "pointer",
                                                }}
                                              >
                                                <Row justify="space-between" align="middle" gutter={[6, 4]}>
                                                  <Col>
                                                    <Space size={6}>
                                                      <Tag color={ps.holding_label === "5分钟" ? "cyan" : "purple"} style={{ margin: 0, fontSize: 10 }}>
                                                        {ps.holding_label || "并行"}
                                                      </Tag>
                                                      <Text strong style={{ color: "#f1f5f9", fontSize: 12 }}>{ps.strategy_name}</Text>
                                                    </Space>
                                                  </Col>
                                                  <Col>
                                                    <Space size={6} className="tabular-nums" style={{ fontSize: 11 }}>
                                                      <Tag color={ps.triggered?.length ? "success" : "default"} style={{ margin: 0, fontSize: 10 }}>
                                                        {ps.status_text}
                                                      </Tag>
                                                      {pSum && (
                                                        <Text style={{ color: valColor(pSum.total_pnl_usd), fontSize: 11 }}>
                                                          持仓 {pSum.open_count} · 已平 {pSum.closed_count} · {fmtSigned(pSum.total_pnl_usd, 2, " USD")}
                                                        </Text>
                                                      )}
                                                    </Space>
                                                  </Col>
                                                </Row>
                                                <div style={{ marginTop: 4, fontSize: 11, color: "#94a3b8" }} className="tabular-nums">
                                                  最强监控: <strong style={{ color: "#cbd5e1" }}>{ps.top_symbol}</strong> · {ps.top_metric_line}
                                                </div>
                                              </div>
                                            </Col>
                                          );
                                        })}
                                      </Row>
                                    )}

                                    {/* 4-Coin Live MEXC + Binance Signal Strip */}
                                    <Row gutter={[10, 10]}>
                                      {(lv.coin_signals || []).map((cs: any) => {
                                        const isSel = cs.symbol === evoLiveSymbol;
                                        const actColor = cs.action === "BUY" ? "#00c896" : cs.action === "SELL" ? "#ff4d6a" : "#94a3b8";
                                        const actTag = cs.action === "BUY" ? "success" : cs.action === "SELL" ? "error" : "default";
                                        const actTxt = cs.action === "BUY" ? "🟢 触发做多" : cs.action === "SELL" ? "🔴 触发做空" : "⚪ 空仓等待";
                                        return (
                                          <Col xs={12} lg={6} key={cs.symbol}>
                                            <Card
                                              size="small"
                                              hoverable
                                              onClick={() => setEvoLiveSymbol(cs.symbol)}
                                              style={{
                                                background: isSel ? "#152338" : "#0f1726",
                                                borderColor: isSel ? "#38bdf8" : "#1e293b",
                                                cursor: "pointer",
                                              }}
                                            >
                                              <Row justify="space-between" align="middle">
                                                <Space size={4}>
                                                  <Text strong style={{ color: "#f8fafc", fontSize: 14 }}>{cs.symbol}</Text>
                                                  {cs.mexc_live && <Tag color="cyan" style={{ fontSize: 10, margin: 0 }}>MEXC</Tag>}
                                                </Space>
                                                <Tag color={actTag} style={{ margin: 0, fontWeight: 600 }}>{actTxt}</Tag>
                                              </Row>
                                              <Row justify="space-between" align="bottom" style={{ marginTop: 6 }}>
                                                <Text strong className="tabular-nums" style={{ fontSize: 18, color: actColor }}>
                                                  ${Number(cs.live_price).toLocaleString()}
                                                </Text>
                                                <Text className="tabular-nums" style={{ fontSize: 11, color: valColor(cs.chg_15m_bps) }}>
                                                  15m {fmtSigned(cs.chg_15m_bps, 1, "bp")}
                                                </Text>
                                              </Row>
                                              <div style={{ marginTop: 6, fontSize: 11, color: "#94a3b8" }} className="tabular-nums">
                                                <div>{cs.metric_line || `多 ${fmtSigned(cs.pred_long_bps, 1)} · 空 ${fmtSigned(cs.pred_short_bps, 1)} bp`}</div>
                                                {cs.mexc_live ? (
                                                  <div>抹茶价差 <strong style={{ color: "#38bdf8" }}>{cs.mexc_spread_bps}bp</strong> · 抹茶-币安 {fmtSigned(cs.mexc_bin_basis_bps, 2, "bp")} · 费率 {cs.mexc_funding_bps}bp</div>
                                                ) : (
                                                  <div>SL {cs.sl_price} (-{cs.sl_bps}bp) · 持仓上限 {cs.max_hold_min ?? 120}m</div>
                                                )}
                                                <div>5m失衡 {cs.imbalance_5m} · CVD背离 {cs.cvd_div_60m} · 溢价Z {cs.perp_premium_z_24h}</div>
                                              </div>
                                            </Card>
                                          </Col>
                                        );
                                      })}
                                    </Row>

                                    {/* 1-Minute Real-Time K-Line (ONLY genuine forward trades by default!) + Forward Ledger */}
                                    <Row gutter={[12, 12]}>
                                      <Col xs={24} lg={13}>
                                        <Card
                                          size="small"
                                          style={{ background: "#0b1220", borderColor: "#1e293b" }}
                                          title={
                                            <span>
                                              {lv.selected_symbol} 实时 1 分钟 K 线 —{" "}
                                              {showReplayRef
                                                ? `前向成交(${(lv.live_paper_markers || []).length}) + 灰色回放参考(${(lv.replay_markers || []).length})`
                                                : `仅展示真实前向模拟成交 (${(lv.live_paper_markers || []).length} 笔，不含事后回放)`}
                                            </span>
                                          }
                                          extra={<Tag color="purple">{lv.active_champion}</Tag>}
                                        >
                                          <TradingViewChart
                                            candles={lv.candles || []}
                                            markers={chartMarkers}
                                            height={340}
                                          />
                                        </Card>
                                      </Col>
                                      <Col xs={24} lg={11}>
                                        <Space direction="vertical" size={10} style={{ width: "100%" }}>
                                          <Row gutter={[8, 8]}>
                                            <Col span={8}>
                                              <Card size="small" style={{ background: "#0f1726", borderColor: "#1e293b" }}>
                                                <Statistic
                                                  title="前向模拟权益"
                                                  value={`$${Number(pa?.equity_usd ?? 10000).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
                                                  valueStyle={{ color: valColor((pa?.equity_usd ?? 10000) - 10000), fontSize: 15, whiteSpace: "nowrap" }}
                                                />
                                              </Card>
                                            </Col>
                                            <Col span={8}>
                                              <Card size="small" style={{ background: "#0f1726", borderColor: "#1e293b" }}>
                                                <Statistic
                                                  title="已实现 / 浮动($)"
                                                  value={`${fmtSigned(pa?.realized_pnl_usd, 1)} / ${fmtSigned(pa?.unrealized_pnl_usd, 1)}`}
                                                  valueStyle={{ color: valColor((pa?.realized_pnl_usd ?? 0) + (pa?.unrealized_pnl_usd ?? 0)), fontSize: 14, whiteSpace: "nowrap" }}
                                                />
                                              </Card>
                                            </Col>
                                            <Col span={8}>
                                              <Card size="small" style={{ background: "#0f1726", borderColor: "#1e293b" }}>
                                                <Statistic
                                                  title="持仓 / 已平 / 巡检"
                                                  value={`${pa?.open_count ?? 0} / ${pa?.closed_count ?? 0} / ${pa?.tick_count ?? 0}`}
                                                  valueStyle={{ color: "#38bdf8", fontSize: 14, whiteSpace: "nowrap" }}
                                                />
                                              </Card>
                                            </Col>
                                          </Row>

                                          <Card size="small" style={{ background: "#0b1220", borderColor: "#1e293b" }} title={`当前前向模拟持仓 (${pa?.open_count ?? 0} 笔 · 按抹茶 1.0bp 费率实时计价)`}>
                                            <Table
                                              size="small"
                                              rowKey="position_id"
                                              dataSource={pa?.open_positions || []}
                                              pagination={false}
                                              scroll={{ x: 430 }}
                                              locale={{ emptyText: "当前空仓等待中（启动「前向示范模拟(60s)」后仅在信号达标时实时开仓）" }}
                                              columns={[
                                                { title: "时间", dataIndex: "entry_utc", width: 96, className: "tabular-nums" },
                                                { title: "策略名称", dataIndex: "strategy_name", width: 120, ellipsis: true, render: (v: string, r: any) => <Tag color="purple" style={{ fontSize: 10, margin: 0 }}>{v || r.champion}</Tag> },
                                                { title: "币种", dataIndex: "symbol", width: 64, render: (s: string) => <Text strong>{s.replace("USDT", "")}</Text> },
                                                { title: "方向", dataIndex: "side", width: 52, render: (d: string) => <Tag color={d === "BUY" ? "green" : "red"}>{d}</Tag> },
                                                { title: "开仓→现价", key: "px", width: 118, render: (_: any, r: any) => <span className="tabular-nums" style={{ fontSize: 11 }}>{r.entry_price}→{r.live_price}</span> },
                                                { title: "净浮盈", dataIndex: "unrealized_bps", width: 70, align: "right" as const, render: (v: number) => <Text strong style={{ color: valColor(v) }}>{fmtSigned(v, 1, "bp")}</Text> },
                                                {
                                                  title: "操作",
                                                  key: "op",
                                                  width: 50,
                                                  render: (_: any, r: any) => (
                                                    <Button size="small" type="link" danger style={{ padding: 0 }} onClick={() => handleEvoLiveClose(r.position_id)}>
                                                      平仓
                                                    </Button>
                                                  ),
                                                },
                                              ]}
                                            />
                                          </Card>

                                          <Card
                                            size="small"
                                            style={{ background: "#0b1220", borderColor: "#1e293b" }}
                                            title={
                                              <Radio.Group
                                                size="small"
                                                value={liveLedgerTab}
                                                onChange={(e) => setLiveLedgerTab(e.target.value)}
                                                options={[
                                                  { label: `真实前向成交 (${pa?.closed_count ?? 0})`, value: "forward" },
                                                  { label: `实时巡检日志 (${(pa?.audit_log || []).length})`, value: "audit" },
                                                  { label: `6h回放参考(非实盘)`, value: "replay" },
                                                ]}
                                                optionType="button"
                                              />
                                            }
                                          >
                                            {liveLedgerTab === "forward" && (
                                              <Table
                                                size="small"
                                                rowKey="trade_id"
                                                dataSource={pa?.closed_trades || []}
                                                pagination={{ pageSize: 4 }}
                                                scroll={{ x: 430 }}
                                                locale={{ emptyText: "示范模拟启动后尚未产生已平仓的真实前向成交（绝不用历史回放冒充）" }}
                                                columns={[
                                                  { title: "平仓时间", dataIndex: "exit_utc", width: 108, className: "tabular-nums" },
                                                  { title: "策略名称", dataIndex: "strategy_name", width: 130, ellipsis: true, render: (v: string, r: any) => <Tag color="purple" style={{ fontSize: 10, margin: 0 }}>{v || r.champion}</Tag> },
                                                  { title: "标的", dataIndex: "symbol", width: 60, render: (s: string) => s.replace("USDT", "") },
                                                  { title: "买卖", dataIndex: "side", width: 46, render: (d: string) => <Tag color={d === "BUY" ? "green" : "red"}>{d === "BUY" ? "买" : "卖"}</Tag> },
                                                  { title: "退出", dataIndex: "exit_reason", width: 74, render: (e: string) => <Tag style={{ fontSize: 10 }}>{e}</Tag> },
                                                  { title: "净(bp)", dataIndex: "net_bps", width: 64, align: "right" as const, render: (v: number) => <Text strong style={{ color: valColor(v) }}>{fmtSigned(v, 1)}</Text> },
                                                  { title: "盈亏($)", dataIndex: "pnl_usd", width: 64, align: "right" as const, render: (v: number) => <span style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span> },
                                                ]}
                                              />
                                            )}
                                            {liveLedgerTab === "audit" && (
                                              <Table
                                                size="small"
                                                rowKey={(r: any, i) => `${r.ts_utc}_${i}`}
                                                dataSource={pa?.audit_log || []}
                                                pagination={{ pageSize: 4 }}
                                                scroll={{ x: 520 }}
                                                locale={{ emptyText: "点击「启动前向示范模拟(60s)」或「单次前向巡检」开始记录每分钟实时审计日志" }}
                                                columns={[
                                                  { title: "时间 (UTC)", dataIndex: "ts_utc", width: 135, className: "tabular-nums" },
                                                  { title: "选择的策略", dataIndex: "strategy_name", width: 145, ellipsis: true, render: (v: string) => <Tag color="purple" style={{ fontSize: 10, margin: 0 }}>{v || "-"}</Tag> },
                                                  { title: "信号读数", dataIndex: "top_signal", width: 175, ellipsis: true },
                                                  { title: "执行结果", dataIndex: "result", ellipsis: true },
                                                ]}
                                              />
                                            )}
                                            {liveLedgerTab === "replay" && (
                                              <Table
                                                size="small"
                                                rowKey={(r: any, i) => `${r.entry_utc}_${r.side}_${i}`}
                                                dataSource={lv.replay_fills || []}
                                                pagination={{ pageSize: 4 }}
                                                scroll={{ x: 430 }}
                                                locale={{ emptyText: "近 6 小时该币种在当前高边际门槛下未触发回放信号" }}
                                                columns={[
                                                  { title: "参考入场", dataIndex: "entry_utc", width: 108, className: "tabular-nums" },
                                                  { title: "方向", dataIndex: "side", width: 48, render: (d: string) => <Tag>{d === "BUY" ? "买" : "卖"}</Tag> },
                                                  { title: "参考价", key: "p", width: 116, render: (_: any, r: any) => <span className="tabular-nums" style={{ fontSize: 11 }}>{r.entry_price}→{r.exit_price}</span> },
                                                  { title: "参考净", dataIndex: "net_bps", width: 68, align: "right" as const, render: (v: number) => <span style={{ color: valColor(v) }}>{fmtSigned(v, 1)}bp</span> },
                                                ]}
                                              />
                                            )}
                                          </Card>
                                        </Space>
                                      </Col>
                                    </Row>
                                  </Space>
                                )}
                              </Card>

                              {/* ==================== SECTION B: 10-DIRECTION MULTI-PARADIGM ARENA ==================== */}
                              {!sm ? (
                                <div style={{ textAlign: "center", padding: 50 }}><Spin /></div>
                              ) : (
                                <>
                                  <Row gutter={[12, 12]}>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title={`抹茶 ${sm.fee_oneway_bps}bp 净收益`} value={fmtSigned(eo?.avg_net_bps, 2, "bp")} valueStyle={{ color: valColor(eo?.avg_net_bps), fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>毛收益 {fmtSigned(eo?.avg_gross_bps, 2, "bp")} · {eo?.trades_per_day}笔/天</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="Taker 1bp 年化(0.2x)" value={fmtSigned(eo?.annualized_return_pct, 1, "%")} valueStyle={{ color: valColor(eo?.annualized_return_pct), fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>区间 {fmtSigned(eo?.return_pct, 2, "%")} · Maker 0bp 年化 {fmtSigned(mo?.annualized_return_pct, 1, "%")}</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="胜率 / 高盈亏比" value={`${eo?.win_rate_pct}% / ${eo?.payoff_ratio}x`} valueStyle={{ color: "#a78bfa", fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>均盈 +{eo?.avg_win_bps} / 均亏 {eo?.avg_loss_bps}bp</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="年化夏普 (1bp Taker)" value={fmtSigned(eo?.ann_sharpe, 2)} valueStyle={{ color: valColor(eo?.ann_sharpe), fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>Maker 0bp 夏普 {fmtSigned(mo?.ann_sharpe, 2)} · PF {eo?.profit_factor}</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="最大回撤 / Calmar" value={`-${eo?.max_dd_pct}%`} valueStyle={{ color: "#f59e0b", fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>Calmar {eo?.calmar} · 静态回撤 -{so?.max_dd_pct}%</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="日胜率 / 晋级次数" value={`${eo?.daily_win_rate_pct}%`} suffix={`/ ${sm.promotions_count}次`} valueStyle={{ color: "#38bdf8", fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>95%CI [{eo?.ci95_low}, {eo?.ci95_high}]</Text>
                                      </Card>
                                    </Col>
                                  </Row>

                                  <Row gutter={[12, 12]}>
                                    <Col xs={24} lg={13}>
                                      <Card size="small" className="studio-card" title="60 天 10 方向滚动自进化冠军 vs 静态冻结黑盒 V0（完全未知 OOS 净值对照）">
                                        <EChartBox option={evolverEquityOption} height={310} />
                                      </Card>
                                    </Col>
                                    <Col xs={24} lg={11}>
                                      <Card size="small" className="studio-card" title="10 大演化方向 60 天独立 OOS 收益横向对比（全部诚实展示）">
                                        <EChartBox option={evolverDirectionsOption} height={310} />
                                      </Card>
                                    </Col>
                                  </Row>

                                  <Card size="small" className="studio-card" title="每轮 10 方向全量化指标竞技总榜（60 天独立盲测表现 + 实时 10 日影子 Fitness 评分）">
                                    <Table
                                      size="small"
                                      rowKey="direction_id"
                                      dataSource={sm.directions_60d_ranking || []}
                                      pagination={false}
                                      scroll={{ x: "max-content" }}
                                      columns={[
                                        {
                                          title: "演化方向",
                                          dataIndex: "label",
                                          width: 240,
                                          render: (v: string, r: any) => (
                                            <Space direction="vertical" size={0}>
                                              <Space size={4}>
                                                <Text strong style={{ color: r.direction_id === sm.active_champion_source ? "#00c896" : "#f1f5f9" }}>{v}</Text>
                                                {r.direction_id === sm.active_champion_source && <Tag color="success" style={{ fontSize: 10, margin: 0 }}>现任冠军源</Tag>}
                                              </Space>
                                              <Text type="secondary" style={{ fontSize: 11 }}>{r.desc}</Text>
                                            </Space>
                                          ),
                                        },
                                        { title: "流派", dataIndex: "category", width: 88, render: (c: string) => <Tag color="geekblue">{c}</Tag> },
                                        { title: "因子/窗", key: "fw", width: 86, render: (_: any, r: any) => <Text type="secondary" style={{ fontSize: 11 }}>{r.feature_count}维/{r.lookback_days}d</Text> },
                                        { title: "出场结构", dataIndex: "exit_profile", width: 96, render: (p: string) => <Tag>{p}</Tag> },
                                        { title: "日均笔", dataIndex: "trades_per_day", width: 68, align: "right" as const, className: "tabular-nums" },
                                        { title: "胜率", dataIndex: "win_rate_pct", width: 64, align: "right" as const, className: "tabular-nums", render: (v: number) => `${v}%` },
                                        { title: "盈亏比", dataIndex: "payoff_ratio", width: 68, align: "right" as const, render: (v: number) => <Text strong style={{ color: v >= 1.4 ? "#a78bfa" : "#cbd5e1" }}>{v}x</Text> },
                                        { title: "60d均净", dataIndex: "avg_net_bps", width: 78, align: "right" as const, render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</Text> },
                                        { title: "PF", dataIndex: "profit_factor", width: 56, align: "right" as const, className: "tabular-nums" },
                                        { title: "60d收益", dataIndex: "return_60d_pct", width: 78, align: "right" as const, render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2, "%")}</Text> },
                                        { title: "最大回撤", dataIndex: "max_dd_pct", width: 74, align: "right" as const, className: "tabular-nums", render: (v: number) => `-${v}%` },
                                        {
                                          title: "10日影子分",
                                          dataIndex: "fitness_10d",
                                          width: 86,
                                          align: "right" as const,
                                          render: (v: number, r: any) =>
                                            r.vetoed_10d ? <Tag color="error">VETO</Tag> : <Text strong style={{ color: "#00c896" }}>{fmtSigned(v, 2)}</Text>,
                                        },
                                      ]}
                                    />
                                  </Card>

                                  <Row gutter={[12, 12]}>
                                    <Col xs={24} lg={13}>
                                      <Card size="small" className="studio-card" title={`进化晋级与保优日志 (${(sm.evolution_ledger || []).length} 次换帅，其余周期全部拦截噪音重训)`}>
                                        <Table
                                          size="small"
                                          rowKey={(r: any, i) => `${r.cycle}_${i}`}
                                          dataSource={sm.evolution_ledger || []}
                                          pagination={{ pageSize: 6 }}
                                          scroll={{ x: "max-content" }}
                                          locale={{ emptyText: "全部 268 轮中初代冠军 V0 始终未被 10 方向挑战者超越（严格保优，零盲目覆盖）" }}
                                          columns={[
                                            { title: "UTC 时间", dataIndex: "timestamp_utc", width: 135, className: "tabular-nums" },
                                            { title: "原冠军", dataIndex: "old_champion", width: 145, render: (v: string) => <Tag>{v}</Tag> },
                                            { title: "新晋冠军", dataIndex: "new_champion", width: 165, render: (v: string) => <Tag color="success">{v}</Tag> },
                                            { title: "新Fitness", dataIndex: "new_fitness", width: 82, align: "right" as const, render: (v: number) => <Text strong style={{ color: "#00c896" }}>{fmtSigned(v, 2)}</Text> },
                                            { title: "进化原因", dataIndex: "reason", ellipsis: true },
                                          ]}
                                        />
                                      </Card>
                                    </Col>
                                    <Col xs={24} lg={11}>
                                      <Card size="small" className="studio-card" title="自进化引擎最近 60d OOS 高频成交明细">
                                        <Table
                                          size="small"
                                          rowKey={(r: any, i) => `${r.entry_time}_${r.symbol}_${i}`}
                                          dataSource={sm.recent_trades || []}
                                          pagination={{ pageSize: 6 }}
                                          scroll={{ x: "max-content" }}
                                          columns={[
                                            { title: "UTC", dataIndex: "entry_utc", width: 130, className: "tabular-nums" },
                                            { title: "币种", dataIndex: "symbol", width: 82 },
                                            { title: "方向", dataIndex: "direction", width: 68, render: (d: string) => <Tag color={d === "LONG" ? "green" : "red"}>{d}</Tag> },
                                            { title: "预测边际", dataIndex: "pred_edge_bps", width: 78, align: "right" as const, render: (v: number) => `+${v}bp` },
                                            { title: "实测净(bp)", dataIndex: "net_bps", width: 86, align: "right" as const, render: (v: number) => <Text strong style={{ color: valColor(v) }}>{fmtSigned(v, 1)}</Text> },
                                            { title: "冠军版本", dataIndex: "champion", width: 140, ellipsis: true },
                                          ]}
                                        />
                                      </Card>
                                    </Col>
                                  </Row>
                                </>
                              )}
                            </Space>
                          );
                        })(),
                      },
                      {
                        key: "rules",
                        label: "经典低费率高频模型（HFT_CASCADE_RUNNER / XS_2H）",
                        children: (
                          <Space direction="vertical" size={14} style={{ width: "100%" }}>
                            <Alert
                              type="info"
                              showIcon
                              style={{ background: "#111c2e", borderColor: "#1e3a5f" }}
                              message={
                                <span>
                                  <strong>零未来泄漏高频研究实验室（低胜率·高盈亏比 & 日内多笔稳定复利）</strong>：
                                  基于真实 <strong>518,403 条 1 分钟 K 线（BTC/ETH/SOL/BNB · 90天）</strong> + <strong>14 活跃币 180 天面板</strong>（已封禁含起点泄漏的 <code>taker_ls_5m</code>，已自动剔除冻结币 <code>TONUSDT</code>，严格次根开盘价成交 + 保守先止损后止盈）。
                                </span>
                              }
                            />

                            <Card size="small" className="studio-card">
                              <Row gutter={[12, 12]} align="middle" justify="space-between">
                                <Col>
                                  <Space wrap>
                                    <Text type="secondary">选择手续费档位:</Text>
                                    <Radio.Group
                                      size="small"
                                      value={hftTier}
                                      onChange={(e) => setHftTier(e.target.value)}
                                      optionType="button"
                                      buttonStyle="solid"
                                      options={(hftData?.tiers || [
                                        { tier_id: "fee_0.3bps", label: "十万分之3 (0.3bp/边)" },
                                        { tier_id: "fee_1.0bps", label: "万分之1 (1.0bp/边)" },
                                        { tier_id: "fee_5.0bps_ref", label: "万分之5 (散户对照)" },
                                      ]).map((t: any) => ({
                                        value: t.tier_id,
                                        label: t.tier_id === "fee_0.3bps" ? "十万分之3 (0.3bp)" : t.tier_id === "fee_1.0bps" ? "万分之1 (1.0bp)" : t.tier_id === "fee_5.0bps_ref" ? "万分之5 (对照)" : t.label,
                                      }))}
                                    />
                                  </Space>
                                </Col>
                                <Col>
                                  <Space wrap size={6}>
                                    <Text type="secondary" style={{ fontSize: 12 }}>单边费(bp):</Text>
                                    <InputNumber size="small" style={{ width: 64 }} min={0} max={10} step={0.1} value={hftCustomFee} onChange={(v) => setHftCustomFee(v ?? 0.3)} />
                                    <Text type="secondary" style={{ fontSize: 12 }}>滑点(bp):</Text>
                                    <InputNumber size="small" style={{ width: 64 }} min={0} max={5} step={0.1} value={hftCustomSlip} onChange={(v) => setHftCustomSlip(v ?? 0.2)} />
                                    <Text type="secondary" style={{ fontSize: 12 }}>SL:</Text>
                                    <InputNumber size="small" style={{ width: 60 }} min={0.3} max={2.0} step={0.05} value={hftSlMult} onChange={(v) => setHftSlMult(v ?? 0.75)} />
                                    <Text type="secondary" style={{ fontSize: 12 }}>TP倍:</Text>
                                    <InputNumber size="small" style={{ width: 60 }} min={1.5} max={6.0} step={0.2} value={hftTpMult} onChange={(v) => setHftTpMult(v ?? 3.2)} />
                                    <Button size="small" type="primary" icon={<FireOutlined />} loading={loadingHft} onClick={handleRunHftCustom}>
                                      重跑高频模型
                                    </Button>
                                  </Space>
                                </Col>
                              </Row>
                            </Card>

                            {loadingHft && !hftData ? (
                              <div style={{ textAlign: "center", padding: 60 }}><Spin size="large" tip="正在运行 518,403 根 1 分钟 K 线高频回测..." /></div>
                            ) : (
                              <>
                                {hftActiveStrat && (
                                  <Row gutter={[12, 12]}>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="当前模型 OOS 均净" value={fmtSigned(hftActiveStrat.avg_net_bps, 2, " bp")} valueStyle={{ color: valColor(hftActiveStrat.avg_net_bps), fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>毛收益 {fmtSigned(hftActiveStrat.avg_gross_bps, 2)} · 成本 -{hftActiveStrat.avg_cost_bps}</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="日均交易频次" value={hftActiveStrat.trades_per_day} suffix="笔/天" valueStyle={{ color: "#38bdf8", fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>OOS 总 {hftActiveStrat.oos_trades} 笔 · 均持 {hftActiveStrat.avg_hold_min}m</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="胜率 / 盈亏比" value={`${hftActiveStrat.win_rate_pct}%`} suffix={`/ ${hftActiveStrat.payoff_ratio}x`} valueStyle={{ color: "#a78bfa", fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>均盈 +{hftActiveStrat.avg_win_bps} / 均亏 {hftActiveStrat.avg_loss_bps}bp</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="年化夏普 / 日胜率" value={fmtSigned(hftActiveStrat.ann_sharpe, 2)} valueStyle={{ color: valColor(hftActiveStrat.ann_sharpe), fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>盈利天数占比 {hftActiveStrat.daily_win_rate_pct}% · PF {hftActiveStrat.profit_factor}</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="折算年化 (0.2x仓)" value={fmtSigned(hftActiveStrat.annualized_return_pct, 1, "%")} valueStyle={{ color: valColor(hftActiveStrat.annualized_return_pct), fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>OOS 区间收益 {fmtSigned(hftActiveStrat.return_oos_pct, 2, "%")}</Text>
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="最大回撤 / Calmar" value={`-${hftActiveStrat.max_dd_pct}%`} valueStyle={{ color: "#f59e0b", fontSize: 18 }} />
                                        <Text type="secondary" style={{ fontSize: 11 }}>Calmar {hftActiveStrat.calmar} · 95%CI [{hftActiveStrat.ci95_low}, {hftActiveStrat.ci95_high}]</Text>
                                      </Card>
                                    </Col>
                                  </Row>
                                )}

                                <Row gutter={[12, 12]}>
                                  <Col xs={24} lg={13}>
                                    <Card
                                      size="small"
                                      className="studio-card"
                                      title={`${hftActiveStrat?.name || ""} — 三档费率 OOS 净值对比`}
                                      extra={<Text type="secondary" style={{ fontSize: 11 }}>起始 $10,000 · 0.2x 仓位</Text>}
                                    >
                                      <EChartBox option={hftTierCompareOption} height={300} />
                                    </Card>
                                  </Col>
                                  <Col xs={24} lg={11}>
                                    <Card
                                      size="small"
                                      className="studio-card"
                                      title={`${hftActiveStrat?.name || ""} — 每日净盈亏分布 (盈利天 ${hftActiveStrat?.daily_win_rate_pct ?? 0}%)`}
                                    >
                                      <EChartBox option={hftDailyPnlOption} height={300} />
                                    </Card>
                                  </Col>
                                </Row>

                                <Card
                                  size="small"
                                  className="studio-card"
                                  title="高频研究模型 OOS 成绩总表（点击任意策略切换上方双图与下方逐笔明细）"
                                >
                                  <Table
                                    size="small"
                                    rowKey="name"
                                    dataSource={hftTierRows}
                                    pagination={false}
                                    scroll={{ x: "max-content" }}
                                    rowClassName="clickable-row"
                                    onRow={(rec) => ({ onClick: () => setHftSelectedName(rec.name) })}
                                    columns={[
                                      {
                                        title: "高频模型",
                                        dataIndex: "name",
                                        width: 245,
                                        render: (v: string, r: any) => (
                                          <Space direction="vertical" size={0}>
                                            <Space size={6}>
                                              <Text strong style={{ color: v === hftSelectedName ? "#00c896" : "#f1f5f9" }}>{v}</Text>
                                              {v === hftSelectedName && <Tag color="success" style={{ fontSize: 10, margin: 0 }}>当前查看</Tag>}
                                            </Space>
                                            <Text type="secondary" style={{ fontSize: 11 }}>{r.title_cn}</Text>
                                          </Space>
                                        ),
                                      },
                                      { title: "样本域", dataIndex: "universe_label", width: 175, render: (s: string) => <Tag>{s}</Tag> },
                                      {
                                        title: "样本内均净",
                                        key: "is_avg",
                                        width: 95,
                                        align: "right" as const,
                                        render: (_: any, r: any) => <span className="tabular-nums" style={{ color: valColor(r.is_summary?.avg_net_bps) }}>{fmtSigned(r.is_summary?.avg_net_bps, 2, "bp")}</span>,
                                      },
                                      { title: "日均频次", dataIndex: "trades_per_day", width: 85, align: "right" as const, className: "tabular-nums", render: (v: number) => `${v} 笔/天` },
                                      { title: "胜率", dataIndex: "win_rate_pct", width: 68, align: "right" as const, className: "tabular-nums", render: (v: number) => `${v}%` },
                                      { title: "盈亏比", dataIndex: "payoff_ratio", width: 72, align: "right" as const, render: (v: number) => <Text strong style={{ color: v >= 1.3 ? "#a78bfa" : "#cbd5e1" }}>{v}x</Text> },
                                      { title: "OOS毛(bp)", dataIndex: "avg_gross_bps", width: 85, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span> },
                                      { title: "OOS净(bp)", dataIndex: "avg_net_bps", width: 88, align: "right" as const, render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</Text> },
                                      { title: "PF", dataIndex: "profit_factor", width: 58, align: "right" as const, className: "tabular-nums" },
                                      { title: "年化(0.2x)", dataIndex: "annualized_return_pct", width: 88, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 1, "%")}</span> },
                                      { title: "最大回撤", dataIndex: "max_dd_pct", width: 82, align: "right" as const, className: "tabular-nums", render: (v: number) => `-${v}%` },
                                      { title: "年化夏普", dataIndex: "ann_sharpe", width: 82, align: "right" as const, render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</Text> },
                                      { title: "日胜率", dataIndex: "daily_win_rate_pct", width: 72, align: "right" as const, className: "tabular-nums", render: (v: number) => `${v}%` },
                                    ]}
                                  />
                                </Card>

                                <Card size="small" className="studio-card" title={`${hftActiveStrat?.name || ""} — 最近 120 笔 OOS 高频逐笔成交明细`}>
                                  <Table
                                    size="small"
                                    rowKey={(r: any, i) => `${r.entry_time}_${r.symbol}_${i}`}
                                    dataSource={hftActiveStrat?.recent_trades || []}
                                    pagination={{ pageSize: 12 }}
                                    scroll={{ x: "max-content" }}
                                    columns={[
                                      { title: "入场 UTC", dataIndex: "entry_utc", width: 145, className: "tabular-nums" },
                                      { title: "标的 / 篮子", dataIndex: "symbol", width: 220, ellipsis: true },
                                      { title: "方向", dataIndex: "direction", width: 88, render: (d: string) => <Tag color={d === "LONG" ? "green" : d === "SHORT" ? "red" : "geekblue"}>{d}</Tag> },
                                      { title: "持仓", dataIndex: "holding_min", width: 72, align: "right" as const, render: (m: number) => `${m}m` },
                                      { title: "退出方式", dataIndex: "exit_reason", width: 115, render: (e: string) => <Tag color={e === "WIDE_TP" || e === "TRAIL_WIN" ? "success" : e === "TIGHT_SL" ? "error" : "default"}>{e}</Tag> },
                                      { title: "MFE(bp)", dataIndex: "mfe_bps", width: 82, align: "right" as const, className: "tabular-nums", render: (v: number) => `+${v}` },
                                      { title: "MAE(bp)", dataIndex: "mae_bps", width: 82, align: "right" as const, className: "tabular-nums" },
                                      { title: "毛收益(bp)", dataIndex: "gross_bps", width: 88, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span> },
                                      { title: "成本(bp)", dataIndex: "cost_bps", width: 80, align: "right" as const, className: "tabular-nums", render: (v: number) => `-${v}` },
                                      { title: "净收益(bp)", dataIndex: "net_bps", width: 92, align: "right" as const, render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</Text> },
                                    ]}
                                  />
                                </Card>
                              </>
                            )}
                          </Space>
                        ),
                      },
                    ]}
                  />
                </Space>
              )}

              {/* ==================== PAGE 1: OVERVIEW ==================== */}
              {activeTab === "overview" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Alert
                    type="info"
                    showIcon
                    style={{ background: "#111c2e", borderColor: "#1e3a5f" }}
                    message={
                      <span>
                        <strong>严格科学盲测协议</strong>：前 90 天训练/观察 ({exp.date_span.split(" ")[0]} → {exp.summary?.oos_split_date})，
                        后 90 天整整 3 个自然月完全冻结 OOS 测试。系统<strong>绝不隐藏失败策略</strong>、绝不针对 OOS 调参；
                        所有异步数据源均启用严格时效守卫（资金费率 12h / 基差 2h 过期自动清零，杜绝脏数据虚假收益）。
                      </span>
                    }
                  />

                  <Row gutter={[12, 12]}>
                    <Col xs={24} sm={12} lg={6}>
                      <Card size="small" className="studio-kpi-card">
                        <Statistic
                          title="免费多源数据湖"
                          value={`${exp.n_days}天 × ${exp.symbols?.length || 15}币`}
                          valueStyle={{ color: "#38bdf8", fontSize: 20 }}
                          suffix={<Text type="secondary" style={{ fontSize: 11 }}>Coinbase ✓</Text>}
                        />
                        <Text type="secondary" style={{ fontSize: 11 }}>
                          面板 {(exp.summary?.panel_rows || 0).toLocaleString()} 行 × {exp.summary?.panel_cols || 64} 因子
                        </Text>
                      </Card>
                    </Col>
                    <Col xs={24} sm={12} lg={6}>
                      <Card size="small" className="studio-kpi-card">
                        <Statistic
                          title="三层消息与事件情报"
                          value={exp.summary?.news_events_count || 0}
                          suffix="条"
                          valueStyle={{ color: "#a78bfa", fontSize: 20 }}
                        />
                        <Text type="secondary" style={{ fontSize: 11 }}>
                          宏观日历 + 免费实时RSS + 15币内生异动
                        </Text>
                      </Card>
                    </Col>
                    <Col xs={24} sm={12} lg={6}>
                      <Card size="small" className="studio-kpi-card">
                        <Statistic
                          title={`当前执行档 OOS 通过率 (${EXEC_SHORT[execProfile]})`}
                          value={strategies.filter((s) => s.passed_oos).length}
                          suffix={`/ ${strategies.length}`}
                          valueStyle={{
                            color: strategies.some((s) => s.passed_oos) ? "#00c896" : "#f59e0b",
                            fontSize: 20,
                          }}
                        />
                        <Text type="secondary" style={{ fontSize: 11 }}>
                          须同时满足 OOS&gt;0, PF≥1.05, 95%CI下界&gt;0
                        </Text>
                      </Card>
                    </Col>
                    <Col xs={24} sm={12} lg={6}>
                      <Card size="small" className="studio-kpi-card">
                        <Statistic
                          title={`最佳单策略 90d OOS (${bestStrat?.name || "-"})`}
                          value={fmtSigned(bestStrat?.oos_avg_net_bps, 2, " bps")}
                          valueStyle={{ color: valColor(bestStrat?.oos_avg_net_bps), fontSize: 20 }}
                        />
                        <Text type="secondary" style={{ fontSize: 11 }}>
                          PF {bestStrat?.oos_profit_factor?.toFixed(2) || "-"} · 90d 样本内{" "}
                          {fmtSigned(bestStrat?.metrics?.in_sample_90d?.avg_net_bps, 1, "bp")}
                        </Text>
                      </Card>
                    </Col>
                  </Row>

                  <Row gutter={[12, 12]}>
                    <Col xs={24} lg={14}>
                      <Card
                        size="small"
                        className="studio-card"
                        title="90 天完全未知 OOS 组合净值曲线（3 档执行成本对比）"
                        extra={<Text type="secondary" style={{ fontSize: 11 }}>起始资金 $10,000 · 单笔 $2,000 名义</Text>}
                      >
                        <EChartBox option={overviewEquityOption} height={310} />
                      </Card>
                    </Col>
                    <Col xs={24} lg={10}>
                      <Card
                        size="small"
                        className="studio-card"
                        title={`OOS 分月单笔净收益演化 (${EXEC_SHORT[execProfile]})`}
                        extra={<Text type="secondary" style={{ fontSize: 11 }}>揭示 9 月趋势 vs 10–12 月体制切换</Text>}
                      >
                        <EChartBox option={monthlyOosOption} height={310} />
                      </Card>
                    </Col>
                  </Row>

                  <Row gutter={[12, 12]}>
                    <Col xs={24} lg={16}>
                      <Card
                        size="small"
                        className="studio-card"
                        title={`策略与组合 90d OOS 成绩单 (${EXEC_LABELS[execProfile]})`}
                        extra={<Text type="secondary" style={{ fontSize: 11 }}>点击任意行直达「回测明细与压力实验室」</Text>}
                      >
                        <Table
                          size="small"
                          rowKey="strategy_id"
                          dataSource={strategies}
                          columns={overviewStratCols}
                          pagination={false}
                          scroll={{ x: "max-content" }}
                          rowClassName="clickable-row"
                          onRow={(rec) => ({
                            onClick: () => {
                              setSelectedStrategyId(rec.strategy_id);
                              setActiveTab("backtest");
                            },
                          })}
                        />
                      </Card>
                    </Col>
                    <Col xs={24} lg={8}>
                      <Card
                        size="small"
                        className="studio-card"
                        title="最新三层消息与异动快讯"
                        extra={
                          <Button type="link" size="small" onClick={() => setActiveTab("market")}>
                            全部情报 →
                          </Button>
                        }
                      >
                        <Table
                          size="small"
                          rowKey="event_id"
                          dataSource={(overview.recent_news || []).slice(0, 7)}
                          pagination={false}
                          showHeader={false}
                          rowClassName="clickable-row"
                          onRow={(rec) => ({ onClick: () => openEventImpact(rec) })}
                          columns={[
                            {
                              title: "事件",
                              render: (_: any, r: any) => (
                                <div>
                                  <Space size={4}>
                                    <Tag color={LAYER_META[r.layer]?.color || "default"} style={{ fontSize: 10, lineHeight: "16px" }}>
                                      {LAYER_META[r.layer]?.label || r.layer}
                                    </Tag>
                                    <Text type="secondary" style={{ fontSize: 10 }}>{r.timestamp_utc?.slice(0, 16)}</Text>
                                  </Space>
                                  <div style={{ fontSize: 12, color: "#e2e8f0", marginTop: 2 }}>{r.title}</div>
                                </div>
                              ),
                            },
                          ]}
                        />
                      </Card>
                    </Col>
                  </Row>
                </Space>
              )}

              {/* ==================== PAGE 2: MARKET & NEWS RADAR ==================== */}
              {activeTab === "market" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Card size="small" className="studio-card">
                    <Row gutter={[12, 12]} align="middle" justify="space-between">
                      <Col>
                        <Space wrap>
                          <Text type="secondary">交易对:</Text>
                          <Select
                            size="small"
                            style={{ width: 130 }}
                            value={marketSymbol}
                            onChange={setMarketSymbol}
                            options={(exp.symbols || ["BTCUSDT"]).map((s: string) => ({ label: s, value: s }))}
                          />
                          <Text type="secondary">窗口:</Text>
                          <Radio.Group
                            size="small"
                            value={marketDays}
                            onChange={(e) => setMarketDays(e.target.value)}
                            options={[
                              { label: "30天", value: 30 },
                              { label: "90天", value: 90 },
                              { label: "180天", value: 180 },
                            ]}
                            optionType="button"
                          />
                          <Text type="secondary">情报层:</Text>
                          <Select
                            size="small"
                            style={{ width: 140 }}
                            value={newsLayer}
                            onChange={setNewsLayer}
                            options={[
                              { label: "全部 3 层事件", value: "ALL" },
                              { label: "宏观日历", value: "MACRO_CALENDAR" },
                              { label: "加密实时新闻", value: "CRYPTO_NEWS" },
                              { label: "内生异动雷达", value: "ENDOGENOUS_SHOCK" },
                              { label: "自定义事件", value: "CUSTOM" },
                            ]}
                          />
                        </Space>
                      </Col>
                      <Col>
                        <Space>
                          <Button size="small" icon={<CloudSyncOutlined />} onClick={() => handleRunJob("REFRESH_NEWS")}>
                            拉取免费 RSS 实时新闻
                          </Button>
                          <Button size="small" type="primary" icon={<PlusOutlined />} onClick={() => setAddNewsOpen(true)}>
                            录入宏观/自定义事件
                          </Button>
                        </Space>
                      </Col>
                    </Row>
                  </Card>

                  <Card
                    size="small"
                    className="studio-card"
                    title={`${marketSymbol} 1H 永续 K 线 × 消息/宏观/异动事件叠加 (TradingView Lightweight Charts)`}
                    extra={<Text type="secondary" style={{ fontSize: 11 }}>黄点=宏观日历 · 绿箭=正向事件 · 红箭=负向/异动事件</Text>}
                  >
                    {loadingMarket ? (
                      <div style={{ textAlign: "center", padding: 60 }}><Spin /></div>
                    ) : (
                      <TradingViewChart
                        candles={marketData?.candles || []}
                        markers={marketData?.markers || []}
                        height={380}
                      />
                    )}
                  </Card>

                  <Card size="small" className="studio-card" title={`${marketSymbol} 永续溢价 · 资金费率 · Coinbase 现货溢价 · 因果消息衰减曲线`}>
                    <EChartBox option={marketSubOption} height={240} />
                  </Card>

                  <Card
                    size="small"
                    className="studio-card"
                    title={`三层消息与异动事件库 (${newsList.length} 条)`}
                    extra={<Text type="secondary" style={{ fontSize: 11 }}>点击任意事件查看 -24h → +48h 市场冲击与衰减曲线</Text>}
                  >
                    <Table
                      size="small"
                      rowKey="event_id"
                      dataSource={newsList}
                      pagination={{ pageSize: 12, showSizeChanger: false }}
                      rowClassName="clickable-row"
                      onRow={(rec) => ({ onClick: () => openEventImpact(rec) })}
                      columns={[
                        { title: "UTC 时间", dataIndex: "timestamp_utc", width: 155, className: "tabular-nums" },
                        {
                          title: "层级",
                          dataIndex: "layer",
                          width: 115,
                          render: (l: string) => <Tag color={LAYER_META[l]?.color || "default"}>{LAYER_META[l]?.label || l}</Tag>,
                        },
                        { title: "类别", dataIndex: "category", width: 130, render: (c: string) => <Tag>{c}</Tag> },
                        { title: "事件标题", dataIndex: "title", ellipsis: true },
                        { title: "影响币种", dataIndex: "symbols", width: 110, ellipsis: true },
                        {
                          title: "级别",
                          dataIndex: "impact_tier",
                          width: 72,
                          render: (t: number) => <Badge status={t === 1 ? "error" : t === 2 ? "warning" : "default"} text={`T${t}`} />,
                        },
                        {
                          title: "极性/惊喜",
                          key: "sent",
                          width: 95,
                          align: "right" as const,
                          render: (_: any, r: any) => {
                            const v = r.surprise_score || r.sentiment || 0;
                            return <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span>;
                          },
                        },
                        { title: "半衰期", dataIndex: "half_life_hours", width: 78, align: "right" as const, render: (h: number) => `${h}h` },
                        { title: "来源", dataIndex: "source", width: 150, ellipsis: true },
                      ]}
                    />
                  </Card>
                </Space>
              )}

              {/* ==================== PAGE 3: STRATEGY REGISTRY ==================== */}
              {activeTab === "registry" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Card
                    size="small"
                    className="studio-card"
                    title="策略全生命周期注册中心 (SQLite 持久化治理 · 透明披露失败原因)"
                    extra={
                      <Radio.Group
                        size="small"
                        value={registryFilterExec}
                        onChange={(e) => setRegistryFilterExec(e.target.value)}
                        optionType="button"
                        options={[
                          { label: "全部执行档", value: "ALL" },
                          { label: "Hybrid 7bp", value: "hybrid_taker_maker_7bps" },
                          { label: "Taker 12bp", value: "taker_12bps" },
                          { label: "VIP 4bp", value: "vip_4bps" },
                        ]}
                      />
                    }
                  >
                    <Table
                      size="small"
                      rowKey="strategy_id"
                      dataSource={filteredRegistryStrategies}
                      pagination={false}
                      scroll={{ x: 1150 }}
                      columns={[
                        {
                          title: "策略",
                          dataIndex: "name",
                          width: 210,
                          render: (v: string, r: any) => (
                            <Button
                              type="link"
                              style={{ padding: 0, fontWeight: 600 }}
                              onClick={() => {
                                setSelectedStrategyId(r.strategy_id);
                                setActiveTab("backtest");
                              }}
                            >
                              {v}
                            </Button>
                          ),
                        },
                        {
                          title: "执行档",
                          dataIndex: "exec_profile",
                          width: 105,
                          render: (p: string) => <Tag color="geekblue">{EXEC_SHORT[p] || p}</Tag>,
                        },
                        { title: "周期", dataIndex: "horizon_label", width: 85 },
                        {
                          title: "生命周期状态 (可切换)",
                          dataIndex: "status",
                          width: 155,
                          render: (s: string, r: any) => (
                            <Select
                              size="small"
                              style={{ width: 135 }}
                              value={s}
                              onChange={(val) => handleStatusChange(r.strategy_id, val)}
                              options={["DRAFT", "BACKTESTED", "OOS_PASSED", "PAPER_READY", "RETIRED"].map((st) => ({
                                value: st,
                                label: <Tag color={STATUS_COLORS[st]} style={{ margin: 0 }}>{st}</Tag>,
                              }))}
                            />
                          ),
                        },
                        {
                          title: "90d样本内",
                          key: "is90",
                          width: 110,
                          align: "right" as const,
                          render: (_: any, r: any) => (
                            <span className="tabular-nums" style={{ color: valColor(r.metrics?.in_sample_90d?.avg_net_bps) }}>
                              {fmtSigned(r.metrics?.in_sample_90d?.avg_net_bps, 2, "bp")}
                            </span>
                          ),
                        },
                        { title: "OOS笔数", dataIndex: "oos_trades", width: 80, align: "right" as const, className: "tabular-nums" },
                        {
                          title: "OOS均净",
                          dataIndex: "oos_avg_net_bps",
                          width: 95,
                          align: "right" as const,
                          render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2, "bp")}</Text>,
                        },
                        {
                          title: "PF",
                          dataIndex: "oos_profit_factor",
                          width: 65,
                          align: "right" as const,
                          className: "tabular-nums",
                          render: (v: number) => v.toFixed(2),
                        },
                        {
                          title: "最大回撤",
                          dataIndex: "oos_max_dd_pct",
                          width: 85,
                          align: "right" as const,
                          className: "tabular-nums",
                          render: (v: number) => `-${v.toFixed(2)}%`,
                        },
                        {
                          title: "失败/未晋级原因（严格透明）",
                          dataIndex: "failure_reasons",
                          render: (arr: string[]) =>
                            arr && arr.length > 0 ? (
                              <Space size={[4, 4]} wrap>
                                {arr.map((x, i) => (
                                  <Tag color="volcano" key={i} style={{ fontSize: 11 }}>{x}</Tag>
                                ))}
                              </Space>
                            ) : (
                              <Tag icon={<CheckCircleOutlined />} color="success">通过全部 OOS 闸门</Tag>
                            ),
                        },
                      ]}
                    />
                  </Card>

                  <Row gutter={[12, 12]}>
                    <Col xs={24} lg={14}>
                      <Card size="small" className="studio-card" title={`各子策略 90d OOS 分月演化对照 (${EXEC_SHORT[execProfile]})`}>
                        <EChartBox option={monthlyOosOption} height={290} />
                      </Card>
                    </Col>
                    <Col xs={24} lg={10}>
                      <Card size="small" className="studio-card" title="STRAT_XS_WF_RIDGE 最新 45d 滚动截面因子权重（严格因果无泄漏）">
                        {(() => {
                          const xs = strategies.find((s) => s.name === "STRAT_XS_WF_RIDGE") || strategies.find((s) => s.name === "STRAT_XS_LOWVOL_MOM");
                          const weights = xs?.metrics?.factor_weights || [];
                          if (!weights.length) return <Empty description="无权重记录" />;
                          return (
                            <Table
                              size="small"
                              rowKey="feature"
                              dataSource={weights}
                              pagination={false}
                              columns={[
                                { title: "15币截面因子 (Strictly Causal)", dataIndex: "feature" },
                                {
                                  title: "Ridge 权重",
                                  dataIndex: "weight",
                                  align: "right" as const,
                                  render: (w: number) => <span className="tabular-nums" style={{ color: valColor(w) }}>{fmtSigned(w, 4)}</span>,
                                },
                              ]}
                            />
                          );
                        })()}
                      </Card>
                    </Col>
                  </Row>
                </Space>
              )}

              {/* ==================== PAGE 4: BACKTEST & STRESS LAB ==================== */}
              {activeTab === "backtest" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Card size="small" className="studio-card">
                    <Space wrap align="center">
                      <Text type="secondary">选择策略与执行档:</Text>
                      <Select
                        style={{ width: 420 }}
                        value={selectedStrategyId}
                        onChange={(v) => {
                          setSelectedStrategyId(v);
                          setTradeFilterSym("ALL");
                        }}
                        options={allStrategies.map((s) => ({
                          value: s.strategy_id,
                          label: `${s.name}  [${EXEC_SHORT[s.exec_profile] || s.exec_profile}]  · OOS ${fmtSigned(s.oos_avg_net_bps, 1, "bp")} (${s.status})`,
                        }))}
                      />
                      {strategyDetail && (
                        <>
                          <Tag color={STATUS_COLORS[strategyDetail.status]}>{strategyDetail.status}</Tag>
                          <Text type="secondary" style={{ fontSize: 12 }}>
                            毛收益 {fmtSigned(strategyDetail.metrics?.avg_gross_oos_bps, 2, "bp")} | 交易成本{" "}
                            -{Number(strategyDetail.metrics?.avg_cost_oos_bps || 0).toFixed(2)}bp | 资金费{" "}
                            {fmtSigned(-(strategyDetail.metrics?.avg_funding_oos_bps || 0), 2, "bp")}
                          </Text>
                        </>
                      )}
                    </Space>
                  </Card>

                  {loadingDetail || !strategyDetail ? (
                    <div style={{ textAlign: "center", padding: 60 }}><Spin /></div>
                  ) : (
                    <>
                      <Row gutter={[12, 12]}>
                        <Col xs={12} md={4}>
                          <Card size="small" className="studio-kpi-card">
                            <Statistic title="90d 样本内均净" value={fmtSigned(strategyDetail.metrics?.in_sample_90d?.avg_net_bps, 2, "bp")} valueStyle={{ fontSize: 18, color: valColor(strategyDetail.metrics?.in_sample_90d?.avg_net_bps) }} />
                          </Card>
                        </Col>
                        <Col xs={12} md={4}>
                          <Card size="small" className="studio-kpi-card">
                            <Statistic title="90d OOS 均净" value={fmtSigned(strategyDetail.oos_avg_net_bps, 2, "bp")} valueStyle={{ fontSize: 18, color: valColor(strategyDetail.oos_avg_net_bps) }} />
                          </Card>
                        </Col>
                        <Col xs={12} md={4}>
                          <Card size="small" className="studio-kpi-card">
                            <Statistic title="OOS 胜率" value={`${(strategyDetail.oos_win_rate * 100).toFixed(1)}%`} valueStyle={{ fontSize: 18 }} />
                          </Card>
                        </Col>
                        <Col xs={12} md={4}>
                          <Card size="small" className="studio-kpi-card">
                            <Statistic title="Profit Factor" value={strategyDetail.oos_profit_factor.toFixed(2)} valueStyle={{ fontSize: 18, color: strategyDetail.oos_profit_factor >= 1.05 ? "#00c896" : "#ff4d6a" }} />
                          </Card>
                        </Col>
                        <Col xs={12} md={4}>
                          <Card size="small" className="studio-kpi-card">
                            <Statistic title="OOS 累计收益" value={fmtSigned(strategyDetail.oos_return_pct, 2, "%")} valueStyle={{ fontSize: 18, color: valColor(strategyDetail.oos_return_pct) }} />
                          </Card>
                        </Col>
                        <Col xs={12} md={4}>
                          <Card size="small" className="studio-kpi-card">
                            <Statistic title="最大回撤" value={`-${strategyDetail.oos_max_dd_pct.toFixed(2)}%`} valueStyle={{ fontSize: 18, color: "#f59e0b" }} />
                          </Card>
                        </Col>
                      </Row>

                      <Row gutter={[12, 12]}>
                        <Col xs={24} lg={13}>
                          <Card size="small" className="studio-card" title="90 天 OOS 净值与回撤双轴曲线">
                            <EChartBox option={detailEquityOption} height={310} />
                          </Card>
                        </Col>
                        <Col xs={24} lg={11}>
                          <Card size="small" className="studio-card" title={`14 项极端成本与丢单压力测试 (${(strategyDetail.stress_tests || []).length} 组)`}>
                            <Table
                              size="small"
                              rowKey="case"
                              dataSource={strategyDetail.stress_tests || []}
                              pagination={false}
                              scroll={{ x: 460, y: 270 }}
                              columns={[
                                { title: "压力情景", dataIndex: "case", width: 125 },
                                { title: "费率", dataIndex: "fee_mult", width: 48, render: (v: number) => `${v}x` },
                                { title: "滑点", dataIndex: "slip_mult", width: 48, render: (v: number) => `${v}x` },
                                { title: "丢单", dataIndex: "drop_rate", width: 48, render: (v: number) => `${(v * 100).toFixed(0)}%` },
                                {
                                  title: "均净(bp)",
                                  dataIndex: "avg_net_bps",
                                  width: 78,
                                  align: "right" as const,
                                  render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span>,
                                },
                                { title: "PF", dataIndex: "pf", align: "right" as const, width: 50, className: "tabular-nums", render: (v: number) => v.toFixed(2) },
                                {
                                  title: "回撤",
                                  dataIndex: "max_dd_pct",
                                  align: "right" as const,
                                  width: 64,
                                  className: "tabular-nums",
                                  render: (v: number) => `-${v.toFixed(1)}%`,
                                },
                              ]}
                            />
                          </Card>
                        </Col>
                      </Row>

                      <Card
                        size="small"
                        className="studio-card"
                        title={`OOS 逐笔交易明细 (${filteredTrades.length} 笔) — 点击任意一笔弹出 TradingView K 线与同期消息回放`}
                        extra={
                          <Select
                            size="small"
                            style={{ width: 170 }}
                            value={tradeFilterSym}
                            onChange={setTradeFilterSym}
                            options={[{ label: "全部币种", value: "ALL" }, ...tradeSymbols.map((s) => ({ label: s, value: s }))]}
                          />
                        }
                      >
                        <Table
                          size="small"
                          rowKey={(r, i) => `${r.entry_time}_${r.symbol}_${i}`}
                          dataSource={filteredTrades}
                          pagination={{ pageSize: 15, showSizeChanger: false }}
                          rowClassName="clickable-row"
                          onRow={(rec) => ({ onClick: () => openTradeReplay(rec) })}
                          columns={[
                            { title: "入场 UTC", dataIndex: "entry_time", width: 150, render: fmtUtc, className: "tabular-nums" },
                            { title: "标的 / 组合", dataIndex: "symbol", ellipsis: true },
                            {
                              title: "方向",
                              dataIndex: "direction",
                              width: 115,
                              render: (d: string) => (
                                <Tag color={d === "LONG" ? "green" : d === "SHORT" ? "red" : "geekblue"}>{d}</Tag>
                              ),
                            },
                            { title: "市场阶段", dataIndex: "regime", width: 135, render: (r: string) => <Tag>{r}</Tag> },
                            { title: "持仓", dataIndex: "holding_hours", width: 68, align: "right" as const, render: (h: number) => `${Number(h).toFixed(1)}h` },
                            { title: "退出方式", dataIndex: "exit_reason", width: 115 },
                            {
                              title: "毛收益(bp)",
                              dataIndex: "gross_bps",
                              width: 90,
                              align: "right" as const,
                              render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 1)}</span>,
                            },
                            {
                              title: "成本(bp)",
                              dataIndex: "cost_bps",
                              width: 80,
                              align: "right" as const,
                              className: "tabular-nums",
                              render: (v: number) => `-${Number(v).toFixed(1)}`,
                            },
                            {
                              title: "净收益(bp)",
                              dataIndex: "net_bps",
                              width: 95,
                              align: "right" as const,
                              render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 1)}</Text>,
                            },
                          ]}
                        />
                      </Card>
                    </>
                  )}
                </Space>
              )}

              {/* ==================== PAGE 6: PHASE 2 REAL-TIME PAPER TRADING & L2 AUDIT ==================== */}
              {activeTab === "paper" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  {(() => {
                    const acc = paperState?.account;
                    const audit = paperState?.audit;
                    const openPos: any[] = paperState?.open_positions || [];
                    const orders: any[] = paperState?.orders || [];
                    const tickers: any[] = acc?.live_tickers || [];
                    const decayColor: Record<string, string> = {
                      COLLECTING_SAMPLES: "blue",
                      HEALTHY: "success",
                      COST_DRIFT_WARN: "warning",
                      DECAY_ALERT: "error",
                    };
                    return (
                      <>
                        <Alert
                          type={acc?.kill_switch_triggered ? "error" : "info"}
                          showIcon
                          style={{ background: acc?.kill_switch_triggered ? "#2b1218" : "#111c2e", borderColor: acc?.kill_switch_triggered ? "#7f1d1d" : "#1e3a5f" }}
                          message={
                            acc?.kill_switch_triggered
                              ? `风控熔断已触发 (${acc.kill_reason})：已自动全平所有模拟仓位并停止引擎，请复核后重置模拟账户。`
                              : "真实 L2 盘口模拟与 8h 资金费引擎：严格零实盘密钥、零真实资金下单。支持 Binance Top-20 真实买卖盘口深度逐档撮合、下单延迟模拟、Maker 挂单超时转 Taker 补单、实时 72h 15m 因子刷新与 8h 资金费扣收。"
                          }
                        />

                        <Card size="small" className="studio-card">
                          <Row gutter={[12, 12]} align="middle" justify="space-between">
                            <Col>
                              <Space wrap size={[6, 6]}>
                                {acc?.kill_switch_triggered ? (
                                  <Tag color="error">风控熔断 HALTED</Tag>
                                ) : acc?.is_running ? (
                                  <Tag color="success">24/7 自动运行中 (60s)</Tag>
                                ) : (
                                  <Tag color="default">待机 / 已暂停</Tag>
                                )}
                                <Tag color="cyan">行情: {acc?.last_feed_source || "INIT"}</Tag>
                                <Tag color="purple">因子: {acc?.factor_source || "INIT"}</Tag>
                                <Tag color="geekblue">
                                  {acc?.order_mode || "HYBRID_MAKER_FALLBACK"} · {acc?.latency_ms ?? 250}ms
                                </Tag>
                                <Tag color={acc?.sample_mode === "REPLAY_VERIFY" ? "gold" : "green"}>
                                  {acc?.sample_mode || "LIVE_FORWARD"}
                                </Tag>
                              </Space>
                            </Col>
                            <Col>
                              <Space wrap>
                                {!acc?.is_running ? (
                                  <Button
                                    type="primary"
                                    size="small"
                                    icon={<PlayCircleOutlined />}
                                    loading={loadingPaper}
                                    disabled={acc?.kill_switch_triggered}
                                    onClick={() => handlePaperAction("start")}
                                  >
                                    启动 24/7 模拟盘
                                  </Button>
                                ) : (
                                  <Button
                                    danger
                                    size="small"
                                    icon={<PauseCircleOutlined />}
                                    loading={loadingPaper}
                                    onClick={() => handlePaperAction("stop")}
                                  >
                                    暂停模拟盘
                                  </Button>
                                )}
                                <Button size="small" icon={<ThunderboltOutlined />} loading={loadingPaper} onClick={() => handlePaperAction("tick")}>
                                  扫描并 L2 撮合
                                </Button>
                                <Button size="small" icon={<ExperimentOutlined />} loading={loadingPaper} onClick={() => handleRunReplayVerify(12)}>
                                  12周期(24天) L2+资金费全链路演练
                                </Button>
                                <Button
                                  size="small"
                                  icon={<SettingOutlined />}
                                  onClick={() => {
                                    if (acc) {
                                      paperCfgForm.setFieldsValue({
                                        notional_usd: acc.notional_usd,
                                        max_positions: acc.max_positions,
                                        max_dd_kill_pct: acc.max_dd_kill_pct,
                                        exec_profile: acc.exec_profile,
                                        enabled_strategies: acc.enabled_strategies,
                                        latency_ms: acc.latency_ms ?? 250,
                                        order_mode: acc.order_mode ?? "HYBRID_MAKER_FALLBACK",
                                      });
                                    }
                                    setPaperCfgOpen(true);
                                  }}
                                >
                                  风控与 L2 配置
                                </Button>
                                <Button size="small" onClick={() => handlePaperAction("reset")}>
                                  重置 $10,000
                                </Button>
                              </Space>
                            </Col>
                          </Row>
                        </Card>

                        <Tabs
                          activeKey={paperSubTab}
                          onChange={setPaperSubTab}
                          items={[
                            {
                              key: "desk",
                              label: "实时模拟盘与 L2 委托台",
                              children: (
                                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                                  <Row gutter={[12, 12]}>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="模拟总权益" value={acc?.equity_usd ?? 10000} precision={2} prefix="$" valueStyle={{ color: "#f8fafc", fontSize: 18 }} />
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="已实现盈亏(含资金费)" value={acc?.realized_pnl_usd ?? 0} precision={2} prefix="$" valueStyle={{ color: valColor(acc?.realized_pnl_usd), fontSize: 18 }} />
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="当前浮动盈亏" value={acc?.unrealized_pnl_usd ?? 0} precision={2} prefix="$" valueStyle={{ color: valColor(acc?.unrealized_pnl_usd), fontSize: 18 }} />
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="8h 累计资金费 / 费用" value={acc?.total_funding_usd ?? 0} precision={2} prefix="$" valueStyle={{ color: valColor(acc?.total_funding_usd), fontSize: 18 }} suffix={<Text type="secondary" style={{ fontSize: 11 }}>费${(acc?.total_fees_usd ?? 0).toFixed(2)}</Text>} />
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <Statistic title="活跃持仓 / 已平样本" value={`${openPos.length} / ${audit?.closed_samples_count ?? 0}`} valueStyle={{ color: "#38bdf8", fontSize: 18 }} />
                                      </Card>
                                    </Col>
                                    <Col xs={12} md={4}>
                                      <Card size="small" className="studio-kpi-card">
                                        <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 4 }}>
                                          回撤熔断 ({(acc?.max_dd_pct ?? 0).toFixed(2)}% / {acc?.max_dd_kill_pct ?? 8}%)
                                        </div>
                                        <Progress
                                          percent={Math.min(100, Math.round(((acc?.max_dd_pct ?? 0) / Math.max(acc?.max_dd_kill_pct ?? 8, 1)) * 100))}
                                          status={acc?.kill_switch_triggered ? "exception" : "active"}
                                          size="small"
                                        />
                                      </Card>
                                    </Col>
                                  </Row>

                                  <Row gutter={[12, 12]}>
                                    <Col xs={24} lg={11}>
                                      <Card size="small" className="studio-card" title="模拟账户净值与回撤轨迹">
                                        {(paperState?.snapshots || []).length > 0 ? (
                                          <EChartBox option={paperEquityOption} height={290} />
                                        ) : (
                                          <Empty description="点击「扫描并 L2 撮合」或「12周期演练」生成曲线" />
                                        )}
                                      </Card>
                                    </Col>
                                    <Col xs={24} lg={13}>
                                      <Card size="small" className="studio-card" title={`15 币种实时行情、资金费率与截面目标信号 (${tickers.length} 币)`}>
                                        <Table
                                          size="small"
                                          rowKey="symbol"
                                          dataSource={tickers}
                                          pagination={false}
                                          scroll={{ x: 560, y: 255 }}
                                          columns={[
                                            { title: "币种", dataIndex: "symbol", width: 90, render: (s: string) => <Text strong>{s}</Text> },
                                            { title: "标记价", dataIndex: "mark_price", width: 88, align: "right" as const, className: "tabular-nums", render: (v: number) => Number(v).toFixed(v >= 100 ? 2 : 4) },
                                            { title: "24h%", dataIndex: "chg_24h_pct", width: 70, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2, "%")}</span> },
                                            { title: "费率(bp)", dataIndex: "funding_rate_bps", width: 70, align: "right" as const, className: "tabular-nums", render: (v: number) => fmtSigned(v, 2) },
                                            { title: "Alpha分", dataIndex: "alpha_score", width: 70, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span> },
                                            { title: "方向", dataIndex: "target_side", width: 70, render: (d: string) => <Tag color={d === "LONG" ? "green" : d === "SHORT" ? "red" : "default"}>{d}</Tag> },
                                            { title: "权重", dataIndex: "target_weight", width: 68, align: "right" as const, className: "tabular-nums", render: (w: number) => (w !== 0 ? `${(w * 100).toFixed(1)}%` : "-") },
                                          ]}
                                        />
                                      </Card>
                                    </Col>
                                  </Row>

                                  <Card size="small" className="studio-card" title={`当前活跃模拟持仓 (${openPos.length} 笔 · 美元中性低波篮子)`}>
                                    <Table
                                      size="small"
                                      rowKey="position_id"
                                      dataSource={openPos}
                                      pagination={false}
                                      scroll={{ x: "max-content" }}
                                      locale={{ emptyText: "当前空仓，点击「扫描并 L2 撮合」按最新截面信号建仓" }}
                                      columns={[
                                        { title: "币种", dataIndex: "symbol", width: 95, render: (s: string) => <Text strong>{s}</Text> },
                                        { title: "方向", dataIndex: "direction", width: 75, render: (d: string) => <Tag color={d === "LONG" ? "green" : "red"}>{d}</Tag> },
                                        { title: "名义($)", dataIndex: "notional_usd", width: 90, align: "right" as const, className: "tabular-nums", render: (v: number) => `$${Number(v).toFixed(2)}` },
                                        { title: "L2开仓价", dataIndex: "entry_price", width: 100, align: "right" as const, className: "tabular-nums" },
                                        { title: "最新标记价", dataIndex: "mark_price", width: 100, align: "right" as const, className: "tabular-nums" },
                                        { title: "已结资金费($)", dataIndex: "funding_accrued_usd", width: 105, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 3)}</span> },
                                        { title: "浮盈(bp)", dataIndex: "unrealized_bps", width: 85, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2)}</span> },
                                        { title: "浮盈($)", dataIndex: "unrealized_pnl_usd", width: 85, align: "right" as const, render: (v: number) => <Text strong className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 2, "$")}</Text> },
                                        {
                                          title: "操作",
                                          width: 90,
                                          render: (_: any, r: any) => (
                                            <Button danger size="small" onClick={() => handleManualClosePaper(r.position_id)}>
                                              市价平仓
                                            </Button>
                                          ),
                                        },
                                      ]}
                                    />
                                  </Card>

                                  <Card size="small" className="studio-card" title={`真实 L2 撮合与 8h 资金费审计日志 (${orders.length} 条)`}>
                                    <Table
                                      size="small"
                                      rowKey="order_id"
                                      dataSource={orders}
                                      pagination={{ pageSize: 12 }}
                                      scroll={{ x: "max-content" }}
                                      columns={[
                                        { title: "UTC 时间", dataIndex: "timestamp_utc", width: 150, className: "tabular-nums" },
                                        { title: "币种", dataIndex: "symbol", width: 88 },
                                        {
                                          title: "动作",
                                          dataIndex: "action",
                                          width: 105,
                                          render: (a: string) => (
                                            <Tag color={a === "OPEN" ? "blue" : a === "FUNDING_8H" ? "purple" : a === "KILL_SWITCH" ? "error" : "orange"}>{a}</Tag>
                                          ),
                                        },
                                        { title: "方向", dataIndex: "direction", width: 70, render: (d: string) => <Tag color={d === "LONG" ? "green" : "red"}>{d}</Tag> },
                                        { title: "成交类型", dataIndex: "order_type", width: 165, render: (t: string) => <Tag color={t === "L2_MAKER_PASSIVE" ? "success" : "default"}>{t}</Tag> },
                                        { title: "信号价", dataIndex: "signal_price", width: 92, align: "right" as const, className: "tabular-nums" },
                                        { title: "L2成交价", dataIndex: "price", width: 92, align: "right" as const, className: "tabular-nums" },
                                        { title: "价差(bp)", dataIndex: "spread_bps", width: 74, align: "right" as const, className: "tabular-nums" },
                                        { title: "滑点偏差(bp)", dataIndex: "impl_shortfall_bps", width: 92, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: v > 2 ? "#ff4d6a" : v < 0 ? "#00c896" : "#cbd5e1" }}>{fmtSigned(v, 2)}</span> },
                                        { title: "档数", dataIndex: "levels_consumed", width: 54, align: "right" as const, className: "tabular-nums" },
                                        { title: "费用($)", dataIndex: "fee_usd", width: 74, align: "right" as const, className: "tabular-nums" },
                                        { title: "已实现($)", dataIndex: "realized_pnl_usd", width: 86, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: valColor(v) }}>{fmtSigned(v, 3)}</span> },
                                        { title: "盘口源", dataIndex: "book_source", width: 155, ellipsis: true },
                                      ]}
                                    />
                                  </Card>
                                </Space>
                              ),
                            },
                            {
                              key: "audit",
                              label: "真实 L2 盘口深度与样本衰减审计",
                              children: (
                                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                                  <Card
                                    size="small"
                                    className="studio-card"
                                    title="前向样本收集进度与策略衰减审计"
                                    extra={
                                      <Space>
                                        <Tag color={decayColor[audit?.decay_status || "COLLECTING_SAMPLES"]}>
                                          {audit?.decay_status || "COLLECTING_SAMPLES"}
                                        </Tag>
                                        <Tag color={audit?.sample_mode === "REPLAY_VERIFY" ? "gold" : "green"}>
                                          模式: {audit?.sample_mode || "LIVE_FORWARD"}
                                        </Tag>
                                      </Space>
                                    }
                                  >
                                    <Alert
                                      type={audit?.decay_status === "DECAY_ALERT" ? "error" : audit?.decay_status === "COST_DRIFT_WARN" ? "warning" : "info"}
                                      showIcon
                                      style={{ marginBottom: 12 }}
                                      message={audit?.decay_note || "等待采集模拟盘平仓样本..."}
                                    />
                                    <Row gutter={[12, 12]}>
                                      <Col xs={12} md={4}>
                                        <Card size="small" className="studio-kpi-card">
                                          <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 4 }}>
                                            独立平仓样本 ({audit?.closed_samples_count ?? 0} / {audit?.target_samples ?? 30})
                                          </div>
                                          <Progress
                                            percent={Math.min(100, Math.round(((audit?.closed_samples_count ?? 0) / Math.max(audit?.target_samples ?? 30, 1)) * 100))}
                                            size="small"
                                          />
                                        </Card>
                                      </Col>
                                      <Col xs={12} md={4}>
                                        <Card size="small" className="studio-kpi-card">
                                          <Statistic title="实测 L2 平均价差" value={audit?.avg_spread_bps ?? 0} precision={2} suffix="bp" valueStyle={{ fontSize: 18, color: "#38bdf8" }} />
                                        </Card>
                                      </Col>
                                      <Col xs={12} md={4}>
                                        <Card size="small" className="studio-kpi-card">
                                          <Statistic title="实测滑点 vs 假设(1bp)" value={fmtSigned(audit?.avg_impl_shortfall_bps, 2, "bp")} valueStyle={{ fontSize: 18, color: (audit?.avg_impl_shortfall_bps ?? 0) > 2 ? "#ff4d6a" : "#00c896" }} />
                                        </Card>
                                      </Col>
                                      <Col xs={12} md={4}>
                                        <Card size="small" className="studio-kpi-card">
                                          <Statistic title="Maker 实际成交率" value={audit?.maker_fill_rate_pct ?? 0} precision={1} suffix="%" valueStyle={{ fontSize: 18, color: "#a78bfa" }} />
                                        </Card>
                                      </Col>
                                      <Col xs={12} md={4}>
                                        <Card size="small" className="studio-kpi-card">
                                          <Statistic title="平仓实测均净 (胜率)" value={fmtSigned(audit?.realized_closed_avg_bps, 1, "bp")} valueStyle={{ fontSize: 18, color: valColor(audit?.realized_closed_avg_bps) }} suffix={<Text type="secondary" style={{ fontSize: 11 }}>{audit?.realized_win_rate_pct ?? 0}%</Text>} />
                                        </Card>
                                      </Col>
                                      <Col xs={12} md={4}>
                                        <Card size="small" className="studio-kpi-card">
                                          <Statistic title="回测 OOS 基准期望" value={fmtSigned(audit?.backtest_expected_avg_net_bps, 1, "bp")} valueStyle={{ fontSize: 18, color: "#00c896" }} />
                                        </Card>
                                      </Col>
                                    </Row>
                                  </Card>

                                  <Card
                                    size="small"
                                    className="studio-card"
                                    title="15 币种 L2 订单簿深度与资金容量探测仪 (Top-20 逐档吃穿测算)"
                                    extra={
                                      <Space wrap>
                                        <Text type="secondary" style={{ fontSize: 12 }}>单腿名义:</Text>
                                        <Select
                                          size="small"
                                          style={{ width: 105 }}
                                          value={l2Notional}
                                          onChange={(v) => {
                                            setL2Notional(v);
                                            loadL2Probe(v, l2Latency);
                                          }}
                                          options={[
                                            { label: "$2,000", value: 2000 },
                                            { label: "$10,000", value: 10000 },
                                            { label: "$50,000", value: 50000 },
                                            { label: "$100,000", value: 100000 },
                                          ]}
                                        />
                                        <Text type="secondary" style={{ fontSize: 12 }}>延迟:</Text>
                                        <Select
                                          size="small"
                                          style={{ width: 92 }}
                                          value={l2Latency}
                                          onChange={(v) => {
                                            setL2Latency(v);
                                            loadL2Probe(l2Notional, v);
                                          }}
                                          options={[100, 250, 500, 1000].map((ms) => ({ label: `${ms}ms`, value: ms }))}
                                        />
                                        <Button size="small" type="primary" loading={loadingProbe} onClick={() => loadL2Probe(l2Notional, l2Latency)}>
                                          重新探测 L2 盘口
                                        </Button>
                                      </Space>
                                    }
                                  >
                                    <Row gutter={[12, 12]}>
                                      <Col xs={24} lg={11}>
                                        <EChartBox option={l2ProbeOption} height={310} />
                                      </Col>
                                      <Col xs={24} lg={13}>
                                        <Table
                                          size="small"
                                          rowKey="symbol"
                                          dataSource={l2Probe?.rows || []}
                                          pagination={false}
                                          scroll={{ x: 640, y: 275 }}
                                          columns={[
                                            { title: "币种", dataIndex: "symbol", width: 90, render: (s: string) => <Text strong>{s}</Text> },
                                            { title: "盘口源", dataIndex: "book_source", width: 110, render: (s: string) => <Tag color={s === "BINANCE_L2_LIVE" ? "success" : "default"}>{s === "BINANCE_L2_LIVE" ? "LIVE L2" : "FALLBACK"}</Tag> },
                                            { title: "价差(bp)", dataIndex: "spread_bps", width: 72, align: "right" as const, className: "tabular-nums" },
                                            { title: "Top5深度($)", dataIndex: "top5_depth_usd", width: 98, align: "right" as const, className: "tabular-nums", render: (v: number) => `$${Number(v).toLocaleString()}` },
                                            { title: "吃穿冲击(bp)", dataIndex: "avg_impact_bps", width: 88, align: "right" as const, render: (v: number) => <span className="tabular-nums" style={{ color: v > 4 ? "#ff4d6a" : "#f59e0b" }}>{Number(v).toFixed(2)}</span> },
                                            { title: "档数", dataIndex: "levels_consumed", width: 52, align: "right" as const, className: "tabular-nums" },
                                            { title: "Taker双边(bp)", dataIndex: "est_rt_taker_bps", width: 92, align: "right" as const, className: "tabular-nums" },
                                            { title: "Hybrid双边(bp)", dataIndex: "est_rt_hybrid_bps", width: 96, align: "right" as const, className: "tabular-nums" },
                                          ]}
                                        />
                                      </Col>
                                    </Row>
                                  </Card>
                                </Space>
                              ),
                            },
                          ]}
                        />
                      </>
                    );
                  })()}
                </Space>
              )}

              {/* ==================== PAGE 5: DATA LAKE & JOB CENTER ==================== */}
              {activeTab === "data" && (
                <Space direction="vertical" size={14} style={{ width: "100%" }}>
                  <Row gutter={[12, 12]}>
                    <Col xs={24} md={12}>
                      <Card
                        size="small"
                        className="studio-card"
                        title="免费多源任务调度中心"
                        extra={
                          <Button size="small" icon={<ReloadOutlined />} onClick={loadCatalogAndJobs}>
                            刷新状态
                          </Button>
                        }
                      >
                        <Space wrap>
                          <Button type="primary" icon={<PlayCircleOutlined />} onClick={() => handleRunJob("RUN_EXPERIMENT")}>
                            重新运行 180d × 15币种 全量实验
                          </Button>
                          <Button icon={<CloudSyncOutlined />} onClick={() => handleRunJob("REFRESH_NEWS")}>
                            拉取最新免费 RSS & Binance 公告
                          </Button>
                        </Space>
                        <div style={{ marginTop: 14 }}>
                          <Table
                            size="small"
                            rowKey="job_id"
                            dataSource={jobs}
                            pagination={{ pageSize: 5 }}
                            scroll={{ x: "max-content" }}
                            columns={[
                              { title: "任务 ID", dataIndex: "job_id", width: 120 },
                              { title: "类型", dataIndex: "job_type", width: 140, render: (t: string) => <Tag>{t}</Tag> },
                              {
                                title: "状态",
                                dataIndex: "status",
                                width: 95,
                                render: (s: string) => (
                                  <Tag color={s === "DONE" ? "success" : s === "FAILED" ? "error" : "processing"}>{s}</Tag>
                                ),
                              },
                              {
                                title: "进度",
                                dataIndex: "progress_pct",
                                width: 110,
                                render: (p: number, r: any) => (
                                  <Progress percent={p} size="small" status={r.status === "FAILED" ? "exception" : undefined} />
                                ),
                              },
                              { title: "消息", dataIndex: "message", ellipsis: true },
                            ]}
                          />
                        </div>
                      </Card>
                    </Col>

                    <Col xs={24} md={12}>
                      <Card size="small" className="studio-card" title="历史实验审计台账 (Experiments Ledger)">
                        <Table
                          size="small"
                          rowKey="experiment_id"
                          dataSource={catalogData.experiments || []}
                          pagination={{ pageSize: 6 }}
                          scroll={{ x: "max-content" }}
                          columns={[
                            { title: "Experiment ID", dataIndex: "experiment_id", width: 215 },
                            { title: "时间跨度", dataIndex: "date_span", width: 195 },
                            { title: "天数", dataIndex: "n_days", width: 60 },
                            {
                              title: "零泄漏审计",
                              dataIndex: "contamination_passed",
                              width: 105,
                              render: (ok: number) =>
                                ok ? <Tag color="success">PASSED</Tag> : <Tag color="error">FAILED</Tag>,
                            },
                            { title: "创建时间", dataIndex: "created_at", ellipsis: true },
                          ]}
                        />
                      </Card>
                    </Col>
                  </Row>

                  <Card
                    size="small"
                    className="studio-card"
                    title={`Parquet 数据湖目录 (${filteredCatalog.length} 张免费多源表)`}
                    extra={
                      <Select
                        size="small"
                        style={{ width: 150 }}
                        value={catalogSymFilter}
                        onChange={setCatalogSymFilter}
                        options={[{ label: "全部币种", value: "ALL" }, ...catalogSymbols.map((s) => ({ label: s, value: s }))]}
                      />
                    }
                  >
                    <Table
                      size="small"
                      rowKey={(r) => `${r.symbol}_${r.source}`}
                      dataSource={filteredCatalog}
                      pagination={{ pageSize: 15 }}
                      columns={[
                        { title: "币种", dataIndex: "symbol", width: 115, render: (s: string) => <Text strong>{s}</Text> },
                        { title: "数据源", dataIndex: "source", width: 145, render: (s: string) => <Tag color="cyan">{s}</Tag> },
                        { title: "起始日期", dataIndex: "start_date", width: 115 },
                        { title: "结束日期", dataIndex: "end_date", width: 115 },
                        {
                          title: "记录行数",
                          dataIndex: "row_count",
                          width: 110,
                          align: "right" as const,
                          className: "tabular-nums",
                          render: (n: number) => Number(n).toLocaleString(),
                        },
                        {
                          title: "完整性",
                          dataIndex: "checksum_ok",
                          width: 85,
                          render: (ok: number) => (ok ? <Tag color="success">OK</Tag> : <Tag color="error">ERR</Tag>),
                        },
                        { title: "Parquet 路径", dataIndex: "file_path", ellipsis: true },
                      ]}
                    />
                  </Card>
                </Space>
              )}
            </>
          )}
        </Content>
      </Layout>

      {/* ==================== DRAWER: EVENT IMPACT (-24h -> +48h) ==================== */}
      <Drawer
        title={eventImpact?.event ? `事件冲击归因 — ${eventImpact.event.title}` : "事件冲击归因"}
        width={720}
        open={eventDrawerOpen}
        onClose={() => setEventDrawerOpen(false)}
        styles={{ body: { background: "#0d1320" }, header: { background: "#111827" } }}
      >
        {loadingImpact ? (
          <div style={{ textAlign: "center", padding: 60 }}><Spin /></div>
        ) : eventImpact?.event ? (
          <Space direction="vertical" size={14} style={{ width: "100%" }}>
            <Descriptions size="small" bordered column={2}>
              <Descriptions.Item label="UTC 时间">{eventImpact.event.timestamp_utc}</Descriptions.Item>
              <Descriptions.Item label="情报层">
                <Tag color={LAYER_META[eventImpact.event.layer]?.color}>
                  {LAYER_META[eventImpact.event.layer]?.label || eventImpact.event.layer}
                </Tag>
              </Descriptions.Item>
              <Descriptions.Item label="类别">{eventImpact.event.category}</Descriptions.Item>
              <Descriptions.Item label="观测标的">{eventImpact.symbol}</Descriptions.Item>
              <Descriptions.Item label="半衰期">{eventImpact.event.half_life_hours} 小时</Descriptions.Item>
              <Descriptions.Item label="来源">{eventImpact.event.source}</Descriptions.Item>
            </Descriptions>
            {eventImpact.window?.length > 0 ? (
              <Card size="small" title="事件前后 -24h → +48h 价格涨跌、永续溢价与因果衰减曲线">
                <EChartBox option={eventImpactOption} height={320} />
              </Card>
            ) : (
              <Empty description="该事件时间不在当前 180 天 K 线数据范围内（例如最新实时新闻）" />
            )}
            {eventImpact.event.notes && (
              <Alert type="info" showIcon message={eventImpact.event.notes} />
            )}
          </Space>
        ) : null}
      </Drawer>

      {/* ==================== DRAWER: TRADE K-LINE REPLAY ==================== */}
      <Drawer
        title={selectedTrade ? `逐笔成交回放 — ${selectedTrade.symbol} (${selectedTrade.direction})` : "成交回放"}
        width={780}
        open={tradeDrawerOpen}
        onClose={() => setTradeDrawerOpen(false)}
        styles={{ body: { background: "#0d1320" }, header: { background: "#111827" } }}
      >
        {loadingTradeCtx ? (
          <div style={{ textAlign: "center", padding: 60 }}><Spin /></div>
        ) : selectedTrade ? (
          <Space direction="vertical" size={14} style={{ width: "100%" }}>
            <Descriptions size="small" bordered column={3}>
              <Descriptions.Item label="入场 UTC">{fmtUtc(selectedTrade.entry_time)}</Descriptions.Item>
              <Descriptions.Item label="出场 UTC">{fmtUtc(selectedTrade.exit_time)}</Descriptions.Item>
              <Descriptions.Item label="净收益">
                <Text strong style={{ color: valColor(selectedTrade.net_bps) }}>
                  {fmtSigned(selectedTrade.net_bps, 2, " bps")}
                </Text>
              </Descriptions.Item>
              <Descriptions.Item label="市场阶段">{selectedTrade.regime}</Descriptions.Item>
              <Descriptions.Item label="退出原因">{selectedTrade.exit_reason}</Descriptions.Item>
              <Descriptions.Item label="持仓时长">{Number(selectedTrade.holding_hours).toFixed(1)} 小时</Descriptions.Item>
            </Descriptions>

            <Card size="small" title={`${tradeContext?.symbol || selectedTrade.symbol} 1H K线回放 (-36h → +24h)`}>
              <TradingViewChart
                candles={tradeContext?.candles || []}
                markers={tradeReplayMarkers}
                height={340}
              />
            </Card>

            <Card size="small" title={`该笔交易前后 24h 同期三层事件 (${(tradeContext?.nearby_news || []).length} 条)`}>
              <Table
                size="small"
                rowKey="event_id"
                dataSource={tradeContext?.nearby_news || []}
                pagination={false}
                columns={[
                  { title: "UTC", dataIndex: "timestamp_utc", width: 150 },
                  {
                    title: "层级",
                    dataIndex: "layer",
                    width: 105,
                    render: (l: string) => <Tag color={LAYER_META[l]?.color}>{LAYER_META[l]?.label || l}</Tag>,
                  },
                  { title: "事件标题", dataIndex: "title" },
                ]}
              />
            </Card>
          </Space>
        ) : null}
      </Drawer>

      {/* ==================== DRAWER: LIVE TRADING EXECUTION SOP ==================== */}
      <Drawer
        title="实盘交易过渡与每日操作执行手册 (SOP)"
        width={620}
        open={sopDrawerOpen}
        onClose={() => setSopDrawerOpen(false)}
        styles={{ body: { background: "#0d1320" }, header: { background: "#111827" } }}
      >
        <Space direction="vertical" size={14} style={{ width: "100%" }}>
          <Alert
            type="warning"
            showIcon
            message="安全原则：本系统当前为纯研究与模拟盘，不保存任何交易所私钥、不自动下真实资金单。待模拟盘攒满 30 笔前向样本且滑点/衰减审计为 HEALTHY 后，再按下方 SOP 过渡至手动或小资金实盘。"
          />
          {(dailySignals?.live_trading_sop || []).map((step: string, idx: number) => (
            <Card key={idx} size="small" className="studio-card">
              <Text style={{ color: "#e2e8f0", fontSize: 13 }}>{step}</Text>
            </Card>
          ))}
        </Space>
      </Drawer>

      {/* ==================== MODAL: PAPER TRADING RISK CONFIG ==================== */}
      <Modal
        title="模拟盘策略与风控熔断配置"
        open={paperCfgOpen}
        onCancel={() => setPaperCfgOpen(false)}
        onOk={() => paperCfgForm.submit()}
        okText="保存配置"
      >
        <Form form={paperCfgForm} layout="vertical" onFinish={handleSavePaperCfg}>
          <Form.Item name="enabled_strategies" label="启用策略组合（严格因果截面引擎）">
            <Select
              mode="multiple"
              options={[
                { label: "STRAT_XS_WF_RIDGE (45d 滚动自适应中性 · OOS +52bp)", value: "STRAT_XS_WF_RIDGE" },
                { label: "STRAT_XS_LOWVOL_MOM (低波动+动量零ML中性 · OOS +14bp)", value: "STRAT_XS_LOWVOL_MOM" },
              ]}
            />
          </Form.Item>
          <Row gutter={10}>
            <Col span={8}>
              <Form.Item name="notional_usd" label="组合总名义($)">
                <InputNumber min={500} max={50000} step={500} style={{ width: "100%" }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="max_positions" label="最大并发腿数">
                <InputNumber min={2} max={14} style={{ width: "100%" }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="max_dd_kill_pct" label="最大回撤熔断(%)">
                <InputNumber min={1} max={30} step={0.5} style={{ width: "100%" }} />
              </Form.Item>
            </Col>
          </Row>
          <Row gutter={10}>
            <Col span={12}>
              <Form.Item name="order_mode" label="L2 盘口撮合模式">
                <Select
                  options={[
                    { label: "Maker 优先 + 超时转 Taker 补单 (HYBRID)", value: "HYBRID_MAKER_FALLBACK" },
                    { label: "纯 L2 订单簿市价吃穿 (L2_TAKER_SWEEP)", value: "L2_TAKER_SWEEP" },
                  ]}
                />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item name="latency_ms" label="下单网络延迟模拟 (ms)">
                <Select options={[100, 250, 500, 1000].map((ms) => ({ label: `${ms} ms`, value: ms }))} />
              </Form.Item>
            </Col>
          </Row>
          <Form.Item name="exec_profile" label="模拟撮合费率档位">
            <Select
              options={[
                { label: "混合执行 Taker+Maker (~7 bps)", value: "hybrid_taker_maker_7bps" },
                { label: "纯 Taker 吃单 (12 bps)", value: "taker_12bps" },
                { label: "VIP 费率档 (4 bps)", value: "vip_4bps" },
              ]}
            />
          </Form.Item>
        </Form>
      </Modal>

      {/* ==================== MODAL: ADD CUSTOM NEWS / MACRO EVENT ==================== */}
      <Modal
        title="录入宏观数据 / 自定义市场事件（写入 SQLite 情报库）"
        open={addNewsOpen}
        onCancel={() => setAddNewsOpen(false)}
        onOk={() => newsForm.submit()}
        okText="保存事件"
      >
        <Form
          form={newsForm}
          layout="vertical"
          onFinish={handleCreateNews}
          initialValues={{
            timestamp_utc: "2026-12-16T19:00:00Z",
            category: "MACRO_FED",
            impact_tier: 1,
            symbols: "ALL",
            half_life_hours: 24,
            surprise_score: 0,
          }}
        >
          <Form.Item name="title" label="事件标题" rules={[{ required: true, message: "请输入事件标题" }]}>
            <Input placeholder="例如：FOMC 12月利率决议降息 25bp / 美国 11月核心 CPI 公布" />
          </Form.Item>
          <Row gutter={10}>
            <Col span={12}>
              <Form.Item name="timestamp_utc" label="UTC 时间 (ISO8601)" rules={[{ required: true }]}>
                <Input placeholder="2026-12-16T19:00:00Z" />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item name="category" label="类别">
                <Select
                  options={[
                    "MACRO_FED",
                    "MACRO_INFLATION",
                    "MACRO_LABOR",
                    "ETF_FLOW",
                    "REGULATORY",
                    "EXCHANGE",
                    "SECURITY",
                  ].map((c) => ({ label: c, value: c }))}
                />
              </Form.Item>
            </Col>
          </Row>
          <Row gutter={10}>
            <Col span={8}>
              <Form.Item name="impact_tier" label="重要等级 (1最高)">
                <Select options={[{ label: "T1 高冲击", value: 1 }, { label: "T2 中冲击", value: 2 }, { label: "T3 一般", value: 3 }]} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="symbols" label="关联币种">
                <Input placeholder="ALL 或 BTCUSDT,ETHUSDT" />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="half_life_hours" label="衰减半衰期(小时)">
                <InputNumber min={1} max={168} style={{ width: "100%" }} />
              </Form.Item>
            </Col>
          </Row>
          <Row gutter={10}>
            <Col span={8}>
              <Form.Item name="forecast_val" label="一致预期值 (可选)">
                <InputNumber style={{ width: "100%" }} step={0.1} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="actual_val" label="实际公布值 (可选)">
                <InputNumber style={{ width: "100%" }} step={0.1} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="surprise_score" label="手动方向/惊喜分 [-1,1]">
                <InputNumber min={-2} max={2} step={0.1} style={{ width: "100%" }} />
              </Form.Item>
            </Col>
          </Row>
          <Form.Item name="notes" label="备注">
            <Input.TextArea rows={2} placeholder="记录官方发布来源或研判逻辑" />
          </Form.Item>
        </Form>
      </Modal>
    </Layout>
  );
}
