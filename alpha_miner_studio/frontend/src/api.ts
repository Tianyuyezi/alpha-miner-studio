const BASE = "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return res.json();
}

export const api = {
  getOverview: (execProfile: string) =>
    request<any>(`/api/overview?exec_profile=${encodeURIComponent(execProfile)}`),
  getCandles: (symbol: string, days = 90) =>
    request<any>(`/api/market/candles?symbol=${encodeURIComponent(symbol)}&days=${days}`),
  getNews: (layer?: string) =>
    request<any>(`/api/news${layer ? `?layer=${encodeURIComponent(layer)}` : ""}`),
  addNews: (payload: any) =>
    request<any>("/api/news", { method: "POST", body: JSON.stringify(payload) }),
  getEventImpact: (eventId: string, symbol = "BTCUSDT") =>
    request<any>(`/api/news/${encodeURIComponent(eventId)}/impact?symbol=${encodeURIComponent(symbol)}`),
  getStrategies: (execProfile?: string) =>
    request<any>(`/api/strategies${execProfile ? `?exec_profile=${encodeURIComponent(execProfile)}` : ""}`),
  getStrategyDetail: (strategyId: string) =>
    request<any>(`/api/strategies/${encodeURIComponent(strategyId)}`),
  patchStrategyStatus: (strategyId: string, status: string) =>
    request<any>(`/api/strategies/${encodeURIComponent(strategyId)}/status`, {
      method: "PATCH",
      body: JSON.stringify({ status }),
    }),
  getTradeContext: (symbol: string, entryTime: number, exitTime: number) =>
    request<any>(`/api/backtest/trade-context?symbol=${encodeURIComponent(symbol)}&entry_time=${entryTime}&exit_time=${exitTime}`),
  getCatalog: () => request<any>("/api/data/catalog"),
  getJobs: () => request<any>("/api/jobs"),
  runJob: (jobType: string) =>
    request<any>("/api/jobs/run", { method: "POST", body: JSON.stringify({ job_type: jobType }) }),
  // Phase 2 Paper Trading
  getPaperState: () => request<any>("/api/paper/state"),
  startPaper: () => request<any>("/api/paper/start", { method: "POST" }),
  stopPaper: () => request<any>("/api/paper/stop", { method: "POST" }),
  tickPaper: () => request<any>("/api/paper/tick", { method: "POST" }),
  resetPaper: () => request<any>("/api/paper/reset", { method: "POST" }),
  closePaperPosition: (positionId: string) =>
    request<any>(`/api/paper/close/${encodeURIComponent(positionId)}`, { method: "POST" }),
  updatePaperConfig: (payload: any) =>
    request<any>("/api/paper/config", { method: "PATCH", body: JSON.stringify(payload) }),
  getPaperAudit: () => request<any>("/api/paper/audit"),
  probeL2Liquidity: (notionalUsd = 2000, latencyMs = 250) =>
    request<any>(`/api/paper/l2-probe?notional_usd=${notionalUsd}&latency_ms=${latencyMs}`),
  runPaperReplayVerify: (steps = 10) =>
    request<any>(`/api/paper/replay-verify?steps=${steps}`, { method: "POST" }),
  // Daily Signals, Historical Buy/Sell Chart & Local Black-Box Router
  getDailySignals: (capitalUsd = 10000, grossExposurePct = 20) =>
    request<any>(`/api/signals/daily?capital_usd=${capitalUsd}&gross_exposure_pct=${grossExposurePct}`),
  getHistoryBuySellChart: (symbol = "BTCUSDT", days = 90, source = "BLACKBOX_ROUTER") =>
    request<any>(`/api/signals/history-chart?symbol=${encodeURIComponent(symbol)}&days=${days}&source=${encodeURIComponent(source)}`),
  getBlackBoxSummary: () => request<any>("/api/blackbox/summary"),
  trainBlackBox: (confidenceThreshold = 0.56, rebalanceHours = 24) =>
    request<any>("/api/blackbox/train", {
      method: "POST",
      body: JSON.stringify({ confidence_threshold: confidenceThreshold, rebalance_hours: rebalanceHours }),
    }),
  // Ultra-Low-Fee High-Frequency Asymmetric-Payoff Research
  getHftSummary: () => request<any>("/api/hft/summary"),
  runHftCustom: (payload: { fee_oneway_bps?: number; slip_oneway_bps?: number; sl_mult?: number; tp_mult?: number }) =>
    request<any>("/api/hft/run", { method: "POST", body: JSON.stringify(payload) }),
  // Local 6h Auto-Evolving HFT Black-Box Engine (10-Direction Arena + Live 1m Feed)
  getHftEvolverStatus: () => request<any>("/api/hft/evolver/status"),
  startHftEvolver: (feeOnewayBps = 0.3, retrainHours = 6) =>
    request<any>(`/api/hft/evolver/start?fee_oneway_bps=${feeOnewayBps}&retrain_hours=${retrainHours}`, { method: "POST" }),
  stopHftEvolver: () => request<any>("/api/hft/evolver/stop", { method: "POST" }),
  runHftEvolverNow: (payload: { fee_oneway_bps?: number; slip_oneway_bps?: number; retrain_hours?: number; edge_threshold_bps?: number; max_dd_veto_pct?: number }) =>
    request<any>("/api/hft/evolver/run", { method: "POST", body: JSON.stringify(payload) }),
  getHftEvolverLive: (symbol = "BTCUSDT", refresh = false) =>
    request<any>(`/api/hft/evolver/live?symbol=${encodeURIComponent(symbol)}&refresh=${refresh ? "true" : "false"}`),
  tickHftEvolverLive: (symbol = "BTCUSDT", feeOnewayBps = 1.0, slipOnewayBps = 0.3) =>
    request<any>(`/api/hft/evolver/live-tick?symbol=${encodeURIComponent(symbol)}&fee_oneway_bps=${feeOnewayBps}&slip_oneway_bps=${slipOnewayBps}`, { method: "POST" }),
  closeHftEvolverLivePos: (positionId: string, symbol = "BTCUSDT") =>
    request<any>(`/api/hft/evolver/live-close/${encodeURIComponent(positionId)}?symbol=${encodeURIComponent(symbol)}`, { method: "POST" }),
  resetHftEvolverLive: (symbol = "BTCUSDT", feeOnewayBps = 1.0, slipOnewayBps = 0.3) =>
    request<any>(`/api/hft/evolver/live-reset?symbol=${encodeURIComponent(symbol)}&fee_oneway_bps=${feeOnewayBps}&slip_oneway_bps=${slipOnewayBps}`, { method: "POST" }),
  startHftLiveDaemon: (symbol = "BTCUSDT", feeOnewayBps = 1.0, slipOnewayBps = 0.3) =>
    request<any>(`/api/hft/evolver/live-daemon/start?symbol=${encodeURIComponent(symbol)}&fee_oneway_bps=${feeOnewayBps}&slip_oneway_bps=${slipOnewayBps}`, { method: "POST" }),
  stopHftLiveDaemon: (symbol = "BTCUSDT") =>
    request<any>(`/api/hft/evolver/live-daemon/stop?symbol=${encodeURIComponent(symbol)}`, { method: "POST" }),
  syncHftLiveTrainingData: () =>
    request<any>("/api/hft/evolver/sync-data", { method: "POST" }),
  getHftVault: () => request<any>("/api/hft/vault"),
  selectHftVaultStrategy: (vaultId: string, symbol = "BTCUSDT") =>
    request<any>(`/api/hft/vault/select/${encodeURIComponent(vaultId)}?symbol=${encodeURIComponent(symbol)}`, { method: "POST" }),
  toggleHftVaultStrategy: (vaultId: string, enabled: boolean, symbol = "BTCUSDT") =>
    request<any>(`/api/hft/vault/toggle/${encodeURIComponent(vaultId)}?enabled=${enabled ? "true" : "false"}&symbol=${encodeURIComponent(symbol)}`, { method: "POST" }),
  refreshHftVault5m: () =>
    request<any>("/api/hft/vault/refresh-5m", { method: "POST" }),
};
