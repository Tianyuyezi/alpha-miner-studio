from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = STUDIO_ROOT / "storage" / "studio.db"


class StudioRegistry:
    """Standardized SQLite Registry for Data Catalog, 3-Layer News Events, Experiments, Strategies & Jobs."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=30.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL;")
        return con

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS data_catalog (
                    symbol TEXT NOT NULL,
                    source TEXT NOT NULL,
                    start_date TEXT,
                    end_date TEXT,
                    row_count INTEGER DEFAULT 0,
                    file_path TEXT,
                    checksum_ok INTEGER DEFAULT 1,
                    updated_at TEXT,
                    PRIMARY KEY (symbol, source)
                );

                CREATE TABLE IF NOT EXISTS news_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp_ms INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    layer TEXT NOT NULL,           -- MACRO_CALENDAR | CRYPTO_NEWS | ENDOGENOUS_SHOCK | CUSTOM
                    category TEXT NOT NULL,        -- MACRO_FED | MACRO_INFLATION | MACRO_LABOR | ETF_FLOW | REGULATORY | EXCHANGE | SECURITY | SHOCK
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    impact_tier INTEGER DEFAULT 2, -- 1=HIGH, 2=MEDIUM, 3=LOW
                    symbols TEXT DEFAULT 'ALL',    -- comma-separated or ALL
                    sentiment REAL DEFAULT 0.0,    -- [-1.0, +1.0] causal directional polarity
                    forecast_val REAL,
                    actual_val REAL,
                    surprise_score REAL DEFAULT 0.0,
                    half_life_hours REAL DEFAULT 12.0,
                    url TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    created_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_news_ts ON news_events(timestamp_ms);

                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    date_span TEXT NOT NULL,
                    symbols_json TEXT NOT NULL,
                    n_days INTEGER NOT NULL,
                    contamination_passed INTEGER NOT NULL,
                    contamination_detail_json TEXT,
                    summary_json TEXT NOT NULL,
                    panel_parquet TEXT,
                    hourly_parquet TEXT,
                    report_path TEXT
                );

                CREATE TABLE IF NOT EXISTS strategies (
                    strategy_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    family TEXT NOT NULL,          -- TREND_PULLBACK | XS_NEUTRAL | EVENT_CROWDING | PORTFOLIO
                    horizon_label TEXT NOT NULL,
                    exec_profile TEXT NOT NULL,    -- taker_12bps | hybrid_taker_maker_7bps | vip_4bps
                    status TEXT NOT NULL,          -- DRAFT | BACKTESTED | OOS_PASSED | PAPER_READY | RETIRED
                    passed_oos INTEGER NOT NULL,
                    oos_trades INTEGER DEFAULT 0,
                    oos_win_rate REAL DEFAULT 0.0,
                    oos_avg_net_bps REAL DEFAULT 0.0,
                    oos_total_net_bps REAL DEFAULT 0.0,
                    oos_profit_factor REAL DEFAULT 0.0,
                    oos_sharpe REAL DEFAULT 0.0,
                    oos_max_dd_pct REAL DEFAULT 0.0,
                    oos_ci95_low REAL DEFAULT 0.0,
                    oos_ci95_high REAL DEFAULT 0.0,
                    oos_return_pct REAL DEFAULT 0.0,
                    failure_reasons_json TEXT,
                    metrics_json TEXT NOT NULL,
                    equity_curve_json TEXT,
                    stress_tests_json TEXT,
                    trades_json TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,          -- QUEUED | RUNNING | DONE | FAILED
                    progress_pct INTEGER DEFAULT 0,
                    message TEXT DEFAULT '',
                    started_at TEXT,
                    finished_at TEXT,
                    result_json TEXT
                );

                CREATE TABLE IF NOT EXISTS paper_account (
                    account_id TEXT PRIMARY KEY,
                    initial_capital_usd REAL DEFAULT 10000.0,
                    cash_usd REAL DEFAULT 10000.0,
                    equity_usd REAL DEFAULT 10000.0,
                    realized_pnl_usd REAL DEFAULT 0.0,
                    unrealized_pnl_usd REAL DEFAULT 0.0,
                    total_fees_usd REAL DEFAULT 0.0,
                    peak_equity_usd REAL DEFAULT 10000.0,
                    max_dd_pct REAL DEFAULT 0.0,
                    notional_usd REAL DEFAULT 2000.0,
                    max_positions INTEGER DEFAULT 8,
                    max_dd_kill_pct REAL DEFAULT 8.0,
                    daily_loss_limit_pct REAL DEFAULT 4.0,
                    exec_profile TEXT DEFAULT 'hybrid_taker_maker_7bps',
                    enabled_strategies_json TEXT DEFAULT '["STRAT_XS_WF_RIDGE","STRAT_XS_LOWVOL_MOM"]',
                    is_running INTEGER DEFAULT 0,
                    kill_switch_triggered INTEGER DEFAULT 0,
                    kill_reason TEXT DEFAULT '',
                    last_feed_source TEXT DEFAULT 'INIT',
                    last_tick_utc TEXT DEFAULT '',
                    live_tickers_json TEXT DEFAULT '[]',
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS paper_positions (
                    position_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    direction TEXT NOT NULL,       -- LONG | SHORT
                    qty REAL NOT NULL,
                    notional_usd REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    mark_price REAL NOT NULL,
                    unrealized_pnl_usd REAL DEFAULT 0.0,
                    unrealized_bps REAL DEFAULT 0.0,
                    funding_accrued_usd REAL DEFAULT 0.0,
                    opened_at_ms INTEGER NOT NULL,
                    status TEXT DEFAULT 'OPEN',    -- OPEN | CLOSED
                    closed_at_ms INTEGER,
                    exit_price REAL,
                    realized_pnl_usd REAL DEFAULT 0.0,
                    exit_reason TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS paper_orders (
                    order_id TEXT PRIMARY KEY,
                    timestamp_ms INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    action TEXT NOT NULL,          -- OPEN | CLOSE | REBALANCE | KILL_SWITCH
                    direction TEXT NOT NULL,
                    order_type TEXT NOT NULL,      -- TAKER_SIM | MAKER_LIMIT_SIM
                    price REAL NOT NULL,
                    notional_usd REAL NOT NULL,
                    fee_usd REAL DEFAULT 0.0,
                    slippage_bps REAL DEFAULT 0.0,
                    realized_pnl_usd REAL DEFAULT 0.0,
                    reason TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS paper_snapshots (
                    ts_ms INTEGER PRIMARY KEY,
                    ts_utc TEXT NOT NULL,
                    equity_usd REAL NOT NULL,
                    cash_usd REAL NOT NULL,
                    unrealized_pnl_usd REAL NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    open_positions INTEGER DEFAULT 0,
                    btc_price REAL DEFAULT 0.0,
                    feed_source TEXT DEFAULT ''
                );
                """
            )
            # Idempotent schema migrations for Phase 2.5 L2 Execution & 8h Funding Audit columns
            self._ensure_columns(
                con,
                "paper_account",
                {
                    "latency_ms": "INTEGER DEFAULT 250",
                    "order_mode": "TEXT DEFAULT 'HYBRID_MAKER_FALLBACK'",
                    "last_funding_ms": "INTEGER DEFAULT 0",
                    "total_funding_usd": "REAL DEFAULT 0.0",
                    "factor_source": "TEXT DEFAULT 'INIT'",
                    "sample_mode": "TEXT DEFAULT 'LIVE_FORWARD'",
                },
            )
            self._ensure_columns(
                con,
                "paper_orders",
                {
                    "signal_price": "REAL DEFAULT 0.0",
                    "mid_price": "REAL DEFAULT 0.0",
                    "spread_bps": "REAL DEFAULT 0.0",
                    "impact_bps": "REAL DEFAULT 0.0",
                    "impl_shortfall_bps": "REAL DEFAULT 0.0",
                    "levels_consumed": "INTEGER DEFAULT 1",
                    "maker_filled": "INTEGER DEFAULT 0",
                    "latency_ms": "INTEGER DEFAULT 250",
                    "book_source": "TEXT DEFAULT ''",
                    "sample_mode": "TEXT DEFAULT 'LIVE_FORWARD'",
                },
            )

    @staticmethod
    def _ensure_columns(con: sqlite3.Connection, table: str, cols: dict[str, str]) -> None:
        existing = {r[1] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}
        for cname, cdef in cols.items():
            if cname not in existing:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {cname} {cdef}")

    @staticmethod
    def _now_iso() -> str:
        return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---- Data Catalog ----
    def upsert_catalog(self, rows: list[dict[str, Any]]) -> None:
        now = self._now_iso()
        with self._conn() as con:
            con.executemany(
                """
                INSERT INTO data_catalog (symbol, source, start_date, end_date, row_count, file_path, checksum_ok, updated_at)
                VALUES (:symbol, :source, :start_date, :end_date, :row_count, :file_path, :checksum_ok, :updated_at)
                ON CONFLICT(symbol, source) DO UPDATE SET
                    start_date=excluded.start_date, end_date=excluded.end_date,
                    row_count=excluded.row_count, file_path=excluded.file_path,
                    checksum_ok=excluded.checksum_ok, updated_at=excluded.updated_at
                """,
                [{**r, "checksum_ok": int(bool(r.get("checksum_ok", True))), "updated_at": now} for r in rows],
            )

    def list_catalog(self) -> list[dict[str, Any]]:
        with self._conn() as con:
            return [dict(r) for r in con.execute("SELECT * FROM data_catalog ORDER BY symbol, source").fetchall()]

    # ---- News & Event Intelligence ----
    def upsert_news_events(self, events: list[dict[str, Any]]) -> int:
        now = self._now_iso()
        with self._conn() as con:
            for ev in events:
                con.execute(
                    """
                    INSERT INTO news_events (
                        event_id, timestamp_ms, timestamp_utc, layer, category, title, source,
                        impact_tier, symbols, sentiment, forecast_val, actual_val, surprise_score,
                        half_life_hours, url, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        title=excluded.title, impact_tier=excluded.impact_tier,
                        sentiment=excluded.sentiment, forecast_val=excluded.forecast_val,
                        actual_val=excluded.actual_val, surprise_score=excluded.surprise_score,
                        half_life_hours=excluded.half_life_hours, notes=excluded.notes
                    """,
                    (
                        ev["event_id"],
                        int(ev["timestamp_ms"]),
                        ev["timestamp_utc"],
                        ev["layer"],
                        ev["category"],
                        ev["title"],
                        ev["source"],
                        int(ev.get("impact_tier", 2)),
                        ev.get("symbols", "ALL"),
                        float(ev.get("sentiment", 0.0)),
                        ev.get("forecast_val"),
                        ev.get("actual_val"),
                        float(ev.get("surprise_score", 0.0)),
                        float(ev.get("half_life_hours", 12.0)),
                        ev.get("url", ""),
                        ev.get("notes", ""),
                        now,
                    ),
                )
        return len(events)

    def list_news_events(
        self,
        layer: str | None = None,
        category: str | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if layer:
            clauses.append("layer = ?")
            params.append(layer)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if start_ms is not None:
            clauses.append("timestamp_ms >= ?")
            params.append(int(start_ms))
        if end_ms is not None:
            clauses.append("timestamp_ms <= ?")
            params.append(int(end_ms))
        sql = f"SELECT * FROM news_events WHERE {' AND '.join(clauses)} ORDER BY timestamp_ms DESC LIMIT ?"
        params.append(int(limit))
        with self._conn() as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    # ---- Experiments & Strategies ----
    def save_experiment(self, exp: dict[str, Any]) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, created_at, date_span, symbols_json, n_days,
                    contamination_passed, contamination_detail_json, summary_json,
                    panel_parquet, hourly_parquet, report_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp["experiment_id"],
                    exp.get("created_at") or self._now_iso(),
                    exp["date_span"],
                    json.dumps(exp["symbols"]),
                    int(exp["n_days"]),
                    int(bool(exp["contamination_passed"])),
                    json.dumps(exp.get("contamination_detail", {}), default=str),
                    json.dumps(exp.get("summary", {}), default=str),
                    exp.get("panel_parquet", ""),
                    exp.get("hourly_parquet", ""),
                    exp.get("report_path", ""),
                ),
            )

    @staticmethod
    def _resolve_portable_path(raw: str) -> str:
        if not raw:
            return ""
        p = Path(raw)
        if p.exists():
            return str(p)
        if not p.is_absolute():
            cand = STUDIO_ROOT / p
            if cand.exists():
                return str(cand)
        # Fallback by relative tail after "storage/" so repo works on any cloned machine!
        if "storage/" in raw:
            tail = raw.split("storage/", 1)[1]
            cand = STUDIO_ROOT / "storage" / tail
            if cand.exists():
                return str(cand)
        return raw

    def get_latest_experiment(self) -> dict[str, Any] | None:
        with self._conn() as con:
            row = con.execute("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 1").fetchone()
            if not row:
                return None
            d = dict(row)
            d["symbols"] = json.loads(d["symbols_json"])
            d["contamination_detail"] = json.loads(d["contamination_detail_json"] or "{}")
            d["summary"] = json.loads(d["summary_json"] or "{}")
            d["contamination_passed"] = bool(d["contamination_passed"])
            d["panel_parquet"] = self._resolve_portable_path(d.get("panel_parquet", ""))
            d["hourly_parquet"] = self._resolve_portable_path(d.get("hourly_parquet", ""))
            d["report_path"] = self._resolve_portable_path(d.get("report_path", ""))
            return d

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute("SELECT experiment_id, created_at, date_span, n_days, contamination_passed, report_path FROM experiments ORDER BY created_at DESC LIMIT 25").fetchall()
            return [dict(r) for r in rows]

    def save_strategies(self, strategies: list[dict[str, Any]]) -> None:
        now = self._now_iso()
        with self._conn() as con:
            for s in strategies:
                con.execute(
                    """
                    INSERT OR REPLACE INTO strategies (
                        strategy_id, experiment_id, name, family, horizon_label, exec_profile,
                        status, passed_oos, oos_trades, oos_win_rate, oos_avg_net_bps,
                        oos_total_net_bps, oos_profit_factor, oos_sharpe, oos_max_dd_pct,
                        oos_ci95_low, oos_ci95_high, oos_return_pct, failure_reasons_json,
                        metrics_json, equity_curve_json, stress_tests_json, trades_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        s["strategy_id"],
                        s["experiment_id"],
                        s["name"],
                        s["family"],
                        s["horizon_label"],
                        s["exec_profile"],
                        s["status"],
                        int(bool(s["passed_oos"])),
                        int(s.get("oos_trades", 0)),
                        float(s.get("oos_win_rate", 0.0)),
                        float(s.get("oos_avg_net_bps", 0.0)),
                        float(s.get("oos_total_net_bps", 0.0)),
                        float(s.get("oos_profit_factor", 0.0)),
                        float(s.get("oos_sharpe", 0.0)),
                        float(s.get("oos_max_dd_pct", 0.0)),
                        float(s.get("oos_ci95_low", 0.0)),
                        float(s.get("oos_ci95_high", 0.0)),
                        float(s.get("oos_return_pct", 0.0)),
                        json.dumps(s.get("failure_reasons", []), default=str),
                        json.dumps(s.get("metrics", {}), default=str),
                        json.dumps(s.get("equity_curve", []), default=str),
                        json.dumps(s.get("stress_tests", []), default=str),
                        json.dumps(s.get("trades", []), default=str),
                        now,
                    ),
                )

    def list_strategies(self, experiment_id: str | None = None, exec_profile: str | None = None) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if experiment_id:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)
        if exec_profile:
            clauses.append("exec_profile = ?")
            params.append(exec_profile)
        sql = f"""
            SELECT strategy_id, experiment_id, name, family, horizon_label, exec_profile, status,
                   passed_oos, oos_trades, oos_win_rate, oos_avg_net_bps, oos_total_net_bps,
                   oos_profit_factor, oos_sharpe, oos_max_dd_pct, oos_ci95_low, oos_ci95_high,
                   oos_return_pct, failure_reasons_json, metrics_json, updated_at
            FROM strategies WHERE {' AND '.join(clauses)}
            ORDER BY passed_oos DESC, oos_sharpe DESC, oos_avg_net_bps DESC
        """
        with self._conn() as con:
            out = []
            for r in con.execute(sql, params).fetchall():
                d = dict(r)
                d["passed_oos"] = bool(d["passed_oos"])
                d["failure_reasons"] = json.loads(d.pop("failure_reasons_json") or "[]")
                d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
                out.append(d)
            return out

    def get_strategy_detail(self, strategy_id: str) -> dict[str, Any] | None:
        with self._conn() as con:
            row = con.execute("SELECT * FROM strategies WHERE strategy_id = ?", (strategy_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["passed_oos"] = bool(d["passed_oos"])
            d["failure_reasons"] = json.loads(d.pop("failure_reasons_json") or "[]")
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            d["equity_curve"] = json.loads(d.pop("equity_curve_json") or "[]")
            d["stress_tests"] = json.loads(d.pop("stress_tests_json") or "[]")
            d["trades"] = json.loads(d.pop("trades_json") or "[]")
            return d

    def update_strategy_status(self, strategy_id: str, new_status: str) -> bool:
        allowed = {"DRAFT", "BACKTESTED", "OOS_PASSED", "PAPER_READY", "RETIRED"}
        if new_status not in allowed:
            raise ValueError(f"Invalid status {new_status}")
        with self._conn() as con:
            cur = con.execute(
                "UPDATE strategies SET status = ?, updated_at = ? WHERE strategy_id = ?",
                (new_status, self._now_iso(), strategy_id),
            )
            return cur.rowcount > 0

    # ---- Jobs ----
    def upsert_job(self, job_id: str, job_type: str, status: str, progress_pct: int = 0, message: str = "", result: dict | None = None) -> None:
        now = self._now_iso()
        with self._conn() as con:
            existing = con.execute("SELECT started_at FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            started = existing["started_at"] if existing else now
            finished = now if status in ("DONE", "FAILED") else None
            con.execute(
                """
                INSERT OR REPLACE INTO jobs (job_id, job_type, status, progress_pct, message, started_at, finished_at, result_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, job_type, status, int(progress_pct), message, started, finished, json.dumps(result or {}, default=str)),
            )

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (int(limit),)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["result"] = json.loads(d.pop("result_json") or "{}")
                out.append(d)
            return out

    # ---- Phase 2: Paper Trading Persistence ----
    def ensure_paper_account(self, account_id: str = "PAPER_MAIN") -> dict[str, Any]:
        now = self._now_iso()
        with self._conn() as con:
            row = con.execute("SELECT * FROM paper_account WHERE account_id = ?", (account_id,)).fetchone()
            if not row:
                con.execute(
                    """
                    INSERT INTO paper_account (account_id, updated_at) VALUES (?, ?)
                    """,
                    (account_id, now),
                )
                row = con.execute("SELECT * FROM paper_account WHERE account_id = ?", (account_id,)).fetchone()
            return self._decode_paper_account(dict(row))

    @staticmethod
    def _decode_paper_account(d: dict[str, Any]) -> dict[str, Any]:
        d["enabled_strategies"] = json.loads(d.pop("enabled_strategies_json") or "[]")
        d["live_tickers"] = json.loads(d.pop("live_tickers_json") or "[]")
        d["is_running"] = bool(d["is_running"])
        d["kill_switch_triggered"] = bool(d["kill_switch_triggered"])
        return d

    def save_paper_account(self, acc: dict[str, Any]) -> None:
        now = self._now_iso()
        with self._conn() as con:
            con.execute(
                """
                UPDATE paper_account SET
                    initial_capital_usd=?, cash_usd=?, equity_usd=?, realized_pnl_usd=?,
                    unrealized_pnl_usd=?, total_fees_usd=?, peak_equity_usd=?, max_dd_pct=?,
                    notional_usd=?, max_positions=?, max_dd_kill_pct=?, daily_loss_limit_pct=?,
                    exec_profile=?, enabled_strategies_json=?, is_running=?,
                    kill_switch_triggered=?, kill_reason=?, last_feed_source=?,
                    last_tick_utc=?, live_tickers_json=?,
                    latency_ms=?, order_mode=?, last_funding_ms=?, total_funding_usd=?,
                    factor_source=?, sample_mode=?, updated_at=?
                WHERE account_id=?
                """,
                (
                    float(acc["initial_capital_usd"]),
                    float(acc["cash_usd"]),
                    float(acc["equity_usd"]),
                    float(acc["realized_pnl_usd"]),
                    float(acc["unrealized_pnl_usd"]),
                    float(acc["total_fees_usd"]),
                    float(acc["peak_equity_usd"]),
                    float(acc["max_dd_pct"]),
                    float(acc["notional_usd"]),
                    int(acc["max_positions"]),
                    float(acc["max_dd_kill_pct"]),
                    float(acc["daily_loss_limit_pct"]),
                    str(acc["exec_profile"]),
                    json.dumps(acc.get("enabled_strategies", [])),
                    int(bool(acc.get("is_running", False))),
                    int(bool(acc.get("kill_switch_triggered", False))),
                    str(acc.get("kill_reason", "")),
                    str(acc.get("last_feed_source", "")),
                    str(acc.get("last_tick_utc", "")),
                    json.dumps(acc.get("live_tickers", [])),
                    int(acc.get("latency_ms", 250)),
                    str(acc.get("order_mode", "HYBRID_MAKER_FALLBACK")),
                    int(acc.get("last_funding_ms", 0)),
                    float(acc.get("total_funding_usd", 0.0)),
                    str(acc.get("factor_source", "INIT")),
                    str(acc.get("sample_mode", "LIVE_FORWARD")),
                    now,
                    acc.get("account_id", "PAPER_MAIN"),
                ),
            )

    def reset_paper_account(self, initial_capital_usd: float = 10000.0, account_id: str = "PAPER_MAIN") -> dict[str, Any]:
        now = self._now_iso()
        with self._conn() as con:
            con.execute("DELETE FROM paper_positions")
            con.execute("DELETE FROM paper_orders")
            con.execute("DELETE FROM paper_snapshots")
            con.execute("DELETE FROM paper_account WHERE account_id = ?", (account_id,))
            con.execute(
                """
                INSERT INTO paper_account (
                    account_id, initial_capital_usd, cash_usd, equity_usd, peak_equity_usd, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (account_id, initial_capital_usd, initial_capital_usd, initial_capital_usd, initial_capital_usd, now),
            )
        return self.ensure_paper_account(account_id)

    def list_paper_positions(self, status: str | None = "OPEN") -> list[dict[str, Any]]:
        with self._conn() as con:
            if status:
                rows = con.execute("SELECT * FROM paper_positions WHERE status = ? ORDER BY opened_at_ms DESC", (status,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM paper_positions ORDER BY opened_at_ms DESC LIMIT 100").fetchall()
            return [dict(r) for r in rows]

    def upsert_paper_position(self, pos: dict[str, Any]) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO paper_positions (
                    position_id, symbol, strategy_name, direction, qty, notional_usd,
                    entry_price, mark_price, unrealized_pnl_usd, unrealized_bps,
                    funding_accrued_usd, opened_at_ms, status, closed_at_ms,
                    exit_price, realized_pnl_usd, exit_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pos["position_id"],
                    pos["symbol"],
                    pos["strategy_name"],
                    pos["direction"],
                    float(pos["qty"]),
                    float(pos["notional_usd"]),
                    float(pos["entry_price"]),
                    float(pos["mark_price"]),
                    float(pos.get("unrealized_pnl_usd", 0.0)),
                    float(pos.get("unrealized_bps", 0.0)),
                    float(pos.get("funding_accrued_usd", 0.0)),
                    int(pos["opened_at_ms"]),
                    pos.get("status", "OPEN"),
                    pos.get("closed_at_ms"),
                    pos.get("exit_price"),
                    float(pos.get("realized_pnl_usd", 0.0)),
                    pos.get("exit_reason", ""),
                ),
            )

    def insert_paper_order(self, order: dict[str, Any]) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO paper_orders (
                    order_id, timestamp_ms, timestamp_utc, symbol, strategy_name,
                    action, direction, order_type, price, notional_usd,
                    fee_usd, slippage_bps, realized_pnl_usd, reason,
                    signal_price, mid_price, spread_bps, impact_bps, impl_shortfall_bps,
                    levels_consumed, maker_filled, latency_ms, book_source, sample_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order["order_id"],
                    int(order["timestamp_ms"]),
                    order["timestamp_utc"],
                    order["symbol"],
                    order["strategy_name"],
                    order["action"],
                    order["direction"],
                    order["order_type"],
                    float(order["price"]),
                    float(order["notional_usd"]),
                    float(order.get("fee_usd", 0.0)),
                    float(order.get("slippage_bps", 0.0)),
                    float(order.get("realized_pnl_usd", 0.0)),
                    order.get("reason", ""),
                    float(order.get("signal_price", order["price"])),
                    float(order.get("mid_price", order["price"])),
                    float(order.get("spread_bps", 0.0)),
                    float(order.get("impact_bps", 0.0)),
                    float(order.get("impl_shortfall_bps", 0.0)),
                    int(order.get("levels_consumed", 1)),
                    int(bool(order.get("maker_filled", False))),
                    int(order.get("latency_ms", 250)),
                    str(order.get("book_source", "")),
                    str(order.get("sample_mode", "LIVE_FORWARD")),
                ),
            )

    def list_paper_orders(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM paper_orders ORDER BY timestamp_ms DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]

    def insert_paper_snapshot(self, snap: dict[str, Any]) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO paper_snapshots (
                    ts_ms, ts_utc, equity_usd, cash_usd, unrealized_pnl_usd,
                    drawdown_pct, open_positions, btc_price, feed_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(snap["ts_ms"]),
                    snap["ts_utc"],
                    float(snap["equity_usd"]),
                    float(snap["cash_usd"]),
                    float(snap["unrealized_pnl_usd"]),
                    float(snap["drawdown_pct"]),
                    int(snap.get("open_positions", 0)),
                    float(snap.get("btc_price", 0.0)),
                    snap.get("feed_source", ""),
                ),
            )

    def list_paper_snapshots(self, limit: int = 300) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM (SELECT * FROM paper_snapshots ORDER BY ts_ms DESC LIMIT ?) ORDER BY ts_ms ASC",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
