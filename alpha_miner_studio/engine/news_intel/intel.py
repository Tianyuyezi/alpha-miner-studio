from __future__ import annotations

import datetime as dt
import hashlib
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Any

import numpy as np
import polars as pl
import requests

from engine.registry.store import StudioRegistry

# Layer 1: Scheduled Ex-Ante US Macro Releases (Jun - Dec 2026, official UTC release times)
# NOTE: `forecast_val` and `actual_val` remain None unless explicitly entered by user or loaded
# from an official macro feed — we NEVER fabricate macro numbers. Historical macro directional
# impulse is computed strictly causally at T >= release_time + 15m from real market reaction!
SCHEDULED_MACRO_EVENTS_2026: list[dict[str, Any]] = [
    {"timestamp_utc": "2026-06-17T18:00:00Z", "category": "MACRO_FED", "title": "FOMC Rate Decision (Jun)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-06-26T12:30:00Z", "category": "MACRO_INFLATION", "title": "US PCE Price Index (Jun)", "impact_tier": 1, "half_life_hours": 12.0},
    {"timestamp_utc": "2026-07-02T12:30:00Z", "category": "MACRO_LABOR", "title": "US Non-Farm Payrolls (Jul)", "impact_tier": 1, "half_life_hours": 18.0},
    {"timestamp_utc": "2026-07-14T12:30:00Z", "category": "MACRO_INFLATION", "title": "US CPI Release (Jul)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-07-29T18:00:00Z", "category": "MACRO_FED", "title": "FOMC Rate Decision (Jul)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-08-07T12:30:00Z", "category": "MACRO_LABOR", "title": "US Non-Farm Payrolls (Aug)", "impact_tier": 1, "half_life_hours": 18.0},
    {"timestamp_utc": "2026-08-12T12:30:00Z", "category": "MACRO_INFLATION", "title": "US CPI Release (Aug)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-08-28T12:30:00Z", "category": "MACRO_INFLATION", "title": "US PCE Price Index (Aug)", "impact_tier": 1, "half_life_hours": 12.0},
    {"timestamp_utc": "2026-09-04T12:30:00Z", "category": "MACRO_LABOR", "title": "US Non-Farm Payrolls (Sep)", "impact_tier": 1, "half_life_hours": 18.0},
    {"timestamp_utc": "2026-09-10T12:30:00Z", "category": "MACRO_INFLATION", "title": "US CPI Release (Sep)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-09-16T18:00:00Z", "category": "MACRO_FED", "title": "FOMC Rate Decision (Sep)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-09-25T12:30:00Z", "category": "MACRO_INFLATION", "title": "US PCE Price Index (Sep)", "impact_tier": 1, "half_life_hours": 12.0},
    {"timestamp_utc": "2026-10-02T12:30:00Z", "category": "MACRO_LABOR", "title": "US Non-Farm Payrolls (Oct)", "impact_tier": 1, "half_life_hours": 18.0},
    {"timestamp_utc": "2026-10-14T12:30:00Z", "category": "MACRO_INFLATION", "title": "US CPI Release (Oct)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-10-28T18:00:00Z", "category": "MACRO_FED", "title": "FOMC Rate Decision (Oct)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-11-06T13:30:00Z", "category": "MACRO_LABOR", "title": "US Non-Farm Payrolls (Nov)", "impact_tier": 1, "half_life_hours": 18.0},
    {"timestamp_utc": "2026-11-12T13:30:00Z", "category": "MACRO_INFLATION", "title": "US CPI Release (Nov)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-11-25T13:30:00Z", "category": "MACRO_INFLATION", "title": "US PCE Price Index (Nov)", "impact_tier": 1, "half_life_hours": 12.0},
    {"timestamp_utc": "2026-12-04T13:30:00Z", "category": "MACRO_LABOR", "title": "US Non-Farm Payrolls (Dec)", "impact_tier": 1, "half_life_hours": 18.0},
    {"timestamp_utc": "2026-12-09T13:30:00Z", "category": "MACRO_INFLATION", "title": "US CPI Release (Dec)", "impact_tier": 1, "half_life_hours": 24.0},
    {"timestamp_utc": "2026-12-10T13:30:00Z", "category": "MACRO_INFLATION", "title": "US PPI & Jobless Claims (Dec)", "impact_tier": 2, "half_life_hours": 8.0},
    {"timestamp_utc": "2026-12-16T19:00:00Z", "category": "MACRO_FED", "title": "FOMC Rate Decision (Dec)", "impact_tier": 1, "half_life_hours": 24.0},
]

# Deterministic rule-based keyword classification & sentiment polarity for free RSS news (no LLM needed!)
CATEGORY_RULES: list[tuple[str, int, float, list[str]]] = [
    ("ETF_FLOW", 1, 24.0, ["etf", "blackrock", "ibit", "fidelity", "inflow", "outflow", "spot bitcoin"]),
    ("MACRO_FED", 1, 24.0, ["fed", "fomc", "powell", "rate cut", "rate hike", "cpi", "inflation", "treasury", "tariff"]),
    ("REGULATORY", 1, 24.0, ["sec", "cftc", "lawsuit", "regulation", "approve", "approval", "ban", "crackdown", "senate", "bill"]),
    ("SECURITY", 1, 18.0, ["hack", "exploit", "drained", "breach", "insolvent", "bankrupt", "freeze", "attack"]),
    ("EXCHANGE", 2, 12.0, ["binance", "coinbase", "listing", "delist", "launchpool", "perpetual", "futures"]),
    ("WHALE_LIQ", 2, 8.0, ["liquidat", "whale", "short squeeze", "long squeeze", "open interest", "funding rate"]),
]

BULLISH_WORDS = ["inflow", "approve", "approval", "surge", "rally", "breakout", "rate cut", "bullish", "adopt", "buy", "accumulat", "record high", "launch", "partnership"]
BEARISH_WORDS = ["outflow", "hack", "exploit", "lawsuit", "ban", "crackdown", "rate hike", "dump", "crash", "sell-off", "delist", "liquidation", "sec sues", "bankrupt", "bearish", "tariff"]

SYMBOL_KEYWORDS = {
    "BTCUSDT": ["btc", "bitcoin"],
    "ETHUSDT": ["eth", "ethereum"],
    "SOLUSDT": ["sol", "solana"],
    "BNBUSDT": ["bnb", "binance coin"],
    "XRPUSDT": ["xrp", "ripple"],
    "DOGEUSDT": ["doge", "dogecoin"],
    "ADAUSDT": ["ada", "cardano"],
    "AVAXUSDT": ["avax", "avalanche"],
    "LINKUSDT": ["link", "chainlink"],
    "SUIUSDT": ["sui"],
    "TONUSDT": ["ton", "toncoin"],
}


def classify_headline(title: str) -> tuple[str, int, float, float, str]:
    low = title.lower()
    cat, tier, hl = "CRYPTO_GENERAL", 3, 6.0
    for c_name, t_lvl, h_hrs, kws in CATEGORY_RULES:
        if any(k in low for k in kws):
            cat, tier, hl = c_name, t_lvl, h_hrs
            break

    pos = sum(1 for w in BULLISH_WORDS if w in low)
    neg = sum(1 for w in BEARISH_WORDS if w in low)
    sent = float(np.clip((pos - neg) / max(pos + neg, 1.0), -1.0, 1.0)) if (pos + neg) > 0 else 0.0

    matched_syms = [s for s, kws in SYMBOL_KEYWORDS.items() if any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws)]
    sym_str = ",".join(matched_syms) if matched_syms else "ALL"
    return cat, tier, hl, round(sent, 3), sym_str


def seed_scheduled_macro_calendar(registry: StudioRegistry) -> int:
    """Seed Layer-1 scheduled ex-ante macro release timestamps into SQLite registry."""
    rows = []
    for ev in SCHEDULED_MACRO_EVENTS_2026:
        t_ms = int(dt.datetime.fromisoformat(ev["timestamp_utc"].replace("Z", "+00:00")).timestamp() * 1000)
        eid = "MACRO_" + hashlib.sha1(f"{ev['timestamp_utc']}_{ev['title']}".encode()).hexdigest()[:12]
        rows.append(
            {
                "event_id": eid,
                "timestamp_ms": t_ms,
                "timestamp_utc": ev["timestamp_utc"],
                "layer": "MACRO_CALENDAR",
                "category": ev["category"],
                "title": ev["title"],
                "source": "US_OFFICIAL_SCHEDULE",
                "impact_tier": ev["impact_tier"],
                "symbols": "ALL",
                "sentiment": 0.0,
                "forecast_val": None,
                "actual_val": None,
                "surprise_score": 0.0,
                "half_life_hours": ev["half_life_hours"],
                "notes": "Scheduled ex-ante UTC release. Post-release causal shock computed strictly at T >= t_release + 15m unless official actual/forecast entered.",
            }
        )
    return registry.upsert_news_events(rows)


def fetch_free_live_crypto_news(registry: StudioRegistry, timeout: int = 12) -> dict[str, Any]:
    """Layer 2: Fetch real free public crypto news RSS feeds & Binance official announcements."""
    feeds = [
        ("Cointelegraph", "https://cointelegraph.com/rss"),
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Decrypt", "https://decrypt.co/feed"),
    ]
    fetched: list[dict[str, Any]] = []
    feed_status: dict[str, str] = {}

    headers = {"User-Agent": "Mozilla/5.0 (AlphaMinerStudio/1.0)"}
    for src_name, url in feeds:
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code != 200:
                feed_status[src_name] = f"HTTP_{r.status_code}"
                continue
            root = ET.fromstring(r.content)
            items = root.findall(".//item")[:40]
            cnt = 0
            for it in items:
                title = (it.findtext("title") or "").strip()
                pub = (it.findtext("pubDate") or "").strip()
                link = (it.findtext("link") or "").strip()
                if not title or not pub:
                    continue
                try:
                    dt_obj = parsedate_to_datetime(pub)
                    if dt_obj.tzinfo is None:
                        dt_obj = dt_obj.replace(tzinfo=dt.timezone.utc)
                    dt_utc = dt_obj.astimezone(dt.timezone.utc)
                except Exception:
                    continue
                t_ms = int(dt_utc.timestamp() * 1000)
                cat, tier, hl, sent, syms = classify_headline(title)
                eid = "NEWS_" + hashlib.sha1(f"{src_name}_{title}".encode()).hexdigest()[:12]
                fetched.append(
                    {
                        "event_id": eid,
                        "timestamp_ms": t_ms,
                        "timestamp_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "layer": "CRYPTO_NEWS",
                        "category": cat,
                        "title": title[:220],
                        "source": src_name,
                        "impact_tier": tier,
                        "symbols": syms,
                        "sentiment": sent,
                        "surprise_score": sent * (1.5 if tier == 1 else (1.0 if tier == 2 else 0.5)),
                        "half_life_hours": hl,
                        "url": link,
                    }
                )
                cnt += 1
            feed_status[src_name] = f"OK ({cnt})"
        except Exception as exc:
            feed_status[src_name] = f"ERR ({type(exc).__name__})"

    # Also attempt Binance official CMS announcements (catalogId=48 New Listings / 161 Delistings)
    try:
        r_bn = requests.get(
            "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query",
            params={"type": 1, "catalogId": 48, "pageNo": 1, "pageSize": 15},
            headers=headers,
            timeout=timeout,
        )
        if r_bn.status_code == 200:
            data = r_bn.json()
            arts = data.get("data", {}).get("catalogs", [{}])[0].get("articles", [])
            for a in arts:
                title = str(a.get("title", "")).strip()
                rel_ms = int(a.get("releaseDate", 0))
                if not title or rel_ms <= 0:
                    continue
                dt_utc = dt.datetime.fromtimestamp(rel_ms / 1000.0, tz=dt.timezone.utc)
                cat, tier, hl, sent, syms = classify_headline(title)
                eid = f"BN_{a.get('id', hashlib.sha1(title.encode()).hexdigest()[:10])}"
                fetched.append(
                    {
                        "event_id": eid,
                        "timestamp_ms": rel_ms,
                        "timestamp_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "layer": "CRYPTO_NEWS",
                        "category": "EXCHANGE" if cat == "CRYPTO_GENERAL" else cat,
                        "title": title[:220],
                        "source": "Binance Announcements",
                        "impact_tier": 2,
                        "symbols": syms,
                        "sentiment": sent if sent != 0.0 else 0.25,
                        "surprise_score": 0.5,
                        "half_life_hours": 12.0,
                        "url": f"https://www.binance.com/en/support/announcement/{a.get('code', '')}",
                    }
                )
            feed_status["Binance Announcements"] = f"OK ({len(arts)})"
    except Exception as exc:
        feed_status["Binance Announcements"] = f"ERR ({type(exc).__name__})"

    saved = registry.upsert_news_events(fetched) if fetched else 0
    return {"fetched_count": saved, "feed_status": feed_status}


def detect_endogenous_cross_market_shocks(
    panel_df: pl.DataFrame,
    registry: StudioRegistry,
    min_cooldown_hours: int = 8,
) -> list[dict[str, Any]]:
    """Layer 3: Strictly causal 15-coin synchronized market shock radar.

    Detects unscheduled high-impact shocks (macro leaks, geopolitics, liquidations)
    strictly at the closing timestamp of the shock bar when cross-market volume Z-score
    and absolute return spike simultaneously across >= 60% of tracked coins.
    """
    agg = (
        panel_df.group_by("timestamp")
        .agg(
            pl.col("ret_15m_bps").mean().alias("mkt_ret_15m"),
            pl.col("ret_1h_bps").mean().alias("mkt_ret_1h"),
            pl.col("qv_z_24h").mean().alias("mkt_qv_z"),
            (pl.col("qv_z_24h") > 2.2).mean().alias("frac_vol_spike"),
            pl.col("vol_exp_1h_24h").mean().alias("mkt_vol_exp"),
            pl.col("cb_prem_z_24h").first().alias("cb_prem_z"),
        )
        .sort("timestamp")
    )

    ts = agg["timestamp"].to_numpy()
    r15 = agg["mkt_ret_15m"].to_numpy()
    r1h = agg["mkt_ret_1h"].to_numpy()
    qvz = agg["mkt_qv_z"].to_numpy()
    fsp = agg["frac_vol_spike"].to_numpy()
    vexp = agg["mkt_vol_exp"].to_numpy()

    shocks: list[dict[str, Any]] = []
    last_t = -10**18
    cd_ms = min_cooldown_hours * 3_600_000

    for i in range(len(ts)):
        if ts[i] - last_t < cd_ms:
            continue
        if fsp[i] >= 0.60 and qvz[i] >= 2.6 and abs(r15[i]) >= 45.0 and vexp[i] >= 1.8:
            t_ms = int(ts[i])
            dt_utc = dt.datetime.fromtimestamp(t_ms / 1000.0, tz=dt.timezone.utc)
            direction = "BULLISH_SURGE" if r15[i] > 0 else "BEARISH_FLUSH"
            sent = float(np.clip(r15[i] / 120.0, -1.0, 1.0))
            eid = f"SHOCK_{dt_utc.strftime('%Y%m%d_%H%M')}"
            shocks.append(
                {
                    "event_id": eid,
                    "timestamp_ms": t_ms,
                    "timestamp_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "layer": "ENDOGENOUS_SHOCK",
                    "category": "SHOCK",
                    "title": f"15-Coin Sync {direction} ({r15[i]:+.0f}bps / 15m, VolZ={qvz[i]:.1f})",
                    "source": "Endogenous_15Coin_Radar",
                    "impact_tier": 1 if abs(r15[i]) >= 90.0 else 2,
                    "symbols": "ALL",
                    "sentiment": round(sent, 3),
                    "surprise_score": round(float(np.clip(r15[i] / 80.0, -2.5, 2.5)), 3),
                    "half_life_hours": 12.0,
                    "notes": f"15m avg move={r15[i]:+.1f}bps, 1h avg move={r1h[i]:+.1f}bps, {fsp[i]*100:.0f}% coins vol>2.2σ",
                }
            )
            last_t = t_ms

    if shocks:
        registry.upsert_news_events(shocks)
    return shocks


def enrich_macro_post_release_surprise(
    panel_df: pl.DataFrame,
    registry: StudioRegistry,
) -> list[dict[str, Any]]:
    """For scheduled macro releases without manual Actual/Forecast values, compute strictly causal
    market-implied post-release reaction observed at `release_time + 15m` (NEVER before!).
    """
    macro_events = registry.list_news_events(layer="MACRO_CALENDAR", limit=200)
    btc = panel_df.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")
    if btc.height == 0 or not macro_events:
        return macro_events

    ts = btc["timestamp"].to_numpy().astype(np.int64)
    ret15 = btc["ret_15m_bps"].to_numpy().astype(np.float64)
    qvz = btc["qv_z_24h"].to_numpy().astype(np.float64)

    updated = []
    for ev in macro_events:
        # If user already provided explicit Actual & Forecast, compute Surprise = Actual - Forecast
        if ev.get("actual_val") is not None and ev.get("forecast_val") is not None:
            continue
        t_obs = int(ev["timestamp_ms"]) + 900_000  # Strictly 15m AFTER scheduled release!
        idx = int(np.searchsorted(ts, t_obs, side="left"))
        if idx < len(ts) and (ts[idx] - t_obs) <= 900_000:
            r = float(ret15[idx])
            z = float(qvz[idx])
            score = float(np.clip((r / 50.0) * (1.0 + max(z, 0.0) * 0.2), -2.5, 2.5))
            ev_copy = dict(ev)
            ev_copy["surprise_score"] = round(score, 3)
            ev_copy["sentiment"] = round(float(np.clip(r / 80.0, -1.0, 1.0)), 3)
            ev_copy["notes"] = f"Causal +15m post-release BTC reaction: {r:+.1f}bps (VolZ={z:.1f}); effective strictly for T >= release + 15m."
            updated.append(ev_copy)

    if updated:
        registry.upsert_news_events(updated)
    return registry.list_news_events(limit=500)


def compute_causal_event_decay_series(
    timestamps_ms: np.ndarray,
    events: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal exponential time-decay event score S_event(T) and macro pre/post flags.

    Causality rule:
    - `MACRO_CALENDAR` events without manual actual/forecast take effect strictly at `t_eff = timestamp_ms + 900_000`
      (after the +15m reaction bar closes!).
    - `CRYPTO_NEWS` and `ENDOGENOUS_SHOCK` events take effect strictly at `t_eff = timestamp_ms`.
    - Pre-macro defensive blackout window (`is_macro_pre`) is strictly `[t_release - 30m, t_release)` (ex-ante schedule!).
    """
    n = len(timestamps_ms)
    decay_score = np.zeros(n, dtype=np.float64)
    is_macro_pre = np.zeros(n, dtype=np.float64)
    is_event_active = np.zeros(n, dtype=np.float64)

    for ev in events:
        t_raw = int(ev["timestamp_ms"])
        layer = ev.get("layer", "")
        tier = int(ev.get("impact_tier", 2))
        hl_ms = max(float(ev.get("half_life_hours", 12.0)), 1.0) * 3_600_000.0
        lam = np.log(2.0) / hl_ms
        w = 1.0 if tier == 1 else (0.6 if tier == 2 else 0.25)
        score = float(ev.get("surprise_score", 0.0))

        if layer == "MACRO_CALENDAR":
            # Ex-ante defensive blackout [t - 30m, t)
            pre_m = (timestamps_ms >= t_raw - 1_800_000) & (timestamps_ms < t_raw)
            is_macro_pre[pre_m] = 1.0
            # Effective time of reaction score is strictly t_raw + 15m unless explicit actual provided
            t_eff = t_raw if (ev.get("actual_val") is not None and ev.get("forecast_val") is not None) else (t_raw + 900_000)
        else:
            t_eff = t_raw

        if abs(score) < 1e-6:
            continue

        # Only apply to timestamps strictly >= t_eff up to 5 half-lives (fast slice via searchsorted!)
        lo = int(np.searchsorted(timestamps_ms, t_eff, side="left"))
        hi = int(np.searchsorted(timestamps_ms, t_eff + int(5.0 * hl_ms), side="right"))
        if hi > lo:
            dt_arr = (timestamps_ms[lo:hi] - t_eff).astype(np.float64)
            contrib = w * score * np.exp(-lam * dt_arr)
            decay_score[lo:hi] += contrib
            # Event active flag within first 24h (or 2 half-lives)
            act_hi = int(np.searchsorted(timestamps_ms, t_eff + int(min(2.0 * hl_ms, 86_400_000)), side="right"))
            if act_hi > lo:
                is_event_active[lo:act_hi] = 1.0

    return np.clip(decay_score, -4.0, 4.0), is_macro_pre, is_event_active
