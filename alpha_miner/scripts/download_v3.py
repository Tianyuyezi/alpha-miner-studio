from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_engine.downloader import (
    _download_file_fast,
    build_monthly_funding_urls,
    download_binance_daily_trades,
    verify_sha256_checksum,
)
from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("alpha_miner.download_v3")

BASE_URL = "https://data.binance.vision"


def _download_monthly_or_daily_kline(
    symbol: str,
    dates: list[str],
    raw_dir: Path,
    market: str,
    data_type: str,
    interval: str = "1m",
) -> list[dict[str, Any]]:
    """Use fast monthly zips for completed calendar months and daily zips for partial months."""
    by_month: dict[str, list[str]] = {}
    for d in sorted(dates):
        by_month.setdefault(d[:7], []).append(d)

    out_files: list[dict[str, Any]] = []
    target_dir = raw_dir / market / f"{data_type}/{interval}" / symbol
    target_dir.mkdir(parents=True, exist_ok=True)
    m_prefix = "data/futures/um/monthly" if market == "futures_um" else "data/spot/monthly"

    for ym, m_dates in sorted(by_month.items()):
        # Try monthly zip first if month has >= 15 days in range (huge speedup!)
        monthly_ok = False
        if len(m_dates) >= 15:
            fname = f"{symbol}-{interval}-{ym}.zip"
            url = f"{BASE_URL}/{m_prefix}/{data_type}/{symbol}/{interval}/{fname}"
            zp = target_dir / fname
            cp = target_dir / f"{fname}.CHECKSUM"
            if zp.exists() and zp.stat().st_size > 0:
                monthly_ok = True
            else:
                try:
                    r = requests.head(url, timeout=15)
                    if r.status_code == 200:
                        _download_file_fast(url, zp, timeout=60, n_connections=4)
                        rc = requests.get(f"{url}.CHECKSUM", timeout=15)
                        if rc.status_code == 200:
                            cp.write_bytes(rc.content)
                        monthly_ok = True
                        logger.info("Downloaded monthly %s (%.2f MB)", fname, zp.stat().st_size / (1024**2))
                except Exception:
                    monthly_ok = False
            if monthly_ok:
                chk = verify_sha256_checksum(zp, cp) if cp.exists() else False
                out_files.append({"granularity": "monthly", "period": ym, "zip_path": str(zp), "checksum_verified": chk})

        if not monthly_ok:
            # Fetch daily zips in parallel for partial / current month
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                futs = [
                    ex.submit(
                        download_binance_daily_trades,
                        symbol, d, raw_dir, market, data_type, BASE_URL, interval, False, 45, 2, True,
                    )
                    for d in m_dates
                ]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    if res.get("available"):
                        out_files.append(
                            {
                                "granularity": "daily",
                                "period": res["date"],
                                "zip_path": res["zip_path"],
                                "checksum_verified": res["checksum_verified"],
                            }
                        )
    return sorted(out_files, key=lambda x: x["period"])


def _download_funding_all(symbol: str, dates: list[str], raw_dir: Path) -> list[dict[str, Any]]:
    target_dir = raw_dir / "futures_um" / "fundingRate" / symbol
    target_dir.mkdir(parents=True, exist_ok=True)
    months = sorted({d[:7] for d in dates})
    out: list[dict[str, Any]] = []
    missing_months = []
    for ym in months:
        fname, url, chk_url = build_monthly_funding_urls(symbol, ym, "futures_um", BASE_URL)
        zp = target_dir / fname
        cp = target_dir / f"{fname}.CHECKSUM"
        if not zp.exists() or zp.stat().st_size == 0:
            try:
                if requests.head(url, timeout=15).status_code == 200:
                    _download_file_fast(url, zp, timeout=30, n_connections=2)
                    rc = requests.get(chk_url, timeout=15)
                    if rc.status_code == 200:
                        cp.write_bytes(rc.content)
            except Exception:
                pass
        if zp.exists() and zp.stat().st_size > 0:
            out.append({"source": "vision_monthly", "period": ym, "path": str(zp)})
        else:
            missing_months.append(ym)

    # Fetch missing current-month funding via public fapi
    if missing_months:
        api_json = target_dir / f"{symbol}-fundingRate-fapi-{dates[0]}_to_{dates[-1]}.json"
        if not api_json.exists():
            start_dt = dt.datetime.strptime(f"{missing_months[0]}-01", "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
            end_dt = dt.datetime.strptime(dates[-1], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
            try:
                resp = requests.get(
                    "https://fapi.binance.com/fapi/v1/fundingRate",
                    params={
                        "symbol": symbol,
                        "startTime": int(start_dt.timestamp() * 1000),
                        "endTime": int(end_dt.timestamp() * 1000),
                        "limit": 1000,
                    },
                    timeout=20,
                )
                if resp.status_code == 200 and isinstance(resp.json(), list) and resp.json():
                    api_json.write_bytes(resp.content)
            except Exception as exc:
                logger.warning("fapi funding fallback failed for %s: %s", symbol, exc)
        if api_json.exists():
            out.append({"source": "fapi_public", "period": missing_months[-1], "path": str(api_json)})
    return out


def _download_coinbase_btc_5m(dates: list[str], raw_dir: Path) -> dict[str, Any]:
    """Fetch real Coinbase Exchange public BTC-USD 5m candles for Coinbase Spot Premium (best-effort)."""
    out_dir = raw_dir / "coinbase" / "BTC-USD"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / f"coinbase_BTCUSD_5m_{dates[0]}_to_{dates[-1]}.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 0:
        return {"available": True, "path": str(out_pq), "source": "coinbase_exchange_public"}

    start_dt = dt.datetime.strptime(dates[0], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    end_dt = dt.datetime.strptime(dates[-1], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)

    # Coinbase returns up to 300 candles per request -> 300 * 5m = 25 hours -> 1 day per request (90 requests)
    chunks = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + dt.timedelta(hours=24), end_dt)
        chunks.append((cur, nxt))
        cur = nxt

    def _fetch_chunk(pair: tuple[dt.datetime, dt.datetime]) -> list[list[float]]:
        s, e = pair
        url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
        params = {"start": s.isoformat(), "end": e.isoformat(), "granularity": 300}
        headers = {"User-Agent": "alpha-miner-research/0.3"}
        for _ in range(2):
            try:
                r = requests.get(url, params=params, headers=headers, timeout=15)
                if r.status_code == 200 and isinstance(r.json(), list):
                    return r.json()
            except Exception:
                pass
        return []

    # Probe first chunk to confirm reachability before fanning out
    probe = _fetch_chunk(chunks[-1])
    if not probe:
        logger.warning("Coinbase public candles API unreachable; proceeding with Binance Spot BTCUSDT basis only.")
        return {"available": False, "path": None, "source": "coinbase_unreachable"}

    all_rows = list(probe)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_fetch_chunk, chunks[:-1]):
            all_rows.extend(res)

    if not all_rows:
        return {"available": False, "path": None, "source": "coinbase_empty"}

    # Coinbase candle: [time_sec_open, low, high, open, close, volume] -> available at (time_sec_open + 300) * 1000
    df = (
        pl.DataFrame(
            {
                "available_time_ms": [(int(r[0]) + 300) * 1000 for r in all_rows],
                "cb_btc_close": [float(r[4]) for r in all_rows],
                "cb_btc_volume": [float(r[5]) for r in all_rows],
            }
        )
        .sort("available_time_ms")
        .unique(subset=["available_time_ms"], keep="last", maintain_order=True)
    )
    df.write_parquet(out_pq, compression="zstd")
    logger.info("Downloaded %d real Coinbase BTC-USD 5m candles -> %s", df.height, out_pq.name)
    return {"available": True, "path": str(out_pq), "rows": df.height, "source": "coinbase_exchange_public"}


def main():
    parser = argparse.ArgumentParser(description="Download Alpha Miner v3 90-day x 4-symbol multi-source dataset")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])
    parser.add_argument("--end-date", default="2026-12-13")
    parser.add_argument("--n-days", type=int, default=90)
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = resolve_path(cfg, cfg["data"]["raw_dir"])
    exp_dir = resolve_path(cfg, cfg["data"]["experiments_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    end_d = dt.datetime.strptime(args.end_date, "%Y-%m-%d").date()
    dates = [(end_d - dt.timedelta(days=args.n_days - 1 - i)).strftime("%Y-%m-%d") for i in range(args.n_days)]
    print(f"Fetching {len(dates)}-day v3 multi-source dataset ({dates[0]} -> {dates[-1]}) for {args.symbols}")

    manifest: dict[str, Any] = {
        "version": "v3_90d_4sym",
        "symbols": args.symbols,
        "dates": dates,
        "klines_1m": {},
        "premium_1m": {},
        "spot_1m": {},
        "metrics_5m": {},
        "funding": {},
        "coinbase_btc_5m": {},
    }

    for sym in args.symbols:
        logger.info("=== Downloading %s (klines 1m, premium 1m, spot 1m, funding, 5m metrics) ===", sym)
        manifest["klines_1m"][sym] = _download_monthly_or_daily_kline(sym, dates, raw_dir, "futures_um", "klines", "1m")
        manifest["premium_1m"][sym] = _download_monthly_or_daily_kline(sym, dates, raw_dir, "futures_um", "premiumIndexKlines", "1m")
        manifest["spot_1m"][sym] = _download_monthly_or_daily_kline(sym, dates, raw_dir, "spot", "klines", "1m")
        manifest["funding"][sym] = _download_funding_all(sym, dates, raw_dir)

        # 5m metrics (daily tiny ~10KB zips -> 16 parallel workers)
        m_list = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [
                ex.submit(
                    download_binance_daily_trades,
                    sym, d, raw_dir, "futures_um", "metrics", BASE_URL, None, False, 45, 2, True,
                )
                for d in dates
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res.get("available"):
                    m_list.append({"date": res["date"], "zip_path": res["zip_path"], "checksum_verified": res["checksum_verified"]})
        manifest["metrics_5m"][sym] = sorted(m_list, key=lambda x: x["date"])
        logger.info(
            "%s done: klines=%d files, prem=%d files, spot=%d files, metrics=%d/%d days, funding=%d",
            sym,
            len(manifest["klines_1m"][sym]),
            len(manifest["premium_1m"][sym]),
            len(manifest["spot_1m"][sym]),
            len(manifest["metrics_5m"][sym]),
            len(dates),
            len(manifest["funding"][sym]),
        )

    # Best-effort Coinbase BTC-USD 5m spot candles
    manifest["coinbase_btc_5m"] = _download_coinbase_btc_5m(dates, raw_dir)

    out_path = exp_dir / f"manifest_v3_{dates[0]}_to_{dates[-1]}.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (exp_dir / "latest_v3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"v3 Manifest saved -> {out_path}")
    print(f"Coinbase BTC-USD 5m available: {manifest['coinbase_btc_5m'].get('available')}")


if __name__ == "__main__":
    main()
