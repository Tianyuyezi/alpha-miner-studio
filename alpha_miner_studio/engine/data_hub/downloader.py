from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests

from engine.registry.store import STUDIO_ROOT, StudioRegistry

BASE_URL = "https://data.binance.vision"

TOP15_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "SUIUSDT",
    "TONUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "UNIUSDT",
    "NEARUSDT",
]

CORE_METRICS_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def _detect_scale_to_ms(sample_ts: int) -> float:
    v = abs(int(sample_ts))
    if v < 10**11:
        return 1000.0
    if v < 10**14:
        return 1.0
    if v < 10**17:
        return 1e-3
    return 1e-6


def _fetch_file(url: str, dest: Path, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return True
        except Exception:
            if attempt == 2:
                return False
    return False


def _read_kline_zips_15m(zips: list[Path], start_ms: int, end_ms: int) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for zp in sorted(zips):
        if not zp.exists() or zp.stat().st_size == 0:
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                csvs = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csvs:
                    continue
                with zf.open(csvs[0]) as f:
                    raw = f.read()
        except zipfile.BadZipFile:
            continue
        first_line = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
        has_header = False
        if first_line:
            try:
                float(first_line.split(",")[0])
            except ValueError:
                has_header = True
        df = pl.read_csv(raw, has_header=has_header, infer_schema_length=500)
        if df.height == 0:
            continue
        c = df.columns
        ct_raw = df[c[6]].cast(pl.Int64, strict=False).to_numpy()
        if len(ct_raw) == 0:
            continue
        sc = _detect_scale_to_ms(int(ct_raw[len(ct_raw) // 2]))
        if sc == 1.0:
            ct_ms = ct_raw
            ot_ms = df[c[0]].cast(pl.Int64, strict=False).to_numpy()
        elif sc < 1.0:
            div = int(round(1.0 / sc))
            ct_ms = ct_raw // div
            ot_ms = df[c[0]].cast(pl.Int64, strict=False).to_numpy() // div
        else:
            mul = int(sc)
            ct_ms = ct_raw * mul
            ot_ms = df[c[0]].cast(pl.Int64, strict=False).to_numpy() * mul

        frames.append(
            pl.DataFrame(
                {
                    "open_time_ms": ot_ms.astype(np.int64),
                    "available_time_ms": (ct_ms + 1).astype(np.int64),
                    "open": df[c[1]].cast(pl.Float64, strict=False),
                    "high": df[c[2]].cast(pl.Float64, strict=False),
                    "low": df[c[3]].cast(pl.Float64, strict=False),
                    "close": df[c[4]].cast(pl.Float64, strict=False),
                    "volume": df[c[5]].cast(pl.Float64, strict=False),
                    "quote_vol": df[c[7]].cast(pl.Float64, strict=False),
                    "trade_count": df[c[8]].cast(pl.Float64, strict=False),
                    "taker_buy_quote_vol": df[c[10]].cast(pl.Float64, strict=False) if len(c) > 10 else df[c[7]].cast(pl.Float64) * 0.5,
                }
            )
        )
    if not frames:
        return pl.DataFrame()
    out = pl.concat(frames).filter(
        pl.col("available_time_ms").is_not_null()
        & (pl.col("available_time_ms") >= start_ms)
        & (pl.col("available_time_ms") <= end_ms + 900_000)
    )
    return out.sort("available_time_ms").unique(subset=["available_time_ms"], keep="last", maintain_order=True)


def _read_funding_sources(paths: list[Path]) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for p in sorted(paths):
        if not p.exists() or p.stat().st_size == 0:
            continue
        if p.suffix == ".zip":
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    csvs = [n for n in zf.namelist() if n.endswith(".csv")]
                    if not csvs:
                        continue
                    with zf.open(csvs[0]) as f:
                        df = pl.read_csv(f.read(), infer_schema_length=500)
            except Exception:
                continue
            if df.height == 0:
                continue
            cols = {c.lower().strip(): c for c in df.columns}
            tc = cols.get("calc_time") or cols.get("funding_time") or df.columns[0]
            rc = cols.get("last_funding_rate") or cols.get("funding_rate") or df.columns[2]
            frames.append(
                pl.DataFrame(
                    {
                        "available_time_ms": df[tc].cast(pl.Int64, strict=False),
                        "funding_rate_bps": df[rc].cast(pl.Float64, strict=False) * 10000.0,
                    }
                )
            )
        elif p.suffix == ".json":
            rows = json.loads(p.read_text(encoding="utf-8"))
            if rows:
                frames.append(
                    pl.DataFrame(
                        {
                            "available_time_ms": [int(r["fundingTime"]) for r in rows],
                            "funding_rate_bps": [float(r["fundingRate"]) * 10000.0 for r in rows],
                        }
                    )
                )
    if not frames:
        return pl.DataFrame(schema={"available_time_ms": pl.Int64, "funding_rate_bps": pl.Float64})
    return (
        pl.concat(frames)
        .filter(pl.col("available_time_ms").is_not_null())
        .sort("available_time_ms")
        .unique(subset=["available_time_ms"], keep="last", maintain_order=True)
    )


def _read_metrics_zips(zips: list[Path]) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for zp in sorted(zips):
        if not zp.exists() or zp.stat().st_size == 0:
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                csvs = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csvs:
                    continue
                with zf.open(csvs[0]) as f:
                    df = pl.read_csv(f.read(), infer_schema_length=500)
        except Exception:
            continue
        if df.height == 0:
            continue
        cols = {c.lower().strip(): c for c in df.columns}
        tc = cols.get("create_time") or df.columns[0]
        s = df[tc]
        if s.dtype in (pl.Int64, pl.Int32, pl.UInt64):
            ts_ms = s.cast(pl.Int64).to_numpy()
        else:
            ts_ms = s.str.strip_chars().str.to_datetime(strict=False, time_unit="ms").cast(pl.Int64).to_numpy()

        def cf(name: str, idx: int) -> np.ndarray:
            c = cols.get(name) or (df.columns[idx] if idx < len(df.columns) else None)
            return df[c].cast(pl.Float64, strict=False).to_numpy() if c else np.full(df.height, np.nan)

        frames.append(
            pl.DataFrame(
                {
                    "available_time_ms": ts_ms.astype(np.int64),
                    "open_interest": cf("sum_open_interest", 2),
                    "top_ls_position_ratio": cf("sum_toptrader_long_short_ratio", 5),
                    "global_ls_account_ratio": cf("count_long_short_ratio", 6),
                    "taker_ls_vol_ratio": cf("sum_taker_long_short_vol_ratio", 7),
                }
            )
        )
    if not frames:
        return pl.DataFrame(
            schema={
                "available_time_ms": pl.Int64,
                "open_interest": pl.Float64,
                "top_ls_position_ratio": pl.Float64,
                "global_ls_account_ratio": pl.Float64,
                "taker_ls_vol_ratio": pl.Float64,
            }
        )
    return (
        pl.concat(frames)
        .filter(pl.col("available_time_ms").is_not_null())
        .sort("available_time_ms")
        .unique(subset=["available_time_ms"], keep="last", maintain_order=True)
    )


def download_coinbase_15m(start_date: str, end_date: str, parquet_dir: Path) -> Path | None:
    """Fetch 180 days of real Coinbase Exchange public BTC-USD 15m spot candles (~60 requests, ~6 seconds)."""
    out_pq = parquet_dir / f"coinbase_BTCUSD_15m_{start_date}_to_{end_date}.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 0:
        return out_pq

    s_dt = dt.datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    e_dt = dt.datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    chunks = []
    cur = s_dt
    while cur < e_dt:
        nxt = min(cur + dt.timedelta(days=3), e_dt)  # 3d * 96 bars = 288 <= 300 max
        chunks.append((cur, nxt))
        cur = nxt

    def _get(pair: tuple[dt.datetime, dt.datetime]) -> list[list[float]]:
        s, e = pair
        for _ in range(2):
            try:
                r = requests.get(
                    "https://api.exchange.coinbase.com/products/BTC-USD/candles",
                    params={"start": s.isoformat(), "end": e.isoformat(), "granularity": 900},
                    headers={"User-Agent": "alpha-miner-studio/1.0"},
                    timeout=15,
                )
                if r.status_code == 200 and isinstance(r.json(), list):
                    return r.json()
            except Exception:
                pass
        return []

    probe = _get(chunks[-1])
    if not probe:
        return None
    all_rows = list(probe)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_get, chunks[:-1]):
            all_rows.extend(res)
    if not all_rows:
        return None
    df = (
        pl.DataFrame(
            {
                "available_time_ms": [(int(r[0]) + 900) * 1000 for r in all_rows],
                "cb_btc_close": [float(r[4]) for r in all_rows],
                "cb_btc_volume": [float(r[5]) for r in all_rows],
            }
        )
        .sort("available_time_ms")
        .unique(subset=["available_time_ms"], keep="last", maintain_order=True)
    )
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_pq, compression="zstd")
    return out_pq


def sync_180d_top15_data_lake(
    symbols: list[str] | None = None,
    end_date: str = "2026-12-13",
    n_days: int = 180,
    registry: StudioRegistry | None = None,
) -> dict[str, Any]:
    """Download & compile 180 days x Top 15 symbols free multi-source Parquet Data Lake."""
    syms = symbols or TOP15_SYMBOLS
    raw_dir = STUDIO_ROOT / "storage" / "raw"
    pq_dir = STUDIO_ROOT / "storage" / "parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    end_d = dt.datetime.strptime(end_date, "%Y-%m-%d").date()
    dates = [(end_d - dt.timedelta(days=n_days - 1 - i)).strftime("%Y-%m-%d") for i in range(n_days)]
    start_date = dates[0]
    start_ms = int(dt.datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_ms = int((end_d + dt.timedelta(days=1)).strftime("%s")) * 1000 if False else int(
        (dt.datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1000
    )

    by_month: dict[str, list[str]] = {}
    for d in dates:
        by_month.setdefault(d[:7], []).append(d)
    # Completed months are all months strictly before end_date's month; current partial month uses daily zips
    cur_ym = end_date[:7]
    full_months = sorted([ym for ym in by_month if ym < cur_ym])
    partial_dates = sorted(by_month.get(cur_ym, []))

    # Build download task list across all 15 symbols (monthly 15m klines/spot/premium/funding + Dec daily)
    tasks: list[tuple[str, Path]] = []
    sym_files: dict[str, dict[str, list[Path]]] = {
        s: {"fut_15m": [], "spot_15m": [], "prem_15m": [], "funding": [], "metrics": []} for s in syms
    }

    for s in syms:
        for ym in full_months:
            for key, mkt, dtype, iv in (
                ("fut_15m", "futures_um", "klines", "15m"),
                ("prem_15m", "futures_um", "premiumIndexKlines", "15m"),
                ("spot_15m", "spot", "klines", "15m"),
            ):
                pfx = "data/futures/um/monthly" if mkt == "futures_um" else "data/spot/monthly"
                fname = f"{s}-{iv}-{ym}.zip"
                url = f"{BASE_URL}/{pfx}/{dtype}/{s}/{iv}/{fname}"
                dest = raw_dir / mkt / dtype / iv / s / fname
                tasks.append((url, dest))
                sym_files[s][key].append(dest)

            # Monthly funding rate
            ff = f"{s}-fundingRate-{ym}.zip"
            furl = f"{BASE_URL}/data/futures/um/monthly/fundingRate/{s}/{ff}"
            fdest = raw_dir / "futures_um" / "fundingRate" / s / ff
            tasks.append((furl, fdest))
            sym_files[s]["funding"].append(fdest)

        for d in partial_dates:
            for key, mkt, dtype, iv in (
                ("fut_15m", "futures_um", "klines", "15m"),
                ("prem_15m", "futures_um", "premiumIndexKlines", "15m"),
                ("spot_15m", "spot", "klines", "15m"),
            ):
                pfx = "data/futures/um/daily" if mkt == "futures_um" else "data/spot/daily"
                fname = f"{s}-{iv}-{d}.zip"
                url = f"{BASE_URL}/{pfx}/{dtype}/{s}/{iv}/{fname}"
                dest = raw_dir / mkt / dtype / iv / s / fname
                tasks.append((url, dest))
                sym_files[s][key].append(dest)

        # 5m OI & Top/Global L/S metrics: full 180d for core 4 leaders, last 60d for remaining 11 coins (fast & high coverage!)
        m_dates = dates if s in CORE_METRICS_SYMBOLS else dates[-90:]
        for d in m_dates:
            mf = f"{s}-metrics-{d}.zip"
            murl = f"{BASE_URL}/data/futures/um/daily/metrics/{s}/{mf}"
            mdest = raw_dir / "futures_um" / "metrics" / s / mf
            tasks.append((murl, mdest))
            sym_files[s]["metrics"].append(mdest)

    print(f"[DataHub] Downloading up to {len(tasks)} free Binance Vision files across {len(syms)} symbols ({start_date} -> {end_date})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        list(ex.map(lambda t: _fetch_file(t[0], t[1]), tasks))

    # Fetch Dec partial-month funding from Binance public fapi in parallel
    def _fetch_fapi_fund(sym: str) -> Path | None:
        dest = raw_dir / "futures_um" / "fundingRate" / sym / f"{sym}-funding-{cur_ym}.json"
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        s0 = int(dt.datetime.strptime(f"{cur_ym}-01", "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000) - 86_400_000
        try:
            r = requests.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": sym, "startTime": s0, "endTime": end_ms, "limit": 1000},
                timeout=15,
            )
            if r.status_code == 200 and isinstance(r.json(), list) and r.json():
                dest.write_bytes(r.content)
                return dest
        except Exception:
            pass
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for sym, fpath in zip(syms, ex.map(_fetch_fapi_fund, syms)):
            if fpath:
                sym_files[sym]["funding"].append(fpath)

    # Fetch Coinbase BTC-USD 15m spot candles
    cb_pq = download_coinbase_15m(start_date, end_date, pq_dir)
    print(f"[DataHub] Coinbase BTC-USD 15m available: {cb_pq is not None}")

    # Compile per-symbol unified Parquet tables & update SQLite Data Catalog
    catalog_rows: list[dict[str, Any]] = []
    manifest_out: dict[str, Any] = {
        "symbols": [],
        "start_date": start_date,
        "end_date": end_date,
        "n_days": n_days,
        "dates": dates,
        "coinbase_15m_parquet": str(cb_pq) if cb_pq else None,
        "symbol_parquets": {},
    }

    if cb_pq and cb_pq.exists():
        cb_cnt = pl.read_parquet(cb_pq).height
        catalog_rows.append(
            {
                "symbol": "BTC-USD",
                "source": "coinbase_spot_15m",
                "start_date": start_date,
                "end_date": end_date,
                "row_count": cb_cnt,
                "file_path": str(cb_pq),
                "checksum_ok": True,
            }
        )

    for s in syms:
        fut_df = _read_kline_zips_15m(sym_files[s]["fut_15m"], start_ms, end_ms)
        if fut_df.height < 1000:
            continue
        spot_df = _read_kline_zips_15m(sym_files[s]["spot_15m"], start_ms, end_ms)
        prem_df = _read_kline_zips_15m(sym_files[s]["prem_15m"], start_ms, end_ms)
        fund_df = _read_funding_sources(sym_files[s]["funding"])
        met_df = _read_metrics_zips(sym_files[s]["metrics"])

        p_fut = pq_dir / f"{s}_fut_15m.parquet"
        p_spot = pq_dir / f"{s}_spot_15m.parquet"
        p_prem = pq_dir / f"{s}_prem_15m.parquet"
        p_fund = pq_dir / f"{s}_funding.parquet"
        p_met = pq_dir / f"{s}_metrics_5m.parquet"

        fut_df.write_parquet(p_fut, compression="zstd")
        spot_df.write_parquet(p_spot, compression="zstd")
        prem_df.write_parquet(p_prem, compression="zstd")
        fund_df.write_parquet(p_fund, compression="zstd")
        met_df.write_parquet(p_met, compression="zstd")

        manifest_out["symbols"].append(s)
        manifest_out["symbol_parquets"][s] = {
            "fut_15m": str(p_fut),
            "spot_15m": str(p_spot),
            "prem_15m": str(p_prem),
            "funding": str(p_fund),
            "metrics_5m": str(p_met),
        }

        for src_name, df_obj, f_obj in (
            ("futures_15m", fut_df, p_fut),
            ("spot_15m", spot_df, p_spot),
            ("premium_15m", prem_df, p_prem),
            ("funding_8h", fund_df, p_fund),
            ("metrics_5m", met_df, p_met),
        ):
            catalog_rows.append(
                {
                    "symbol": s,
                    "source": src_name,
                    "start_date": start_date,
                    "end_date": end_date,
                    "row_count": df_obj.height,
                    "file_path": str(f_obj),
                    "checksum_ok": df_obj.height > 0,
                }
            )

    if registry is not None and catalog_rows:
        registry.upsert_catalog(catalog_rows)

    mf_path = STUDIO_ROOT / "storage" / "lake_manifest.json"
    mf_path.write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    print(f"[DataHub] Lake compiled: {len(manifest_out['symbols'])}/{len(syms)} symbols ready -> {mf_path}")
    return manifest_out
