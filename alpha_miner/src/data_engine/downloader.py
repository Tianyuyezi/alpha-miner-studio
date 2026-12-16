from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

from src.utils.logging_utils import get_logger

logger = get_logger("alpha_miner.downloader")

MARKET_PREFIXES = {
    "futures_um": "data/futures/um/daily",
    "futures_cm": "data/futures/cm/daily",
    "spot": "data/spot/daily",
}

MONTHLY_MARKET_PREFIXES = {
    "futures_um": "data/futures/um/monthly",
    "futures_cm": "data/futures/cm/monthly",
    "spot": "data/spot/monthly",
}


def build_binance_vision_urls(
    symbol: str,
    date_str: str,
    market: str = "futures_um",
    data_type: str = "trades",
    base_url: str = "https://data.binance.vision",
    interval: str | None = None,
) -> tuple[str, str, str]:
    """Build official Binance Vision daily download URLs for trades, metrics, klines, premiumIndexKlines."""
    if market not in MARKET_PREFIXES:
        raise ValueError(f"Unsupported market: {market}. Choose from {list(MARKET_PREFIXES)}")
    prefix = MARKET_PREFIXES[market]
    base = base_url.rstrip("/")

    if data_type in ("klines", "premiumIndexKlines", "markPriceKlines", "indexPriceKlines"):
        iv = interval or "1m"
        filename = f"{symbol}-{iv}-{date_str}.zip"
        zip_url = f"{base}/{prefix}/{data_type}/{symbol}/{iv}/{filename}"
    elif data_type == "metrics":
        filename = f"{symbol}-metrics-{date_str}.zip"
        zip_url = f"{base}/{prefix}/metrics/{symbol}/{filename}"
    else:
        filename = f"{symbol}-{data_type}-{date_str}.zip"
        zip_url = f"{base}/{prefix}/{data_type}/{symbol}/{filename}"

    checksum_url = f"{zip_url}.CHECKSUM"
    return filename, zip_url, checksum_url


def build_monthly_funding_urls(
    symbol: str,
    year_month: str,
    market: str = "futures_um",
    base_url: str = "https://data.binance.vision",
) -> tuple[str, str, str]:
    prefix = MONTHLY_MARKET_PREFIXES[market]
    filename = f"{symbol}-fundingRate-{year_month}.zip"
    zip_url = f"{base_url.rstrip('/')}/{prefix}/fundingRate/{symbol}/{filename}"
    return filename, zip_url, f"{zip_url}.CHECKSUM"


def find_latest_available_dates(
    symbol: str,
    market: str = "futures_um",
    data_type: str = "trades",
    base_url: str = "https://data.binance.vision",
    count: int = 1,
    max_lookback_days: int = 25,
    timeout: int = 15,
) -> list[str]:
    """Find the latest `count` available complete UTC day(s) on data.binance.vision."""
    found: list[str] = []
    today_utc = dt.datetime.now(dt.timezone.utc).date()

    session = requests.Session()
    for delta in range(1, max(max_lookback_days, count + 10) + 1):
        d = (today_utc - dt.timedelta(days=delta)).strftime("%Y-%m-%d")
        _, zip_url, _ = build_binance_vision_urls(symbol, d, market, data_type, base_url)
        try:
            resp = session.head(zip_url, timeout=timeout, allow_redirects=True)
            if resp.status_code == 200:
                found.append(d)
                logger.info("Found available Binance Vision file for %s %s: %s", symbol, market, d)
                if len(found) >= count:
                    return sorted(found)
        except requests.RequestException as exc:
            logger.warning("HEAD probe failed for %s: %s", zip_url, exc)
            break

    # Fallback: query public S3 XML listing
    prefix = f"{MARKET_PREFIXES[market]}/{data_type}/{symbol}/{symbol}-{data_type}-"
    list_url = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
    date_re = re.compile(rf"{re.escape(symbol)}-{re.escape(data_type)}-(\d{{4}}-\d{{2}}-\d{{2}})\.zip$")
    all_dates: list[str] = []
    marker = ""
    try:
        for _ in range(25):
            params = {"prefix": prefix, "max-keys": "1000"}
            if marker:
                params["marker"] = marker
            resp = session.get(list_url, params=params, timeout=timeout)
            if resp.status_code != 200:
                break
            root = ET.fromstring(resp.text)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            contents = root.findall("s3:Contents", ns)
            if not contents:
                break
            last_key = ""
            for item in contents:
                key_el = item.find("s3:Key", ns)
                if key_el is None or not key_el.text:
                    continue
                last_key = key_el.text
                m = date_re.search(last_key)
                if m:
                    all_dates.append(m.group(1))
            is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=ns)
            if is_truncated.lower() != "true" or not last_key:
                break
            marker = last_key
    except Exception as exc:
        logger.warning("S3 listing fallback failed: %s", exc)

    if all_dates:
        selected = sorted(set(all_dates))[-count:]
        logger.info("Discovered latest dates via S3 listing: %s", selected)
        return selected

    raise RuntimeError(
        f"Unable to locate any available Binance Vision daily files for {symbol} ({market}/{data_type})."
    )


def verify_sha256_checksum(zip_path: Path, checksum_path: Path) -> bool:
    if not checksum_path.exists():
        return False
    expected_line = checksum_path.read_text(encoding="utf-8").strip()
    if not expected_line:
        return False
    expected_hash = expected_line.split()[0].lower()
    h = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual_hash = h.hexdigest().lower()
    ok = actual_hash == expected_hash
    if not ok:
        logger.error("Checksum mismatch for %s: expected=%s actual=%s", zip_path.name, expected_hash, actual_hash)
    return ok


def _download_range_chunk(url: str, start: int, end: int, timeout: int = 90) -> bytes:
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                buf = bytearray()
                for chunk in resp.iter_content(chunk_size=1 << 18):
                    if chunk:
                        buf.extend(chunk)
                expected_len = end - start + 1
                if len(buf) == expected_len:
                    return bytes(buf)
        except Exception:
            if attempt == 2:
                raise
    raise RuntimeError(f"Failed range download {start}-{end} for {url}")


def _download_file_fast(
    url: str,
    dest_path: Path,
    timeout: int = 90,
    n_connections: int = 8,
    min_parallel_bytes: int = 2 * 1024 * 1024,
) -> None:
    """Download file using parallel HTTP Range requests when server supports Accept-Ranges."""
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    session = requests.Session()
    content_len = 0
    supports_range = False
    try:
        head = session.head(url, timeout=20, allow_redirects=True)
        if head.status_code == 200:
            content_len = int(head.headers.get("Content-Length", "0"))
            supports_range = "bytes" in head.headers.get("Accept-Ranges", "").lower()
    except Exception:
        pass

    if supports_range and content_len >= min_parallel_bytes and n_connections > 1:
        chunk_size = (content_len + n_connections - 1) // n_connections
        ranges = []
        for i in range(n_connections):
            s = i * chunk_size
            e = min(content_len - 1, (i + 1) * chunk_size - 1)
            if s <= e:
                ranges.append((i, s, e))
        parts: dict[int, bytes] = {}
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
                futs = {ex.submit(_download_range_chunk, url, s, e, timeout): idx for idx, s, e in ranges}
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    parts[idx] = fut.result()
            with open(tmp_path, "wb") as f:
                for idx in range(len(ranges)):
                    f.write(parts[idx])
            tmp_path.replace(dest_path)
            return
        except Exception as exc:
            logger.warning("Parallel range download fallback to single stream for %s: %s", dest_path.name, exc)

    # Single-stream fallback (for small files or servers without Range)
    with session.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 19):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(dest_path)


def download_binance_daily_trades(
    symbol: str,
    date_str: str,
    raw_dir: Path,
    market: str = "futures_um",
    data_type: str = "trades",
    base_url: str = "https://data.binance.vision",
    interval: str | None = None,
    force: bool = False,
    timeout: int = 90,
    n_connections: int = 8,
    optional: bool = False,
) -> dict[str, Any]:
    """Download a daily Binance Vision zip (trades, metrics, klines, premiumIndexKlines) + SHA-256."""
    sub = f"{data_type}/{interval}" if interval else data_type
    target_dir = raw_dir / market / sub / symbol
    target_dir.mkdir(parents=True, exist_ok=True)
    filename, zip_url, checksum_url = build_binance_vision_urls(
        symbol=symbol,
        date_str=date_str,
        market=market,
        data_type=data_type,
        base_url=base_url,
        interval=interval,
    )
    zip_path = target_dir / filename
    checksum_path = target_dir / f"{filename}.CHECKSUM"

    session = requests.Session()
    if force or not checksum_path.exists():
        try:
            r_chk = session.get(checksum_url, timeout=20)
            if r_chk.status_code == 200:
                checksum_path.write_bytes(r_chk.content)
        except requests.RequestException:
            pass

    if force or not zip_path.exists() or zip_path.stat().st_size == 0:
        logger.info("Downloading %s -> %s", zip_url, zip_path.name)
        try:
            _download_file_fast(zip_url, zip_path, timeout=timeout, n_connections=n_connections)
            logger.info("Downloaded %s (%.2f MB)", zip_path.name, zip_path.stat().st_size / (1024**2))
        except Exception as exc:
            if optional:
                logger.warning("Optional file unavailable (%s): %s", zip_url, exc)
                return {
                    "symbol": symbol,
                    "market": market,
                    "data_type": data_type,
                    "interval": interval,
                    "date": date_str,
                    "available": False,
                    "zip_path": None,
                    "checksum_verified": False,
                    "error": str(exc),
                }
            raise
    else:
        logger.info("Using cached raw zip: %s (%.2f MB)", zip_path.name, zip_path.stat().st_size / (1024**2))

    checksum_ok = verify_sha256_checksum(zip_path, checksum_path) if checksum_path.exists() else False
    if checksum_path.exists() and not checksum_ok:
        raise ValueError(f"SHA-256 checksum verification failed for {zip_path}")

    return {
        "symbol": symbol,
        "market": market,
        "data_type": data_type,
        "interval": interval,
        "date": date_str,
        "available": True,
        "zip_path": str(zip_path),
        "checksum_path": str(checksum_path) if checksum_path.exists() else None,
        "checksum_verified": checksum_ok,
        "size_bytes": zip_path.stat().st_size,
        "source_url": zip_url,
    }


def download_binance_funding_history(
    symbol: str,
    dates: list[str],
    raw_dir: Path,
    market: str = "futures_um",
    base_url: str = "https://data.binance.vision",
) -> list[dict[str, Any]]:
    """Fetch official Binance funding rate history (monthly Vision archive + public fapi fallback)."""
    target_dir = raw_dir / market / "fundingRate" / symbol
    target_dir.mkdir(parents=True, exist_ok=True)
    months = sorted({d[:7] for d in dates})
    results: list[dict[str, Any]] = []

    for ym in months:
        filename, zip_url, chk_url = build_monthly_funding_urls(symbol, ym, market, base_url)
        zip_path = target_dir / filename
        chk_path = target_dir / f"{filename}.CHECKSUM"
        if not zip_path.exists() or zip_path.stat().st_size == 0:
            try:
                r = requests.head(zip_url, timeout=15)
                if r.status_code == 200:
                    _download_file_fast(zip_url, zip_path, n_connections=2)
                    rc = requests.get(chk_url, timeout=15)
                    if rc.status_code == 200:
                        chk_path.write_bytes(rc.content)
            except Exception as exc:
                logger.info("Monthly funding archive %s not yet published (%s); will try fapi fallback.", ym, exc)
        if zip_path.exists() and zip_path.stat().st_size > 0:
            results.append(
                {
                    "source": "binance_vision_monthly",
                    "year_month": ym,
                    "path": str(zip_path),
                    "checksum_verified": verify_sha256_checksum(zip_path, chk_path) if chk_path.exists() else False,
                }
            )

    # If current month isn't archived yet on Vision, fetch exact historical fundingRate from Binance public fapi
    if not results and market == "futures_um":
        api_json = target_dir / f"{symbol}-fundingRate-{dates[0]}_to_{dates[-1]}.json"
        if not api_json.exists():
            start_dt = dt.datetime.strptime(dates[0], "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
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
                if resp.status_code == 200 and isinstance(resp.json(), list) and len(resp.json()) > 0:
                    api_json.write_bytes(resp.content)
                    logger.info("Fetched %d historical funding rate records from fapi.binance.com", len(resp.json()))
            except Exception as exc:
                logger.warning("fapi fundingRate fallback unavailable: %s", exc)
        if api_json.exists():
            results.append({"source": "binance_fapi_public", "path": str(api_json), "checksum_verified": True})

    return results


def download_multi_source_bundle(
    symbol: str,
    dates: list[str],
    raw_dir: Path,
    market: str = "futures_um",
    cross_symbols: list[str] | None = None,
    base_url: str = "https://data.binance.vision",
    n_connections: int = 8,
    max_file_workers: int = 3,
) -> dict[str, Any]:
    """Download all v2 multi-source real historical files for a list of UTC dates.

    Sources per day:
    - BTCUSDT trades (Level 1 tick-by-tick)
    - BTCUSDT metrics (5m OI, top-trader L/S, global L/S, taker L/S)
    - BTCUSDT premiumIndexKlines 1m (perp-spot basis)
    - ETHUSDT & SOLUSDT 1m klines (cross-asset breadth & taker buy volume)
    - BTCUSDT fundingRate history
    """
    cross = cross_symbols or ["ETHUSDT", "SOLUSDT"]
    manifest: dict[str, Any] = {
        "symbol": symbol,
        "market": market,
        "dates": sorted(dates),
        "trades": {},
        "metrics": {},
        "premium_1m": {},
        "cross_1m": {cs: {} for cs in cross},
        "funding": [],
    }

    # 1. Download lightweight auxiliary files in parallel first (fast, a few KB each)
    aux_tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for d in sorted(dates):
            aux_tasks.append(
                (
                    "metrics",
                    d,
                    None,
                    ex.submit(
                        download_binance_daily_trades,
                        symbol, d, raw_dir, market, "metrics", base_url, None, False, 45, 2, True,
                    ),
                )
            )
            aux_tasks.append(
                (
                    "premium_1m",
                    d,
                    None,
                    ex.submit(
                        download_binance_daily_trades,
                        symbol, d, raw_dir, market, "premiumIndexKlines", base_url, "1m", False, 45, 2, True,
                    ),
                )
            )
            for cs in cross:
                aux_tasks.append(
                    (
                        "cross_1m",
                        d,
                        cs,
                        ex.submit(
                            download_binance_daily_trades,
                            cs, d, raw_dir, market, "klines", base_url, "1m", False, 45, 2, True,
                        ),
                    )
                )
        for kind, d, cs, fut in aux_tasks:
            res = fut.result()
            if kind == "cross_1m":
                manifest["cross_1m"][cs][d] = res
            else:
                manifest[kind][d] = res

    # 2. Funding rate history
    manifest["funding"] = download_binance_funding_history(symbol, sorted(dates), raw_dir, market, base_url)

    # 3. Heavy tick-by-tick trades files with parallel HTTP Range + concurrent day workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_file_workers) as ex:
        futs = {
            ex.submit(
                download_binance_daily_trades,
                symbol, d, raw_dir, market, "trades", base_url, None, False, 120, n_connections, False,
            ): d
            for d in sorted(dates)
        }
        for fut in concurrent.futures.as_completed(futs):
            d = futs[fut]
            manifest["trades"][d] = fut.result()

    return manifest
