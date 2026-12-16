from __future__ import annotations

import datetime as dt
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from src.utils.logging_utils import get_logger

logger = get_logger("alpha_miner.multisource")


def _read_zip_csv(zip_path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return pl.DataFrame()
        with zf.open(csv_names[0]) as f:
            raw = f.read()
    # Check if header present
    first_line = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
    parts = first_line.split(",")
    has_header = False
    if parts:
        try:
            float(parts[0])
        except ValueError:
            has_header = True
    return pl.read_csv(raw, has_header=has_header, infer_schema_length=2000)


def _parse_iso_or_epoch_ms(series: pl.Series) -> np.ndarray:
    """Parse either ISO datetime strings ('2026-12-13 00:05:00') or integer epoch ms into int64 ms."""
    if series.dtype in (pl.Int64, pl.Int32, pl.UInt64, pl.Float64):
        arr = series.cast(pl.Int64).to_numpy()
        if len(arr) > 0 and arr[0] < 10**11:
            return arr * 1000
        if len(arr) > 0 and arr[0] > 10**14:
            return arr // 1000
        return arr
    # Parse UTC datetime strings
    parsed = series.str.strip_chars().str.to_datetime(strict=False, time_unit="ms")
    return parsed.cast(pl.Int64).to_numpy()


def load_metrics_5m(zip_paths: list[Path]) -> pl.DataFrame:
    """Load Binance Vision 5m futures metrics (OI, top-trader L/S, global L/S, taker L/S).

    Causality: Binance `create_time` is the snapshot end timestamp of each 5m bar,
    so `available_time_ms = create_time` (strictly causal when joined with `available_time_ms <= T`).
    """
    frames: list[pl.DataFrame] = []
    for zp in sorted(zip_paths):
        if not zp or not zp.exists():
            continue
        df = _read_zip_csv(zp)
        if df.height == 0:
            continue
        cols = {c.lower().strip(): c for c in df.columns}
        ts_col = cols.get("create_time") or df.columns[0]
        ts_ms = _parse_iso_or_epoch_ms(df[ts_col])

        def col_f(name: str, fallback_idx: int) -> np.ndarray:
            c = cols.get(name) or (df.columns[fallback_idx] if fallback_idx < len(df.columns) else None)
            if c is None:
                return np.full(df.height, np.nan, dtype=np.float64)
            return df[c].cast(pl.Float64, strict=False).to_numpy()

        # Standard Binance metrics columns:
        # create_time, symbol, sum_open_interest, sum_open_interest_value,
        # count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio,
        # count_long_short_ratio, sum_taker_long_short_vol_ratio
        frames.append(
            pl.DataFrame(
                {
                    "available_time_ms": ts_ms.astype(np.int64),
                    "open_interest": col_f("sum_open_interest", 2),
                    "open_interest_value": col_f("sum_open_interest_value", 3),
                    "top_ls_account_ratio": col_f("count_toptrader_long_short_ratio", 4),
                    "top_ls_position_ratio": col_f("sum_toptrader_long_short_ratio", 5),
                    "global_ls_account_ratio": col_f("count_long_short_ratio", 6),
                    "taker_ls_vol_ratio": col_f("sum_taker_long_short_vol_ratio", 7),
                }
            )
        )

    if not frames:
        return pl.DataFrame(
            schema={
                "available_time_ms": pl.Int64,
                "open_interest": pl.Float64,
                "open_interest_value": pl.Float64,
                "top_ls_account_ratio": pl.Float64,
                "top_ls_position_ratio": pl.Float64,
                "global_ls_account_ratio": pl.Float64,
                "taker_ls_vol_ratio": pl.Float64,
            }
        )

    out = pl.concat(frames).filter(pl.col("available_time_ms").is_not_null())
    out = out.sort("available_time_ms").unique(subset=["available_time_ms"], keep="last", maintain_order=True)
    return out


def load_premium_index_1m(zip_paths: list[Path]) -> pl.DataFrame:
    """Load Binance Vision 1m premiumIndexKlines.

    Causality: Each 1m bar is ONLY known after `close_time` (col 6) -> `available_time_ms = close_time + 1`!
    Never uses `open_time` to avoid peeking 60s into the future.
    """
    frames: list[pl.DataFrame] = []
    for zp in sorted(zip_paths):
        if not zp or not zp.exists():
            continue
        df = _read_zip_csv(zp)
        if df.height == 0:
            continue
        cols = df.columns
        # Standard kline layout: 0:open_time, 1:open, 2:high, 3:low, 4:close, 5:vol, 6:close_time
        close_t = df[cols[6]].cast(pl.Int64, strict=False).to_numpy()
        prem_close = df[cols[4]].cast(pl.Float64, strict=False).to_numpy()
        prem_high = df[cols[2]].cast(pl.Float64, strict=False).to_numpy()
        prem_low = df[cols[3]].cast(pl.Float64, strict=False).to_numpy()
        frames.append(
            pl.DataFrame(
                {
                    "available_time_ms": (close_t + 1).astype(np.int64),
                    "premium_bps": prem_close * 10000.0,
                    "premium_high_bps": prem_high * 10000.0,
                    "premium_low_bps": prem_low * 10000.0,
                }
            )
        )

    if not frames:
        return pl.DataFrame(
            schema={
                "available_time_ms": pl.Int64,
                "premium_bps": pl.Float64,
                "premium_high_bps": pl.Float64,
                "premium_low_bps": pl.Float64,
            }
        )
    out = pl.concat(frames).filter(pl.col("available_time_ms").is_not_null())
    return out.sort("available_time_ms").unique(subset=["available_time_ms"], keep="last", maintain_order=True)


def load_cross_klines_1m(zip_paths: list[Path], prefix: str) -> pl.DataFrame:
    """Load 1m futures klines for cross-asset (ETHUSDT, SOLUSDT) breadth & taker buy imbalance.

    Causality: `available_time_ms = close_time + 1` (bar strictly closed before timestamp T).
    """
    frames: list[pl.DataFrame] = []
    for zp in sorted(zip_paths):
        if not zp or not zp.exists():
            continue
        df = _read_zip_csv(zp)
        if df.height == 0:
            continue
        cols = df.columns
        # 0:open_time, 1:open, 2:high, 3:low, 4:close, 5:vol, 6:close_time,
        # 7:quote_vol, 8:count, 9:taker_buy_vol, 10:taker_buy_quote_vol
        close_t = df[cols[6]].cast(pl.Int64, strict=False).to_numpy()
        close_p = df[cols[4]].cast(pl.Float64, strict=False).to_numpy()
        q_vol = df[cols[7]].cast(pl.Float64, strict=False).to_numpy()
        tb_qvol = df[cols[10]].cast(pl.Float64, strict=False).to_numpy() if len(cols) > 10 else q_vol * 0.5
        frames.append(
            pl.DataFrame(
                {
                    "available_time_ms": (close_t + 1).astype(np.int64),
                    f"{prefix}_close": close_p,
                    f"{prefix}_quote_vol": q_vol,
                    f"{prefix}_taker_buy_quote_vol": tb_qvol,
                }
            )
        )

    if not frames:
        return pl.DataFrame(
            schema={
                "available_time_ms": pl.Int64,
                f"{prefix}_close": pl.Float64,
                f"{prefix}_quote_vol": pl.Float64,
                f"{prefix}_taker_buy_quote_vol": pl.Float64,
            }
        )
    out = pl.concat(frames).filter(pl.col("available_time_ms").is_not_null())
    return out.sort("available_time_ms").unique(subset=["available_time_ms"], keep="last", maintain_order=True)


def load_funding_rates(funding_entries: list[dict[str, Any]]) -> pl.DataFrame:
    """Load official Binance historical funding rate observations (monthly zip or fapi JSON)."""
    frames: list[pl.DataFrame] = []
    for ent in funding_entries:
        p = Path(ent["path"])
        if not p.exists():
            continue
        if p.suffix == ".zip":
            df = _read_zip_csv(p)
            if df.height == 0:
                continue
            cols = {c.lower().strip(): c for c in df.columns}
            t_col = cols.get("calc_time") or cols.get("funding_time") or df.columns[0]
            r_col = cols.get("last_funding_rate") or cols.get("funding_rate") or df.columns[2]
            frames.append(
                pl.DataFrame(
                    {
                        "available_time_ms": df[t_col].cast(pl.Int64, strict=False),
                        "funding_rate_bps": df[r_col].cast(pl.Float64, strict=False) * 10000.0,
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
    out = pl.concat(frames).filter(pl.col("available_time_ms").is_not_null())
    return out.sort("available_time_ms").unique(subset=["available_time_ms"], keep="last", maintain_order=True)


def load_macro_calendar(calendar_path: Path) -> list[dict[str, Any]]:
    """Load scheduled ex-ante macro event calendar with millisecond UTC timestamps."""
    if not calendar_path.exists():
        return []
    raw = yaml.safe_load(calendar_path.read_text(encoding="utf-8")) or {}
    events = []
    for ev in raw.get("events", []):
        ts_str = str(ev["timestamp_utc"]).replace("Z", "+00:00")
        t_ms = int(dt.datetime.fromisoformat(ts_str).timestamp() * 1000)
        events.append(
            {
                "timestamp_ms": t_ms,
                "timestamp_utc": str(ev["timestamp_utc"]),
                "name": str(ev["name"]),
                "category": str(ev.get("category", "MACRO")),
                "impact": str(ev.get("impact", "HIGH")),
            }
        )
    events.sort(key=lambda x: x["timestamp_ms"])
    return events
