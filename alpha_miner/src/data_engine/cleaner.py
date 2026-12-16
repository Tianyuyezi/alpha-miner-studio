from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl

from src.utils.logging_utils import get_logger
from src.utils.schemas import DataQualityReport

logger = get_logger("alpha_miner.cleaner")


def detect_timestamp_unit_and_scale(sample_ts: int) -> tuple[str, float]:
    """Detect epoch timestamp unit and return (unit_name, multiplier_to_ms).

    Examples:
      ~1.7e9  -> seconds      (x 1000)
      ~1.7e12 -> milliseconds (x 1)
      ~1.7e15 -> microseconds (x 1e-3)
      ~1.7e18 -> nanoseconds  (x 1e-6)
    """
    v = abs(int(sample_ts))
    if v < 10**11:
        return "s", 1000.0
    if v < 10**14:
        return "ms", 1.0
    if v < 10**17:
        return "us", 1e-3
    return "ns", 1e-6


def _inspect_csv_header(csv_path: Path) -> tuple[bool, list[str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    parts = [p.strip() for p in first_line.split(",")]
    # Header if first token is non-numeric
    has_header = False
    if parts:
        try:
            int(parts[0])
        except ValueError:
            has_header = True
    return has_header, parts


def _normalize_schema(
    df: pl.DataFrame,
    market: str = "futures_um",
    data_type: str = "trades",
) -> pl.DataFrame:
    """Adapt diverse Binance raw CSV schemas into canonical Trade columns."""
    cols_lower = {c.lower().strip(): c for c in df.columns}

    def pick(candidates: list[str]) -> str | None:
        for cand in candidates:
            if cand in cols_lower:
                return cols_lower[cand]
        return None

    id_col = pick(["id", "trade_id", "agg_trade_id", "a"])
    price_col = pick(["price", "p"])
    qty_col = pick(["qty", "quantity", "q"])
    quote_col = pick(["quote_qty", "quote_quantity", "base_qty"])
    time_col = pick(["time", "timestamp", "transact_time", "t"])
    maker_col = pick(["is_buyer_maker", "isbuyermaker", "m"])

    # If headerless positional schema (column_1, column_2, ...)
    if id_col is None or price_col is None or time_col is None:
        n = len(df.columns)
        c = df.columns
        if data_type == "aggTrades":
            # agg_id, price, qty, first_id, last_id, time, is_buyer_maker[, is_best_match]
            if n >= 7:
                id_col, price_col, qty_col, quote_col, time_col, maker_col = (
                    c[0], c[1], c[2], None, c[5], c[6]
                )
            else:
                raise ValueError(f"Unrecognized headerless aggTrades CSV with {n} columns: {c}")
        else:
            # trades:
            # futures_um (6 cols): id, price, qty, quote_qty, time, is_buyer_maker
            # spot       (7 cols): id, price, qty, quote_qty, time, is_buyer_maker, is_best_match
            if n >= 6:
                id_col, price_col, qty_col, quote_col, time_col, maker_col = (
                    c[0], c[1], c[2], c[3], c[4], c[5]
                )
            else:
                raise ValueError(f"Unrecognized headerless trades CSV with {n} columns: {c}")

    # Parse boolean is_buyer_maker safely whether bool, string ("true"/"false"), or int
    maker_dtype = df.schema[maker_col]
    if maker_dtype == pl.Boolean:
        maker_expr = pl.col(maker_col)
    elif maker_dtype == pl.String or maker_dtype == pl.Utf8:
        maker_expr = pl.col(maker_col).str.to_lowercase().str.strip_chars().is_in(["true", "1", "t", "yes"])
    else:
        maker_expr = pl.col(maker_col).cast(pl.Int64) != 0

    price_expr = pl.col(price_col).cast(pl.Float64)
    qty_expr = pl.col(qty_col).cast(pl.Float64)

    # For COIN-M futures, quote_col might be base_qty (not USD quote); fallback to price * qty if missing
    if quote_col is not None and quote_col.lower() != "base_qty":
        quote_expr = pl.col(quote_col).cast(pl.Float64)
    else:
        quote_expr = (price_expr * qty_expr).alias("quote_quantity")

    out = df.select(
        [
            pl.col(id_col).cast(pl.Int64).alias("trade_id"),
            pl.col(time_col).cast(pl.Int64).alias("raw_timestamp"),
            price_expr.alias("price"),
            qty_expr.alias("quantity"),
            quote_expr.alias("quote_quantity"),
            maker_expr.alias("is_buyer_maker"),
        ]
    )

    # Fill missing/null or non-positive quote_quantity using price * quantity
    out = out.with_columns(
        pl.when(pl.col("quote_quantity").is_null() | (pl.col("quote_quantity") <= 0))
        .then(pl.col("price") * pl.col("quantity"))
        .otherwise(pl.col("quote_quantity"))
        .alias("quote_quantity"),
        pl.when(pl.col("is_buyer_maker"))
        .then(pl.lit("SELL"))
        .otherwise(pl.lit("BUY"))
        .alias("aggressor_side"),
    )
    return out


def normalize_trades_dataframe(
    raw_df: pl.DataFrame,
    symbol: str,
    market: str = "futures_um",
    data_type: str = "trades",
    date_str: str = "unknown",
    raw_file: str = "",
    checksum_verified: bool = False,
    max_price_jump_pct: float = 10.0,
    max_gap_ms: int = 5000,
) -> tuple[pl.DataFrame, DataQualityReport]:
    """Clean, normalize, deduplicate, sort, and audit a raw trades DataFrame.

    Never silently deletes legitimate extreme price moves; logs all anomalies.
    """
    df = _normalize_schema(raw_df, market=market, data_type=data_type)
    raw_row_count = df.height
    warnings: list[str] = []

    if raw_row_count == 0:
        raise ValueError("Raw trade dataset is empty.")

    # Detect timestamp unit from median raw timestamp
    sample_ts = int(df.select(pl.col("raw_timestamp").median()).item())
    unit, scale = detect_timestamp_unit_and_scale(sample_ts)
    if scale == 1.0:
        ts_expr = pl.col("raw_timestamp").cast(pl.Int64)
    elif scale > 1.0:
        ts_expr = (pl.col("raw_timestamp") * int(scale)).cast(pl.Int64)
    else:
        divisor = int(round(1.0 / scale))
        ts_expr = (pl.col("raw_timestamp") // divisor).cast(pl.Int64)

    df = df.with_columns(ts_expr.alias("timestamp")).drop("raw_timestamp")

    # Check invalid prices/quantities (null, NaN, <= 0)
    invalid_price_mask = pl.col("price").is_null() | pl.col("price").is_nan() | (pl.col("price") <= 0)
    invalid_qty_mask = pl.col("quantity").is_null() | pl.col("quantity").is_nan() | (pl.col("quantity") <= 0)
    invalid_price_count = int(df.filter(invalid_price_mask).height)
    invalid_qty_count = int(df.filter(invalid_qty_mask).height)
    if invalid_price_count > 0:
        msg = f"Dropped {invalid_price_count} rows with non-positive/NaN price."
        warnings.append(msg)
        logger.warning(msg)
    if invalid_qty_count > 0:
        msg = f"Dropped {invalid_qty_count} rows with non-positive/NaN quantity."
        warnings.append(msg)
        logger.warning(msg)

    df = df.filter(~invalid_price_mask & ~invalid_qty_mask)

    # Raw timestamp monotonicity check before sorting
    raw_ts_np = df["timestamp"].to_numpy()
    non_monotonic_raw_count = int(np.sum(np.diff(raw_ts_np) < 0)) if len(raw_ts_np) > 1 else 0
    if non_monotonic_raw_count > 0:
        msg = f"Detected {non_monotonic_raw_count} out-of-order raw timestamps; sorted chronologically."
        warnings.append(msg)
        logger.info(msg)

    # Deduplicate by trade_id (keep first after deterministic sort)
    pre_dedup = df.height
    df = df.sort(["timestamp", "trade_id"]).unique(subset=["trade_id"], keep="first", maintain_order=True)
    duplicates_removed = pre_dedup - df.height
    if duplicates_removed > 0:
        msg = f"Removed {duplicates_removed} duplicate trade_id records."
        warnings.append(msg)
        logger.warning(msg)

    # Canonical column ordering matching Trade schema
    df = df.select(
        [
            "trade_id",
            "timestamp",
            "price",
            "quantity",
            "quote_quantity",
            "is_buyer_maker",
            "aggressor_side",
        ]
    )

    # Quality audits on cleaned sorted data (flag only, DO NOT delete extreme moves)
    ts_np = df["timestamp"].to_numpy()
    price_np = df["price"].to_numpy()
    qty_np = df["quantity"].to_numpy()
    quote_np = df["quote_quantity"].to_numpy()
    is_maker_np = df["is_buyer_maker"].to_numpy()

    diffs_ms = np.diff(ts_np) if len(ts_np) > 1 else np.array([0], dtype=np.int64)
    gap_count = int(np.sum(diffs_ms > max_gap_ms))
    max_gap = int(np.max(diffs_ms)) if len(diffs_ms) > 0 else 0
    if gap_count > 0:
        msg = f"Detected {gap_count} inter-trade gaps > {max_gap_ms}ms (max gap: {max_gap}ms)."
        warnings.append(msg)
        logger.info(msg)

    # Extreme single-tick price jumps (flagged, NEVER silently deleted)
    extreme_samples: list[dict[str, Any]] = []
    extreme_count = 0
    if len(price_np) > 1:
        pct_jump = np.abs(np.diff(price_np) / price_np[:-1]) * 100.0
        jump_idx = np.where(pct_jump > max_price_jump_pct)[0]
        extreme_count = int(len(jump_idx))
        if extreme_count > 0:
            msg = f"Flagged {extreme_count} extreme single-tick price jumps > {max_price_jump_pct}% (retained)."
            warnings.append(msg)
            logger.warning(msg)
            for idx in jump_idx[:10]:
                extreme_samples.append(
                    {
                        "index": int(idx + 1),
                        "timestamp": int(ts_np[idx + 1]),
                        "prev_price": float(price_np[idx]),
                        "price": float(price_np[idx + 1]),
                        "jump_pct": round(float(pct_jump[idx]), 4),
                    }
                )

    start_ts = int(ts_np[0])
    end_ts = int(ts_np[-1])
    span_hours = (end_ts - start_ts) / 3_600_000.0
    if span_hours < 23.0:
        msg = f"Dataset time span is {span_hours:.2f} hours (< 23h); verify completeness."
        warnings.append(msg)
        logger.warning(msg)

    buy_notional = float(np.sum(quote_np[~is_maker_np]))
    sell_notional = float(np.sum(quote_np[is_maker_np]))

    report = DataQualityReport(
        symbol=symbol,
        market=market,
        date=date_str,
        raw_file=raw_file,
        checksum_verified=checksum_verified,
        raw_row_count=raw_row_count,
        clean_row_count=df.height,
        duplicate_trade_ids_removed=duplicates_removed,
        detected_timestamp_unit=unit,
        start_timestamp_ms=start_ts,
        end_timestamp_ms=end_ts,
        span_hours=round(span_hours, 4),
        non_monotonic_raw_count=non_monotonic_raw_count,
        gap_count_over_threshold=gap_count,
        max_gap_ms=max_gap,
        invalid_price_count=invalid_price_count,
        invalid_qty_count=invalid_qty_count,
        extreme_price_jump_count=extreme_count,
        extreme_price_jump_samples=extreme_samples,
        total_volume=float(np.sum(qty_np)),
        total_notional=float(np.sum(quote_np)),
        buy_notional=buy_notional,
        sell_notional=sell_notional,
        min_price=float(np.min(price_np)),
        max_price=float(np.max(price_np)),
        warnings=warnings,
    )
    return df, report


def ingest_zip_to_parquet(
    zip_path: Path,
    processed_dir: Path,
    symbol: str,
    date_str: str,
    market: str = "futures_um",
    data_type: str = "trades",
    checksum_verified: bool = False,
    max_price_jump_pct: float = 10.0,
    max_gap_ms: int = 5000,
    force: bool = False,
) -> dict[str, Any]:
    """Unzip Binance Vision archive, preserve raw parquet & cleaned parquet separately, and write quality report."""
    out_dir = processed_dir / market / data_type / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_parquet = out_dir / f"{symbol}-{data_type}-{date_str}.clean.parquet"
    raw_parquet = out_dir / f"{symbol}-{data_type}-{date_str}.raw.parquet"
    quality_json = out_dir / f"{symbol}-{data_type}-{date_str}.quality.json"

    if not force and clean_parquet.exists() and quality_json.exists():
        logger.info("Using cached cleaned Parquet: %s", clean_parquet)
        quality = json.loads(quality_json.read_text(encoding="utf-8"))
        return {
            "clean_parquet": str(clean_parquet),
            "raw_parquet": str(raw_parquet),
            "quality_json": str(quality_json),
            "quality_report": quality,
        }

    extract_dir = zip_path.parent / "_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV found inside {zip_path}")
        csv_name = csv_names[0]
        csv_path = Path(zf.extract(csv_name, path=extract_dir))

    has_header, _ = _inspect_csv_header(csv_path)
    logger.info("Reading CSV %s (has_header=%s) with Polars...", csv_path.name, has_header)
    raw_df = pl.read_csv(
        csv_path,
        has_header=has_header,
        infer_schema_length=10000,
    )
    # Persist unmodified raw snapshot as Parquet
    raw_df.write_parquet(raw_parquet, compression="zstd")

    clean_df, report = normalize_trades_dataframe(
        raw_df=raw_df,
        symbol=symbol,
        market=market,
        data_type=data_type,
        date_str=date_str,
        raw_file=str(zip_path),
        checksum_verified=checksum_verified,
        max_price_jump_pct=max_price_jump_pct,
        max_gap_ms=max_gap_ms,
    )

    clean_df.write_parquet(clean_parquet, compression="zstd")
    quality_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    # Remove temporary extracted CSV to keep disk tidy (zip + raw parquet remain)
    try:
        csv_path.unlink(missing_ok=True)
    except OSError:
        pass

    logger.info(
        "Cleaned %s rows -> %s (%.2f MB)",
        f"{clean_df.height:,}",
        clean_parquet.name,
        clean_parquet.stat().st_size / (1024**2),
    )

    return {
        "clean_parquet": str(clean_parquet),
        "raw_parquet": str(raw_parquet),
        "quality_json": str(quality_json),
        "quality_report": report.to_dict(),
    }


def query_parquet_duckdb(parquet_path: str | Path, sql_template: str) -> pl.DataFrame:
    """Execute analytical SQL over Parquet using DuckDB and return a Polars DataFrame.

    Use `{trades}` as table placeholder in `sql_template`.
    """
    con = duckdb.connect(":memory:")
    try:
        p = str(Path(parquet_path).resolve()).replace("'", "''")
        sql = sql_template.replace("{trades}", f"read_parquet('{p}')")
        arrow_tbl = con.sql(sql).to_arrow_table()
        return pl.from_arrow(arrow_tbl)
    finally:
        con.close()
