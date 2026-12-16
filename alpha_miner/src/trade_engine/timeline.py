from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


@dataclass
class TradeArrays:
    """Contiguous columnar NumPy view of cleaned Level-1 trades for high-speed vectorized/Numba ops."""

    symbol: str
    date: str
    trade_id: np.ndarray        # int64
    timestamp: np.ndarray       # int64 (ms)
    price: np.ndarray           # float64
    quantity: np.ndarray        # float64
    quote_quantity: np.ndarray  # float64
    is_buyer_maker: np.ndarray  # bool (True -> SELL aggressor, False -> BUY aggressor)
    is_buy: np.ndarray          # bool (True -> BUY aggressor)

    @property
    def n_trades(self) -> int:
        return int(len(self.timestamp))

    @property
    def start_ts(self) -> int:
        return int(self.timestamp[0])

    @property
    def end_ts(self) -> int:
        return int(self.timestamp[-1])

    @classmethod
    def from_polars(cls, df: pl.DataFrame, symbol: str = "BTCUSDT", date: str = "") -> "TradeArrays":
        is_maker = df["is_buyer_maker"].to_numpy().astype(np.bool_, copy=False)
        return cls(
            symbol=symbol,
            date=date,
            trade_id=np.ascontiguousarray(df["trade_id"].to_numpy(), dtype=np.int64),
            timestamp=np.ascontiguousarray(df["timestamp"].to_numpy(), dtype=np.int64),
            price=np.ascontiguousarray(df["price"].to_numpy(), dtype=np.float64),
            quantity=np.ascontiguousarray(df["quantity"].to_numpy(), dtype=np.float64),
            quote_quantity=np.ascontiguousarray(df["quote_quantity"].to_numpy(), dtype=np.float64),
            is_buyer_maker=np.ascontiguousarray(is_maker, dtype=np.bool_),
            is_buy=np.ascontiguousarray(~is_maker, dtype=np.bool_),
        )

    @classmethod
    def from_parquet(cls, parquet_path: str | Path, symbol: str = "BTCUSDT", date: str = "") -> "TradeArrays":
        df = pl.read_parquet(parquet_path)
        return cls.from_polars(df, symbol=symbol, date=date)

    def slice_time_range(self, start_ms: int, end_ms: int) -> "TradeArrays":
        lo = int(np.searchsorted(self.timestamp, start_ms, side="left"))
        hi = int(np.searchsorted(self.timestamp, end_ms, side="right"))
        return TradeArrays(
            symbol=self.symbol,
            date=self.date,
            trade_id=self.trade_id[lo:hi],
            timestamp=self.timestamp[lo:hi],
            price=self.price[lo:hi],
            quantity=self.quantity[lo:hi],
            quote_quantity=self.quote_quantity[lo:hi],
            is_buyer_maker=self.is_buyer_maker[lo:hi],
            is_buy=self.is_buy[lo:hi],
        )

    def last_trade_idx_at_or_before(self, query_ts_ms: np.ndarray) -> np.ndarray:
        """Strictly causal index of last trade with timestamp <= query_ts_ms (-1 if none)."""
        return np.searchsorted(self.timestamp, query_ts_ms, side="right") - 1

    def first_trade_idx_at_or_after(self, query_ts_ms: np.ndarray) -> np.ndarray:
        """Index of first trade with timestamp >= query_ts_ms (n_trades if none)."""
        return np.searchsorted(self.timestamp, query_ts_ms, side="left")


def concat_trade_arrays(parts: list[TradeArrays]) -> TradeArrays:
    """Concatenate chronologically ordered multi-day TradeArrays."""
    if not parts:
        raise ValueError("Cannot concatenate empty list of TradeArrays")
    if len(parts) == 1:
        return parts[0]
    ts = np.concatenate([p.timestamp for p in parts])
    tid = np.concatenate([p.trade_id for p in parts])
    order = np.lexsort((tid, ts))
    is_maker = np.concatenate([p.is_buyer_maker for p in parts])[order]
    return TradeArrays(
        symbol=parts[0].symbol,
        date=f"{parts[0].date}_to_{parts[-1].date}",
        trade_id=np.ascontiguousarray(tid[order], dtype=np.int64),
        timestamp=np.ascontiguousarray(ts[order], dtype=np.int64),
        price=np.ascontiguousarray(np.concatenate([p.price for p in parts])[order], dtype=np.float64),
        quantity=np.ascontiguousarray(np.concatenate([p.quantity for p in parts])[order], dtype=np.float64),
        quote_quantity=np.ascontiguousarray(
            np.concatenate([p.quote_quantity for p in parts])[order], dtype=np.float64
        ),
        is_buyer_maker=np.ascontiguousarray(is_maker, dtype=np.bool_),
        is_buy=np.ascontiguousarray(~is_maker, dtype=np.bool_),
    )
