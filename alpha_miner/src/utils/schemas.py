from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Trade:
    trade_id: int
    timestamp: int
    price: float
    quantity: float
    quote_quantity: float
    is_buyer_maker: bool
    aggressor_side: str


@dataclass
class InferredOrder:
    inferred_order_id: str
    start_time: int
    end_time: int
    side: str
    trade_count: int
    total_quantity: float
    total_notional: float
    average_price: float
    first_price: float
    last_price: float
    highest_price: float
    lowest_price: float
    duration_ms: int
    price_impact_bps: float
    inference_confidence: float


@dataclass
class OracleTrade:
    oracle_trade_id: str
    symbol: str
    side: str
    entry_time: int
    exit_time: int
    entry_price: float
    exit_price: float
    holding_time_ms: int
    position_size: float
    gross_return_bps: float
    fee_bps: float
    slippage_bps: float
    net_return_bps: float
    max_favorable_excursion_bps: float
    max_adverse_excursion_bps: float
    label: str


@dataclass
class DiscoveredStrategy:
    strategy_id: str
    strategy_name: str
    direction: str
    market_regime: str
    entry_conditions: list[dict[str, Any]]
    exit_conditions: list[dict[str, Any]]
    stop_loss_bps: float
    take_profit_bps: float
    max_holding_seconds: int
    training_period: str
    validation_period: str
    trade_count: int
    win_rate: float
    profit_factor: float
    average_net_return_bps: float
    max_drawdown: float
    stability_score: float
    execution_assumptions: dict[str, Any]
    # Extended transparent evaluation fields (train / val / test / status)
    test_period: str = ""
    train_metrics: dict[str, Any] = field(default_factory=dict)
    val_metrics: dict[str, Any] = field(default_factory=dict)
    test_metrics: dict[str, Any] = field(default_factory=dict)
    passed_oos: bool = False
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataQualityReport:
    symbol: str
    market: str
    date: str
    raw_file: str
    checksum_verified: bool
    raw_row_count: int
    clean_row_count: int
    duplicate_trade_ids_removed: int
    detected_timestamp_unit: str
    start_timestamp_ms: int
    end_timestamp_ms: int
    span_hours: float
    non_monotonic_raw_count: int
    gap_count_over_threshold: int
    max_gap_ms: int
    invalid_price_count: int
    invalid_qty_count: int
    extreme_price_jump_count: int
    extreme_price_jump_samples: list[dict[str, Any]] = field(default_factory=list)
    total_volume: float = 0.0
    total_notional: float = 0.0
    buy_notional: float = 0.0
    sell_notional: float = 0.0
    min_price: float = 0.0
    max_price: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
