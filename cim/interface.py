"""
Data models for the CIM (Continuous Intraday Market) system.
This module defines Pydantic models for orders and trades data.
"""

import datetime
from enum import IntEnum, StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, PlainValidator
from pydantic.functional_serializers import PlainSerializer
from sortedcontainers import SortedList

from cim.general_util import UniqueIDGenerator


class Zone(StrEnum):
    """Zone enumeration representing different market areas."""

    SPAIN = "10YES-REE------0"
    PORTUGAL = "10YPT-REN------W"


class OrderType(StrEnum):
    """Order type enumeration."""

    SELL = "V"  # Venta (Sell)
    BUY = "C"  # Compra (Buy)


class ExecutionCondition(StrEnum):
    """Execution condition enumeration."""

    NONE = ""
    ICEBERG = "ICE"  # Iceberg order
    IOC = "IOC"  # Immediate or Cancel
    FOK = "FOK"  # Fill or Kill


class ValidityCondition(StrEnum):
    """Validity condition enumeration."""

    GTD = "GTD"  # Good Till Date
    GFS = "GFS"  # Good For Session


class DurationType(IntEnum):
    """Contract duration type enumeration (in minutes)."""

    QUARTER_HOUR = 15  # 15 minutes contract
    HOUR = 60  # 1 hour contract


class MarketParticipant(BaseModel):
    """
    Represents a market participant with zone, agent, and unit information.
    """

    zone: Annotated[Zone, Field(description="Zone where the agent belongs")]
    agent: Annotated[str, Field(description="Agent ID")]
    unit: Annotated[str, Field(description="Unit belonging to the agent")]


# Default market participant representing "us" in the simulation.
OUR_PARTICIPANT = MarketParticipant(
    zone=Zone.SPAIN,
    agent="SIMULATOR",
    unit="SIMULATOR_UNIT",
)

_order_record_id_generator = UniqueIDGenerator()


class OrderRecord(BaseModel):
    """
    Represents a historical order record in the electricity market.

    This model corresponds to the structure of the orders file described in the documentation.
    """

    id: Annotated[
        int, Field(description="Order ID", default_factory=_order_record_id_generator.get)
    ] = -1  # HACK: Redundantly set default value in order to avoid mypy error
    target_time: Annotated[datetime.datetime, Field(description="Contract start time")]
    duration_type: Annotated[
        DurationType, Field(description="Duration of the contract (HOUR or QUARTER_HOUR)")
    ]
    participant: Annotated[MarketParticipant, Field(description="Market participant information")]
    price: Annotated[float, Field(description="Order price in EUR/MWh")]
    quantity: Annotated[float, Field(description="Order quantity in MWh")]
    order_type: Annotated[OrderType, Field(description="Order type: sell (V) or buy (C)")]
    execution_condition: Annotated[ExecutionCondition, Field(description="Execution condition")]
    validity_condition: Annotated[ValidityCondition, Field(description="Validity condition")]
    reduced_quantity: Annotated[
        float | None, Field(description="Quantity shown in order book for iceberg orders in MWh")
    ]
    peak_price_delta: Annotated[
        float | None, Field(description="Price increment for each chunk in iceberg orders")
    ]
    submission_time: Annotated[
        datetime.datetime,
        Field(description="Time when the order was submitted"),
    ]


class HistoricalTradeRecord(BaseModel):
    """
    Represents a historical trade record from OMIE market data.

    This model corresponds to the structure of the trades file described in the documentation.
    Contains actual trades that occurred in the market, used for analysis but not simulation.
    """

    target_time: Annotated[datetime.datetime, Field(description="Contract start time")]
    duration_type: Annotated[
        DurationType, Field(description="Duration of the contract (HOUR or QUARTER_HOUR)")
    ]
    buyer: Annotated[MarketParticipant | None, Field(description="Buyer information")]
    seller: Annotated[MarketParticipant | None, Field(description="Seller information")]
    price: Annotated[float, Field(description="Trade price in EUR/MWh")]
    quantity: Annotated[float, Field(description="Trade quantity in MWh")]
    matching_time: Annotated[
        datetime.datetime, Field(description="Time when the trade was matched")
    ]


class MarketHistory(BaseModel):
    """
    Represents the market history
    """

    orders: Annotated[list[OrderRecord], Field(description="List of order records")]
    trades: Annotated[list[HistoricalTradeRecord], Field(description="List of trade records")]


class BatteryProperty(BaseModel):
    """
    Represents the properties of a battery.
    """

    rated_power: Annotated[float, Field(description="Rated power of the battery in MW")]
    rated_capacity: Annotated[float, Field(description="Rated capacity of the battery in MWh")]
    charging_loss_rate: Annotated[float, Field(description="Charging loss rate of the battery")]
    discharging_loss_rate: Annotated[
        float, Field(description="Discharging loss rate of the battery")
    ]


class BlockTradingInfo(BaseModel):
    """Trading information accumulated during a block."""

    sell_volume: Annotated[
        float, Field(description="Total selling volume in MWh (positive for selling)")
    ] = 0.0
    sell_income: Annotated[
        float, Field(description="Total income from selling in EUR (positive income from selling)")
    ] = 0.0
    buy_volume: Annotated[
        float, Field(description="Total buying volume in MWh (positive for buying)")
    ] = 0.0
    buy_cost: Annotated[
        float, Field(description="Total cost for buying in EUR (positive cost for buying)")
    ] = 0.0

    @property
    def trading_volume(self) -> float:
        """Net trading volume (positive = net selling/discharge, same as required_discharge)."""
        return self.sell_volume - self.buy_volume

    @property
    def trading_income(self) -> float:
        """Net trading income (positive = net income)."""
        return self.sell_income - self.buy_cost


_order_on_book_id_generator = UniqueIDGenerator()


class OrderOnBook(BaseModel):
    """
    Represents an order on the order book.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: Annotated[
        int,
        Field(
            description="Unique chunk ID for this order book entry",
            default_factory=_order_on_book_id_generator.get,
        ),
    ] = -1  # HACK: Redundantly set default value in order to avoid mypy error
    original_id: Annotated[int, Field(description="Original order ID")]
    target_time: Annotated[datetime.datetime, Field(description="Contract start time")]
    duration_type: Annotated[
        DurationType, Field(description="Duration of the contract (HOUR or QUARTER_HOUR)")
    ]
    price: Annotated[float, Field(description="Order price in EUR/MWh")]
    quantity: Annotated[float, Field(description="Order quantity in MWh")]
    order_type: Annotated[OrderType, Field(description="Order type: sell (V) or buy (C)")]
    submission_time: Annotated[
        datetime.datetime,
        Field(description="Time when the order was submitted"),
    ]

    def buy_order_key(self) -> tuple[float, datetime.datetime, int]:
        return (-self.price, self.submission_time, self.chunk_id)

    def sell_order_key(self) -> tuple[float, datetime.datetime, int]:
        return (self.price, self.submission_time, self.chunk_id)


def _buy_orders_list_validator(value: Any) -> SortedList[OrderOnBook]:
    if isinstance(value, SortedList):
        return value
    else:
        return SortedList(
            (
                OrderOnBook.model_validate(item) if isinstance(item, dict) else item
                for item in value
            ),
            key=OrderOnBook.buy_order_key,
        )


def _sell_orders_list_validator(value: Any) -> SortedList[OrderOnBook]:
    if isinstance(value, SortedList):
        return value
    else:
        return SortedList(
            (
                OrderOnBook.model_validate(item) if isinstance(item, dict) else item
                for item in value
            ),
            key=OrderOnBook.sell_order_key,
        )


def _sorted_list_serializer(value: SortedList[OrderOnBook]) -> list[OrderOnBook]:
    """Serialize SortedList to regular list for JSON serialization."""
    return list(value)


BuyOrdersList = Annotated[
    SortedList[OrderOnBook],
    PlainValidator(_buy_orders_list_validator),
    PlainSerializer(_sorted_list_serializer),
]
SellOrdersList = Annotated[
    SortedList[OrderOnBook],
    PlainValidator(_sell_orders_list_validator),
    PlainSerializer(_sorted_list_serializer),
]


class Request(BaseModel):
    """
    Represents a request to the CIM system.
    """

    time: Annotated[datetime.datetime, Field(description="Request time")]
    block_time: Annotated[
        datetime.datetime,
        Field(description="Block time corresponding to the request time (1-hour block start)"),
    ]
    block_soc: Annotated[
        float, Field(description="State of charge of the battery at block_time (MWh)")
    ]
    block_trading_info: Annotated[
        dict[datetime.datetime, BlockTradingInfo],
        Field(description="Trading information for each block time"),
    ]
    order_book: Annotated[
        dict[int, OrderOnBook],
        Field(description="Dictionary of orders on the order book, keyed by chunk_id"),
    ]
    order_book_buy: Annotated[
        dict[datetime.datetime, BuyOrdersList],
        Field(
            description="Buy orders grouped by target_time, sorted by descending price and ascending chunk_id"
        ),
    ]
    order_book_sell: Annotated[
        dict[datetime.datetime, SellOrdersList],
        Field(
            description="Sell orders grouped by target_time, sorted by ascending price and ascending chunk_id"
        ),
    ]
    battery_property: Annotated[BatteryProperty, Field(description="Battery properties")]
    day_ahead_prices: Annotated[
        dict[datetime.datetime, float],
        Field(description="Day-ahead marginal prices (EUR/MWh) keyed by delivery time"),
    ]
