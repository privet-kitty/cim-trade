"""
Result management module for the CIM simulator.

This module handles simulation results, including both simulator participant records
and overall market participant statistics.
"""

import csv
import datetime
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from cim.general_util import flatten_dict, unflatten_dict
from cim.interface import OUR_PARTICIPANT, MarketParticipant
from cim.simulator.electronics import BlockRecord
from cim.simulator.orderbook import Trade


def get_flattened_fieldnames(model_class: type[BaseModel]) -> list[str]:
    """
    Get flattened field names for a Pydantic model class.

    This function generates the same field names that would be produced by
    flatten_dict on a model instance, but works from the model class definition.

    Args:
        model_class: Pydantic BaseModel class

    Returns:
        List of flattened field names in the same order as model_fields

    Examples:
        >>> get_flattened_fieldnames(OurTradeRecord)
        ['trade_time', 'target_time', 'price', 'quantity', 'counterparty.zone', 'counterparty.agent', 'counterparty.unit']
    """
    fieldnames = []

    for field_name, field_info in model_class.model_fields.items():
        # Get the field type annotation
        field_type = field_info.annotation

        # Handle nested BaseModel fields
        if isinstance(field_type, type) and issubclass(field_type, BaseModel):
            # Recursively get nested field names
            nested_fields = get_flattened_fieldnames(field_type)
            fieldnames.extend([f"{field_name}.{nested}" for nested in nested_fields])
        else:
            # Regular field
            fieldnames.append(field_name)

    return fieldnames


class OurTradeRecord(BaseModel):
    """Individual trade record for our participant."""

    trade_time: datetime.datetime
    target_time: datetime.datetime
    price: float
    quantity: float  # Positive = we sold, Negative = we bought
    counterparty: MarketParticipant


class MarketParticipantSummary(BaseModel):
    """Summary statistics for a market participant."""

    participant: MarketParticipant
    total_buy_volume: float
    total_sell_volume: float
    total_buy_cost: float  # EUR
    total_sell_income: float  # EUR
    trading_volume: float  # sell_volume - buy_volume (positive = net selling/discharge)
    trading_income: float  # sell_income - buy_cost


class SimulatorResult(BaseModel):
    """Overall simulation result with detailed records."""

    # Time-series records of our participant trades
    our_trades: list[OurTradeRecord]

    # Summary statistics for all market participants (keyed by zone, agent, unit)
    participant_summaries: dict[tuple[str, str, str], MarketParticipantSummary]

    # Block-by-block records for OUR_PARTICIPANT battery operations
    block_records: dict[datetime.datetime, BlockRecord]

    # Simulation time boundaries
    simulation_start: datetime.datetime
    simulation_end: datetime.datetime

    def add_trade(self, trade: Trade, trade_time: datetime.datetime) -> None:
        """Add a trade to the simulation results."""
        # Get participant information from the trade itself
        buyer = trade.buyer
        seller = trade.seller

        # Check if our participant is involved in this trade
        if buyer == OUR_PARTICIPANT:
            # We are the buyer (negative quantity)
            self.our_trades.append(
                OurTradeRecord(
                    trade_time=trade_time,
                    target_time=trade.buy_order.target_time,
                    price=trade.price,
                    quantity=-trade.quantity,  # Negative for buying
                    counterparty=seller,
                )
            )
        elif seller == OUR_PARTICIPANT:
            # We are the seller (positive quantity)
            self.our_trades.append(
                OurTradeRecord(
                    trade_time=trade_time,
                    target_time=trade.sell_order.target_time,
                    price=trade.price,
                    quantity=trade.quantity,  # Positive for selling
                    counterparty=buyer,
                )
            )

        # Update participant summaries
        self._update_participant_summary(buyer, trade.price, trade.quantity, is_buy=True)
        self._update_participant_summary(seller, trade.price, trade.quantity, is_buy=False)

    def _update_participant_summary(
        self, participant: MarketParticipant, price: float, quantity: float, is_buy: bool
    ) -> None:
        """Update the summary statistics for a participant."""
        # Create key from participant details
        key = (participant.zone, participant.agent, participant.unit)

        # Get existing summary or create new one
        if key not in self.participant_summaries:
            self.participant_summaries[key] = MarketParticipantSummary(
                participant=participant,
                total_buy_volume=0.0,
                total_sell_volume=0.0,
                total_buy_cost=0.0,
                total_sell_income=0.0,
                trading_volume=0.0,
                trading_income=0.0,
            )

        summary = self.participant_summaries[key]

        # Update statistics
        value = price * quantity
        if is_buy:
            summary.total_buy_volume += quantity
            summary.total_buy_cost += value
        else:
            summary.total_sell_volume += quantity
            summary.total_sell_income += value

        # Update net values
        summary.trading_volume = summary.total_sell_volume - summary.total_buy_volume
        summary.trading_income = summary.total_sell_income - summary.total_buy_cost


class OverallStatistics(BaseModel):
    """Overall statistics for OUR_PARTICIPANT across the entire simulation period."""

    # Simulation period
    simulation_start: Annotated[datetime.datetime, Field(description="Simulation start time")]
    simulation_end: Annotated[datetime.datetime, Field(description="Simulation end time")]
    n_days: Annotated[float, Field(description="Total simulation duration in days")]

    # Basic revenue statistics
    trading_income: Annotated[float, Field(description="Total income from trading (EUR)")]
    trading_volume: Annotated[float, Field(description="Total trading volume - buy + sell (MWh)")]
    n_trades: Annotated[int, Field(description="Number of individual trades")]
    avg_trade_size: Annotated[float, Field(description="Average trade size (MWh)")]

    # Separate buy/sell statistics
    total_sell_volume: Annotated[float, Field(description="Total energy sold (MWh)")]
    total_sell_income: Annotated[float, Field(description="Total income from selling (EUR)")]
    total_buy_volume: Annotated[float, Field(description="Total energy bought (MWh)")]
    total_buy_cost: Annotated[float, Field(description="Total cost of buying (EUR)")]

    # Trading performance
    sell_buy_ratio: Annotated[float, Field(description="Ratio of sell volume to buy volume")]
    avg_sell_price: Annotated[float, Field(description="Average selling price (EUR/MWh)")]
    avg_buy_price: Annotated[float, Field(description="Average buying price (EUR/MWh)")]
    avg_spread: Annotated[float, Field(description="Average price spread (EUR/MWh)")]

    # Battery operation efficiency
    total_imbalance_cost: Annotated[float, Field(description="Total imbalance costs (EUR)")]
    total_imbalance_volume: Annotated[
        float, Field(description="Total absolute imbalance volume (MWh)")
    ]
    imbalance_occurrence_rate: Annotated[
        float, Field(description="Fraction of blocks with imbalance")
    ]
    avg_soc_utilization: Annotated[float, Field(description="Average SoC as fraction of capacity")]
    soc_range: Annotated[float, Field(description="Difference between max and min SoC (MWh)")]

    # Risk and efficiency indicators
    profit_per_mwh: Annotated[float, Field(description="Profit per unit volume (EUR/MWh)")]
    max_drawdown: Annotated[float, Field(description="Maximum cumulative loss (EUR)")]
    active_days: Annotated[int, Field(description="Number of days with trades")]
    daily_pnl_std: Annotated[float, Field(description="Standard deviation of daily P&L (EUR)")]


def calculate_overall_statistics(
    result: SimulatorResult, battery_capacity: float
) -> OverallStatistics:
    """
    Calculate overall statistics for OUR_PARTICIPANT across the entire simulation period.

    Args:
        result: SimulatorResult containing all simulation data
        battery_capacity: Battery rated capacity in MWh for SoC calculations

    Returns:
        OverallStatistics with all calculated metrics
    """
    if not result.our_trades and not result.block_records:
        # Handle empty simulation case
        return OverallStatistics(
            simulation_start=result.simulation_start,
            simulation_end=result.simulation_end,
            n_days=0.0,
            trading_income=0.0,
            trading_volume=0.0,
            n_trades=0,
            avg_trade_size=0.0,
            total_sell_volume=0.0,
            total_sell_income=0.0,
            total_buy_volume=0.0,
            total_buy_cost=0.0,
            sell_buy_ratio=0.0,
            avg_sell_price=0.0,
            avg_buy_price=0.0,
            avg_spread=0.0,
            total_imbalance_cost=0.0,
            total_imbalance_volume=0.0,
            imbalance_occurrence_rate=0.0,
            avg_soc_utilization=0.0,
            soc_range=0.0,
            profit_per_mwh=0.0,
            max_drawdown=0.0,
            active_days=0,
            daily_pnl_std=0.0,
        )

    # Use simulation boundaries from SimulatorResult
    simulation_start = result.simulation_start
    simulation_end = result.simulation_end
    n_days = (simulation_end - simulation_start).total_seconds() / (24 * 3600)

    # Calculate trade statistics
    n_trades = len(result.our_trades)
    sell_trades = [t for t in result.our_trades if t.quantity > 0]
    buy_trades = [t for t in result.our_trades if t.quantity < 0]

    total_sell_volume = sum(t.quantity for t in sell_trades)
    total_sell_income = sum(t.quantity * t.price for t in sell_trades)
    total_buy_volume = sum(abs(t.quantity) for t in buy_trades)
    total_buy_cost = sum(abs(t.quantity) * t.price for t in buy_trades)

    trading_volume = total_sell_volume + total_buy_volume
    trading_income = total_sell_income - total_buy_cost
    avg_trade_size = trading_volume / n_trades if n_trades > 0 else 0.0

    # Trading performance metrics
    sell_buy_ratio = total_sell_volume / total_buy_volume if total_buy_volume > 0 else float("inf")
    avg_sell_price = total_sell_income / total_sell_volume if total_sell_volume > 0 else 0.0
    avg_buy_price = total_buy_cost / total_buy_volume if total_buy_volume > 0 else 0.0
    avg_spread = avg_sell_price - avg_buy_price

    # Battery operation statistics from block records
    total_imbalance_cost = sum(record.imbalance_cost for record in result.block_records.values())
    total_imbalance_volume = sum(
        abs(record.imbalance_volume) for record in result.block_records.values()
    )

    blocks_with_imbalance = sum(
        1 for record in result.block_records.values() if abs(record.imbalance_volume) > 1e-6
    )
    total_blocks = len(result.block_records)
    imbalance_occurrence_rate = blocks_with_imbalance / total_blocks if total_blocks > 0 else 0.0

    # SoC statistics
    if result.block_records:
        all_socs = []
        for record in result.block_records.values():
            all_socs.extend([record.initial_soc, record.end_soc])

        avg_soc_utilization = (
            sum(all_socs) / len(all_socs) / battery_capacity if battery_capacity > 0 else 0.0
        )
        soc_range = max(all_socs) - min(all_socs)
    else:
        avg_soc_utilization = 0.0
        soc_range = 0.0

    # Risk and efficiency indicators
    profit_per_mwh = trading_income / trading_volume if trading_volume > 0 else 0.0

    # Calculate time-based P&L for max drawdown and daily P&L for volatility
    time_pnl: dict[datetime.datetime, float] = {}
    daily_pnl: dict[datetime.date, float] = {}

    # Collect P&L by time and date from trades
    for trade in result.our_trades:
        trade_time = trade.trade_time
        date = trade_time.date()
        pnl = trade.quantity * trade.price
        time_pnl[trade_time] = time_pnl.get(trade_time, 0.0) + pnl
        daily_pnl[date] = daily_pnl.get(date, 0.0) + pnl

    # Add imbalance costs by time and date
    for record in result.block_records.values():
        block_time = record.block_time
        date = block_time.date()
        time_pnl[block_time] = time_pnl.get(block_time, 0.0) - record.imbalance_cost
        daily_pnl[date] = daily_pnl.get(date, 0.0) - record.imbalance_cost

    # Calculate max drawdown using time-based P&L
    cumulative_pnl = 0.0
    peak_pnl = 0.0
    max_drawdown = 0.0

    for time in sorted(time_pnl.keys()):
        cumulative_pnl += time_pnl[time]
        peak_pnl = max(peak_pnl, cumulative_pnl)
        drawdown = peak_pnl - cumulative_pnl
        max_drawdown = max(max_drawdown, drawdown)

    # Calculate daily P&L standard deviation
    if len(daily_pnl) > 1:
        pnl_values = list(daily_pnl.values())
        mean_pnl = sum(pnl_values) / len(pnl_values)
        variance = sum((pnl - mean_pnl) ** 2 for pnl in pnl_values) / (len(pnl_values) - 1)
        daily_pnl_std = variance**0.5
    else:
        daily_pnl_std = 0.0

    active_days = len(daily_pnl)

    return OverallStatistics(
        simulation_start=simulation_start,
        simulation_end=simulation_end,
        n_days=n_days,
        trading_income=trading_income,
        trading_volume=trading_volume,
        n_trades=n_trades,
        avg_trade_size=avg_trade_size,
        total_sell_volume=total_sell_volume,
        total_sell_income=total_sell_income,
        total_buy_volume=total_buy_volume,
        total_buy_cost=total_buy_cost,
        sell_buy_ratio=sell_buy_ratio,
        avg_sell_price=avg_sell_price,
        avg_buy_price=avg_buy_price,
        avg_spread=avg_spread,
        total_imbalance_cost=total_imbalance_cost,
        total_imbalance_volume=total_imbalance_volume,
        imbalance_occurrence_rate=imbalance_occurrence_rate,
        avg_soc_utilization=avg_soc_utilization,
        soc_range=soc_range,
        profit_per_mwh=profit_per_mwh,
        max_drawdown=max_drawdown,
        active_days=active_days,
        daily_pnl_std=daily_pnl_std,
    )


def export_simulator_result(
    result: SimulatorResult, output_dir: Path, battery_capacity: float | None = None
) -> None:
    """
    Export SimulatorResult to CSV and JSON files.

    Creates three CSV files and one JSON file:
    - our_trades.csv: Time-series records of our trades
    - participant_summary.csv: Summary statistics for all participants
    - block_records.csv: Block-by-block battery operations for OUR_PARTICIPANT
    - overall_statistics.json: Overall statistics for OUR_PARTICIPANT across entire simulation

    Args:
        result: SimulatorResult containing all simulation data
        output_dir: Directory to write files
        battery_capacity: Battery rated capacity in MWh (for SoC statistics)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export our trades using DictWriter
    our_trades_file = output_dir / "our_trades.csv"
    fieldnames = get_flattened_fieldnames(OurTradeRecord)

    with open(our_trades_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for trade in result.our_trades:
            # Convert Pydantic model to flat dict
            trade_dict = flatten_dict(trade.model_dump(mode="json"))
            writer.writerow(trade_dict)

    # Export participant summaries using DictWriter
    participant_summary_file = output_dir / "participant_summary.csv"
    fieldnames = get_flattened_fieldnames(MarketParticipantSummary)

    with open(participant_summary_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # Write data rows sorted by zone, agent, unit
        for key in sorted(result.participant_summaries.keys()):
            summary = result.participant_summaries[key]
            summary_dict = flatten_dict(summary.model_dump(mode="json"))
            writer.writerow(summary_dict)

    # Export block records using DictWriter
    block_records_file = output_dir / "block_records.csv"
    fieldnames = get_flattened_fieldnames(BlockRecord)

    with open(block_records_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # Write data rows sorted by block_time
        for block_time in sorted(result.block_records.keys()):
            record = result.block_records[block_time]
            record_dict = flatten_dict(record.model_dump(mode="json"))
            writer.writerow(record_dict)

    # Export overall statistics if battery capacity is provided
    if battery_capacity is not None:
        overall_stats = calculate_overall_statistics(result, battery_capacity)
        overall_stats_file = output_dir / "overall_statistics.json"

        # Use Pydantic's built-in JSON serialization
        with open(overall_stats_file, "w", encoding="utf-8") as f:
            f.write(overall_stats.model_dump_json(indent=2))


def load_our_trades(csv_path: Path) -> list[OurTradeRecord]:
    """
    Load our trades from CSV file.

    Args:
        csv_path: Path to our_trades.csv

    Returns:
        List of OurTradeRecord objects
    """
    trades = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Unflatten the row to reconstruct nested structure
            unflattened_row = unflatten_dict(dict(row))
            trade = OurTradeRecord.model_validate(unflattened_row)
            trades.append(trade)

    return trades


def load_block_records(csv_path: Path) -> dict[datetime.datetime, BlockRecord]:
    """
    Load block records from CSV file.

    Args:
        csv_path: Path to block_records.csv

    Returns:
        Dictionary mapping block_time to BlockRecord
    """
    records = {}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Unflatten the row to reconstruct nested structure
            unflattened_row = unflatten_dict(dict(row))
            record = BlockRecord.model_validate(unflattened_row)
            records[record.block_time] = record

    return records


def load_overall_statistics(json_path: Path) -> OverallStatistics:
    """
    Load overall statistics from JSON file.

    Args:
        json_path: Path to overall_statistics.json

    Returns:
        OverallStatistics object
    """
    with open(json_path, "r", encoding="utf-8") as f:
        json_content = f.read()

    return OverallStatistics.model_validate_json(json_content)
