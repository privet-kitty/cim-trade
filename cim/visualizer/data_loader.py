"""
Data loading utilities for visualization.

This module provides functions to load and parse simulation result CSV files
and reconstruct the original data structures.
"""

import datetime
from pathlib import Path

import pandas as pd

from cim.simulator.electronics import BlockRecord
from cim.simulator.result import (
    OurTradeRecord,
    OverallStatistics,
    load_block_records,
    load_our_trades,
    load_overall_statistics,
)


def load_simulation_data(
    result_dir: Path,
) -> tuple[list[OurTradeRecord], dict[datetime.datetime, BlockRecord], OverallStatistics | None]:
    """
    Load all simulation data from result directory.

    Args:
        result_dir: Path to result directory containing CSV files

    Returns:
        Tuple of (our_trades, block_records, overall_statistics)
        overall_statistics may be None if the file doesn't exist
    """
    our_trades_path = result_dir / "our_trades.csv"
    block_records_path = result_dir / "block_records.csv"
    overall_stats_path = result_dir / "overall_statistics.json"

    if not our_trades_path.exists():
        raise FileNotFoundError(f"our_trades.csv not found in {result_dir}")
    if not block_records_path.exists():
        raise FileNotFoundError(f"block_records.csv not found in {result_dir}")

    our_trades = load_our_trades(our_trades_path)
    block_records = load_block_records(block_records_path)

    # Load overall statistics if available
    overall_statistics = None
    if overall_stats_path.exists():
        try:
            overall_statistics = load_overall_statistics(overall_stats_path)
        except Exception:
            # Ignore errors loading overall statistics for backward compatibility
            pass

    return our_trades, block_records, overall_statistics


def get_date_range(
    block_records: dict[datetime.datetime, BlockRecord],
) -> tuple[datetime.date, datetime.date]:
    """
    Get the date range from block records.

    Args:
        block_records: Dictionary of block records

    Returns:
        Tuple of (start_date, end_date)
    """
    if not block_records:
        raise ValueError("No block records available")

    times = list(block_records.keys())
    start_date = min(times).date()
    end_date = max(times).date()

    return start_date, end_date


def filter_data_by_date(
    our_trades: list[OurTradeRecord],
    block_records: dict[datetime.datetime, BlockRecord],
    target_date: datetime.date,
) -> tuple[list[OurTradeRecord], dict[datetime.datetime, BlockRecord]]:
    """
    Filter data for a specific date.

    Args:
        our_trades: List of all trades
        block_records: Dictionary of all block records
        target_date: Target date to filter

    Returns:
        Filtered data for the target date
    """
    # Filter trades for the target date
    filtered_trades = [trade for trade in our_trades if trade.target_time.date() == target_date]

    # Filter block records for the target date
    filtered_records = {
        block_time: record
        for block_time, record in block_records.items()
        if block_time.date() == target_date
    }

    return filtered_trades, filtered_records


def calculate_daily_profits(block_records: dict[datetime.datetime, BlockRecord]) -> pd.DataFrame:
    """
    Calculate daily profits including imbalance costs.

    Args:
        block_records: Dictionary of block records

    Returns:
        DataFrame with daily profit data
    """
    if not block_records:
        return pd.DataFrame()

    # Convert to DataFrame for easier aggregation
    data = []
    for record in block_records.values():
        data.append(
            {
                "date": record.block_time.date(),
                "trading_income": record.trading_income,
                "imbalance_cost": record.imbalance_cost,
                "total_profit": record.trading_income - record.imbalance_cost,
            }
        )

    df = pd.DataFrame(data)

    # Group by date and sum
    daily_profits = (
        df.groupby("date")
        .agg({"trading_income": "sum", "imbalance_cost": "sum", "total_profit": "sum"})
        .reset_index()
    )

    return daily_profits
