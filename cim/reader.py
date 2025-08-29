"""
Reader module for CIM (Continuous Intraday Market) data files.

This module provides functions to read historical order and trade data of OMIE.
"""

import csv
import datetime
import os
import re
from pathlib import Path
from typing import TypeVar

from cim.interface import (
    DurationType,
    ExecutionCondition,
    HistoricalTradeRecord,
    MarketHistory,
    MarketParticipant,
    OrderRecord,
    OrderType,
    ValidityCondition,
    Zone,
)
from cim.logger import get_logger

logger = get_logger(__name__)


def _parse_datetime(datetime_str: str) -> datetime.datetime:
    """
    Parse date and optional time strings into a datetime object.

    Args:
        datetime_str: Date and optional time string in format 'dd/mm/yyyy HH:MM:SS'

    Returns:
        A datetime object
    """
    return datetime.datetime.strptime(datetime_str, "%d/%m/%Y %H:%M:%S")


def _parse_datetime_with_dst(datetime_str: str) -> datetime.datetime:
    """
    Parse datetime string that may contain DST suffixes (A/B).

    Args:
        datetime_str: String in format 'YYYYmmdd HH:MM' or 'YYYYmmdd HH:MMA/B'

    Returns:
        datetime.datetime object with DST suffix removed
    """
    # Remove any DST suffix (A or B) from the end
    clean_datetime_str = datetime_str.strip()
    if clean_datetime_str.endswith(("A", "B")):
        clean_datetime_str = clean_datetime_str[:-1]

    return datetime.datetime.strptime(clean_datetime_str, "%Y%m%d %H:%M")


def _parse_target_time_and_duration(
    contract_str: str,
) -> tuple[datetime.datetime, DurationType] | None:
    """
    Parse contract string to extract start time and duration.

    Handles daylight saving time transitions where same time appears twice (e.g., 2:00A, 2:00B).
    For DST end transitions:
    - 1:00-2:00A -> 1:00 (1 hour block)
    - 2:00A-2:00B -> None (ignore this contract)
    - 2:00B-3:00 -> 2:00 (1 hour block)

    Args:
        contract_str: String in format 'YYYYmmdd HH:MM-YYYYmmdd HH:MM' or with A/B suffixes

    Returns:
        Tuple containing start datetime and duration type, or None if contract should be ignored
    """
    start_str, end_str = contract_str.split("-")

    start_str = start_str.strip()
    end_str = end_str.strip()

    # Check if this is a DST transition contract (A-B for the same time)
    if start_str.endswith("A") and end_str.endswith("B"):
        # Extract the time parts without A/B suffixes
        start_time_part = start_str[:-1]
        end_time_part = end_str[:-1]

        # If both times are the same (e.g., "2:00A-2:00B"), ignore this contract
        if start_time_part == end_time_part:
            return None

    # Parse the datetime strings (removing any A/B suffixes)
    start_time = _parse_datetime_with_dst(start_str)
    end_time = _parse_datetime_with_dst(end_str)

    duration = end_time - start_time

    if duration == datetime.timedelta(hours=1):
        return start_time, DurationType.HOUR
    elif duration == datetime.timedelta(minutes=15):
        return start_time, DurationType.QUARTER_HOUR
    elif duration == datetime.timedelta(hours=2):
        # Handle 2-hour contracts as 1-hour contracts (daylight saving time adjustment)
        return start_time, DurationType.HOUR
    else:
        raise ValueError(f"Unsupported contract duration: {duration}")


def _parse_float(value_str: str) -> float | None:
    """
    Parse a float value with comma as decimal separator.

    Args:
        value_str: String representation of a number with comma as decimal separator

    Returns:
        Float value or None if the input is empty
    """
    if not value_str:
        return None
    return float(value_str.replace(".", "").replace(",", "."))


T = TypeVar("T")


def ensure_not_none(value: T | None) -> T:
    """
    Ensure that the value is not None.
    """
    if value is None:
        raise ValueError("Value cannot be None")
    return value


def read_orders_file(file_path: Path) -> list[OrderRecord]:
    """
    Read an orders file and return a list of OrderRecord objects.

    Args:
        file_path: Path to the orders file

    Returns:
        List of OrderRecord objects
    """
    orders: list[OrderRecord] = []

    with open(file_path, "r", encoding="latin-1") as file:
        # Skip the first two header lines
        next(file)
        next(file)

        reader = csv.reader(file, delimiter=";")

        # Skip the header row
        next(reader)

        for row in reader:
            # Check if the row is empty or just contains empty cells
            if not row or all(cell == "" for cell in row):
                continue

            contract_str = row[1]
            zone_str = row[2]
            agent = row[3]
            unit = row[4]
            price_str = row[5]
            quantity_str = row[6]
            order_type_str = row[7]
            execution_condition_str = row[8]
            validity_condition_str = row[9]
            reduced_quantity_str = row[10]
            peak_price_delta_str = row[11]
            submission_time_str = row[12]

            parsed_result = _parse_target_time_and_duration(contract_str)
            if parsed_result is None:
                # Skip DST A-B contracts for the same time
                continue

            target_time, duration_type = parsed_result
            submission_time = _parse_datetime(submission_time_str)

            participant = MarketParticipant(zone=Zone(zone_str), agent=agent, unit=unit)

            order = OrderRecord(
                target_time=target_time,
                duration_type=duration_type,
                participant=participant,
                price=ensure_not_none(_parse_float(price_str)),
                quantity=ensure_not_none(_parse_float(quantity_str)),
                order_type=OrderType(order_type_str),
                execution_condition=ExecutionCondition(execution_condition_str),
                validity_condition=ValidityCondition(validity_condition_str),
                reduced_quantity=_parse_float(reduced_quantity_str),
                peak_price_delta=_parse_float(peak_price_delta_str),
                submission_time=submission_time,
            )

            orders.append(order)

    return orders


def read_trades_file(file_path: Path) -> list[HistoricalTradeRecord]:
    """
    Read a trades file and return a list of HistoricalTradeRecord objects.

    Args:
        file_path: Path to the trades file

    Returns:
        List of HistoricalTradeRecord objects
    """
    trades: list[HistoricalTradeRecord] = []

    with open(file_path, "r", encoding="latin-1") as file:
        # Skip the first two header lines
        next(file)
        next(file)

        reader = csv.reader(file, delimiter=";")

        # Skip the header row
        next(reader)

        for row in reader:
            # Check if the row is empty or just contains empty cells
            if not row or all(cell == "" for cell in row):
                continue

            contract_str = row[1]
            buyer_agent = row[2]
            buyer_unit = row[3]
            buyer_zone_str = row[4]
            seller_agent = row[5]
            seller_unit = row[6]
            seller_zone_str = row[7]
            price_str = row[8]
            quantity_str = row[9]
            matching_time_str = row[10]

            parsed_result = _parse_target_time_and_duration(contract_str)
            if parsed_result is None:
                # Skip DST A-B contracts for the same time
                continue

            target_time, duration_type = parsed_result

            # Check if buyer information is all empty
            buyer = None
            if buyer_agent or buyer_unit or buyer_zone_str:
                buyer = MarketParticipant(
                    zone=Zone(buyer_zone_str), agent=buyer_agent, unit=buyer_unit
                )

            seller = None
            if seller_agent or seller_unit or seller_zone_str:
                seller = MarketParticipant(
                    zone=Zone(seller_zone_str), agent=seller_agent, unit=seller_unit
                )

            assert buyer or seller, "At least one of buyer or seller must be present"

            try:
                matching_time = _parse_datetime(matching_time_str)
            except ValueError:
                logger.info(f"Invalid matching time format: {matching_time_str}, {row}")
                continue

            try:
                trade = HistoricalTradeRecord(
                    target_time=target_time,
                    duration_type=duration_type,
                    buyer=buyer,
                    seller=seller,
                    price=ensure_not_none(_parse_float(price_str)),
                    quantity=ensure_not_none(_parse_float(quantity_str)),
                    matching_time=matching_time,
                )
            except ValueError as e:
                logger.error(f"Error parsing trade record: {row}")
                raise e
            trades.append(trade)

    return trades


def read_market_history(orders_directory: Path, trades_directory: Path) -> MarketHistory:
    """
    Read market history by recursively searching for order and trade files in the provided directories.

    Files must match the pattern 'orders_YYYYMMDD.1' or 'trades_YYYYMMDD.1'.

    Args:
        orders_directory: Directory containing order files
        trades_directory: Directory containing trade files

    Returns:
        MarketHistory object containing all order and trade records
    """
    orders: list[OrderRecord] = []
    trades: list[HistoricalTradeRecord] = []

    orders_pattern = re.compile(r"^orders_\d{8}\.1$")
    trades_pattern = re.compile(r"^trades_\d{8}\.1$")

    for root, _, files in os.walk(orders_directory):
        root_path = Path(root)
        for filename in files:
            if orders_pattern.match(filename):
                file_path = root_path / filename
                file_orders = read_orders_file(file_path)
                orders.extend(file_orders)

    for root, _, files in os.walk(trades_directory):
        root_path = Path(root)
        for filename in files:
            if trades_pattern.match(filename):
                file_path = root_path / filename
                file_trades = read_trades_file(file_path)
                trades.extend(file_trades)

    return MarketHistory(orders=orders, trades=trades)


def read_marginal_price_file(file_path: Path) -> dict[datetime.datetime, float]:
    """
    Read day-ahead marginal price data from a single file.

    File format: year;month;day;hour;portugal_price;spain_price;
    Example: 2023;01;02;6;63.22;63.22;

    Args:
        file_path: Path to marginal price file

    Returns:
        Dictionary mapping datetime to Portugal price (EUR/MWh)
        Uses Portugal prices as specified in requirements
    """
    marginal_prices = {}

    with open(file_path, "r", encoding="latin-1") as f:
        reader = csv.reader(f, delimiter=";")
        for row in reader:
            # Skip header and empty rows
            if not row or len(row) < 6 or row[0] in ["MARGINALPDBC", "*"]:
                continue

            year = int(row[0])
            month = int(row[1])
            day = int(row[2])
            hour = int(row[3])  # 1-24 format
            portugal_price = float(row[4])

            # Convert hour from 1-24 to 0-23 format
            if hour == 24:
                # Hour 24 becomes hour 0 of next day
                delivery_time = datetime.datetime(year, month, day, 0, 0) + datetime.timedelta(
                    days=1
                )
            else:
                delivery_time = datetime.datetime(year, month, day, hour, 0)

            marginal_prices[delivery_time] = portugal_price

    return marginal_prices


if __name__ == "__main__":
    import pickle

    orders_dir = Path("data/omie/orders")
    trades_dir = Path("data/omie/trades")
    market_history = read_market_history(orders_dir, trades_dir)
    logger.info(f"Number of total orders: {len(market_history.orders)}")
    logger.info(f"Number of total trades: {len(market_history.trades)}")

    with open("market_history_dump.pkl", "wb") as f:
        pickle.dump(market_history, f)
