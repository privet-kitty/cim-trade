"""
Simulator module for CIM (Continuous Intraday Market) system.

This module provides simulation functionality for the electricity market.
"""

import datetime
from collections import Counter
from pathlib import Path
from typing import Callable

from cim.constants import DAY_AHEAD_PRICE_PUBLICATION_TIME
from cim.interface import (
    OUR_PARTICIPANT,
    BatteryProperty,
    BlockTradingInfo,
    DurationType,
    HistoricalTradeRecord,
    OrderRecord,
    OrderType,
    Request,
)
from cim.logger import get_logger
from cim.reader import read_marginal_price_file, read_orders_file, read_trades_file
from cim.simulator.electronics import (
    BlockRecord,
    calculate_block_time,
    process_block_delivery,
)
from cim.simulator.event import EventScheduler, EventType
from cim.simulator.orderbook import OrderBookManager, Trade
from cim.simulator.result import SimulatorResult, export_simulator_result

logger = get_logger(__name__)


def _filter_supported_duration_orders(orders: list[OrderRecord]) -> list[OrderRecord]:
    """
    Filter orders to only include those with supported duration types (HOUR only).

    Args:
        orders: List of OrderRecord objects

    Returns:
        List of OrderRecord objects with only HOUR duration
    """
    duration_type_counts = Counter(order.duration_type for order in orders)

    for duration_type, count in duration_type_counts.items():
        if duration_type != DurationType.HOUR:
            logger.info(f"Filtered {count} orders with unsupported duration type: {duration_type}")

    return [order for order in orders if order.duration_type == DurationType.HOUR]


def _filter_orders_by_end_time(
    orders: list[OrderRecord], end_time: datetime.datetime
) -> list[OrderRecord]:
    """
    Filter orders to exclude those with target_time >= end_time to prevent out-of-period trades.

    Args:
        orders: List of OrderRecord objects
        end_time: Simulation end time

    Returns:
        List of OrderRecord objects with target_time < end_time
    """
    filtered_orders = [order for order in orders if order.target_time < end_time]
    filtered_count = len(orders) - len(filtered_orders)

    if filtered_count > 0:
        logger.info(f"Filtered {filtered_count} orders with target_time >= end_time ({end_time})")

    return filtered_orders


def _process_our_trade(
    block_trading_info: dict[datetime.datetime, BlockTradingInfo],
    trade: Trade,
    our_order_type: OrderType,
) -> None:
    """
    Process a trade involving our participant to update block_trading_info.

    Args:
        block_trading_info: Dictionary to update with trading information
        trade: Trade object containing trade details
        our_order_type: Whether we were buying or selling in this trade

    Side Effects:
        Modifies block_trading_info dictionary by adding or updating BlockTradingInfo
        entries for the trade's target time
    """
    buy_order = trade.buy_order
    sell_order = trade.sell_order

    target_time = buy_order.target_time
    assert target_time == sell_order.target_time, (
        f"Trade target times do not match: {target_time} != {sell_order.target_time}"
    )

    # Update block trading information
    assert trade.quantity >= 0, f"Trade quantity must be non-negative: {trade.quantity}"
    if target_time not in block_trading_info:
        block_trading_info[target_time] = BlockTradingInfo()

    current_info = block_trading_info[target_time]
    trade_value = trade.quantity * trade.price

    if our_order_type == OrderType.BUY:
        # We are buying (charging)
        new_info = BlockTradingInfo(
            sell_volume=current_info.sell_volume,
            sell_income=current_info.sell_income,
            buy_volume=current_info.buy_volume + trade.quantity,
            buy_cost=current_info.buy_cost + trade_value,
        )
    else:
        # We are selling (discharging)
        new_info = BlockTradingInfo(
            sell_volume=current_info.sell_volume + trade.quantity,
            sell_income=current_info.sell_income + trade_value,
            buy_volume=current_info.buy_volume,
            buy_cost=current_info.buy_cost,
        )

    block_trading_info[target_time] = new_info

    logger.debug(
        f"Updated trading info for ours: {-trade.quantity if our_order_type == OrderType.BUY else trade.quantity} MWh at {target_time}"
    )


class DataLoader:
    """Handles loading of order and trade data files."""

    def __init__(self, order_directory: Path, trade_directory: Path):
        self.order_directory = order_directory
        self.trade_directory = trade_directory
        self.loaded_orders: dict[datetime.date, list[OrderRecord]] = {}
        self.loaded_trades: dict[datetime.date, list[HistoricalTradeRecord]] = {}

    def load_day_data(
        self, target_date: datetime.date
    ) -> tuple[list[OrderRecord], list[HistoricalTradeRecord]]:
        """Load order and trade data for a specific date if not already loaded."""
        # Check if data is already loaded
        if target_date in self.loaded_orders and target_date in self.loaded_trades:
            return self.loaded_orders[target_date], self.loaded_trades[target_date]

        orders = []
        trades = []

        # Load orders if not already loaded
        if target_date not in self.loaded_orders:
            order_file = self.order_directory / f"orders_{target_date:%Y%m%d}.1"
            if order_file.exists():
                all_orders = read_orders_file(order_file)
                orders = _filter_supported_duration_orders(all_orders)
                self.loaded_orders[target_date] = orders
                logger.info(f"Loaded {len(orders)} orders for {target_date}")
            else:
                logger.info(f"No orders found for {target_date}, skipping")
                self.loaded_orders[target_date] = []
        else:
            orders = self.loaded_orders[target_date]

        # Load trades if not already loaded
        if target_date not in self.loaded_trades:
            trade_file = self.trade_directory / f"trades_{target_date:%Y%m%d}.1"
            if trade_file.exists():
                trades = read_trades_file(trade_file)
                self.loaded_trades[target_date] = trades
                logger.info(f"Loaded {len(trades)} trades for {target_date}")
            else:
                self.loaded_trades[target_date] = []
        else:
            trades = self.loaded_trades[target_date]

        return orders, trades

    def clean_old_data(self, current_date: datetime.date, keep_days: int = 2) -> None:
        """Clean old data to save memory, keeping only recent days."""
        cutoff_date = current_date - datetime.timedelta(days=keep_days)
        dates_to_remove = [date for date in self.loaded_orders.keys() if date < cutoff_date]

        for date in dates_to_remove:
            self.loaded_orders.pop(date, None)
            self.loaded_trades.pop(date, None)
            logger.debug(f"Cleaned data for {date}")


class SimulationRunner:
    """Main simulation runner that orchestrates the simulation."""

    def __init__(
        self,
        battery_property: BatteryProperty,
        init_date: datetime.date,
        end_date: datetime.date,
        time_step_secs: int | None,
        order_directory: Path,
        trade_directory: Path,
        marginal_price_directory: Path,
        is_operator_mode: bool,
        system_delay_seconds: int = 1,
    ):
        self.battery_property = battery_property
        self.init_date = init_date
        self.init_time = datetime.datetime.combine(init_date, datetime.time.min)
        self.end_date = end_date
        self.time_step_secs = time_step_secs
        self.is_operator_mode = is_operator_mode
        self.system_delay_seconds = system_delay_seconds
        self.marginal_price_directory = marginal_price_directory

        self.data_loader = DataLoader(order_directory, trade_directory)
        self.order_book_manager = OrderBookManager(is_operator_mode)
        self.event_scheduler = EventScheduler(time_step_secs)

        # Initialize simulation state
        self.current_time = datetime.datetime.combine(init_date, datetime.time.min)
        self.end_time = datetime.datetime.combine(end_date, datetime.time.min)
        self.last_loaded_date: datetime.date = datetime.date.min  # No data loaded initially

        # Initialize battery SoC
        self.block_soc = 0.5 * battery_property.rated_capacity  # Start with 50% SOC

        # Track current block time
        self.current_block_time = calculate_block_time(self.current_time)

        # Track trading information for each block (updated at trade execution time)
        self.block_trading_info: dict[datetime.datetime, BlockTradingInfo] = {}

        # Track day-ahead marginal prices (published daily at 14:00)
        self.day_ahead_prices: dict[datetime.datetime, float] = {}

        # Track system processing state
        self.system_processing = False

        # Track simulation results
        self.simulation_result = SimulatorResult(
            our_trades=[],
            participant_summaries={},
            block_records={},
            simulation_start=self.init_time,
            simulation_end=self.end_time,
        )

    def _load_day_orders(self, target_date: datetime.date) -> None:
        """Load orders for a specific date and schedule them."""
        if target_date < self.end_date and target_date > self.last_loaded_date:
            orders, _ = self.data_loader.load_day_data(target_date)
            # Filter orders to prevent out-of-period trades
            filtered_orders = _filter_orders_by_end_time(orders, self.end_time)
            self.event_scheduler.schedule_order_events(filtered_orders)
            self.last_loaded_date = target_date

    def _schedule_all_price_publication_events(self) -> None:
        """Schedule all price publication events for the simulation period."""
        current_date = self.init_date
        while current_date < self.end_date:
            publication_time = datetime.datetime.combine(
                current_date, DAY_AHEAD_PRICE_PUBLICATION_TIME
            )
            # Only schedule if publication time is within simulation period
            if self.init_time <= publication_time < self.end_time:
                self.event_scheduler.schedule_price_publication_event(
                    publication_time, current_date
                )
            current_date += datetime.timedelta(days=1)

        logger.info(f"Scheduled price publication events from {self.init_date} to {self.end_date}")

    def _process_price_publication(self, publication_date: datetime.date) -> None:
        """Process day-ahead marginal price publication for a specific date."""
        # Load marginal price data for the publication date
        marginal_price_file = (
            self.marginal_price_directory / f"marginalpdbc_{publication_date:%Y%m%d}.1"
        )
        daily_prices = read_marginal_price_file(marginal_price_file)

        # Update our day_ahead_prices dictionary with new prices
        self.day_ahead_prices.update(daily_prices)
        logger.debug(
            f"Published day-ahead prices for {publication_date}: {len(daily_prices)} prices"
        )

    def initialize(self) -> None:
        """Initialize simulation by loading initial data and scheduling events."""
        logger.info(f"Initializing simulation from {self.init_date} to {self.end_date}")

        # Load initial 2 days of data
        for i in range(2):
            self._load_day_orders(self.init_date + datetime.timedelta(days=i))

        # Schedule time step events if needed
        self.event_scheduler.schedule_time_step_events(self.current_time, self.end_time)

        # Schedule all BLOCK_END events for the entire simulation period
        self._schedule_all_block_end_events()

        # Schedule all PRICE_PUBLICATION events for the entire simulation period
        self._schedule_all_price_publication_events()

        earliest_event_time = self.event_scheduler.earliest_event_time()
        if earliest_event_time and earliest_event_time < self.current_time:
            logger.info(f"Adjusting current time to earliest event time: {earliest_event_time}")
            self.current_time = earliest_event_time

        logger.info("Simulation initialized")

    def _schedule_all_block_end_events(self) -> None:
        """Schedule all BLOCK_END events for the entire simulation period."""
        # Start from init_date 0:00 (first block start)
        start_time = datetime.datetime.combine(self.init_date, datetime.time.min)

        # End at end_date 0:00 (last block that needs to be processed)
        end_time = datetime.datetime.combine(self.end_date, datetime.time.min)

        # Schedule BLOCK_END events every hour from start to end
        current_block_start = start_time
        while current_block_start < end_time:
            # Block end is 1 hour after block start
            block_end_time = current_block_start + datetime.timedelta(hours=1)

            # Schedule the block end event
            self.event_scheduler.schedule_block_end_event(block_end_time, current_block_start)

            # Move to next block
            current_block_start += datetime.timedelta(hours=1)

        logger.info(f"Scheduled BLOCK_END events from {start_time} to {end_time}")

    def run_simulation(self, solve: Callable[[Request], list[OrderRecord]]) -> None:
        """Run the main simulation loop."""
        self.initialize()

        while self.presolve():
            self.call_solve(solve)

        logger.info("Simulation completed.")

    def step_time(self) -> bool:
        """
        Time step phase: Get events, update time, load data, and process events.

        Returns:
            bool: True if solver should be called, False if simulation should end
        """
        while True:
            if self.current_time >= self.end_time:
                # If we reached the end time, we stop the simulation
                logger.info("Reached end time of simulation.")
                return False

            # Get next events
            events = self.event_scheduler.get_next_events(self.current_time)

            if not events:
                return False

            # Update current time to the event time
            event_time = events[0].time
            self.current_time = event_time

            # Check if we need to load new day's data (only when date changes)
            current_date = self.current_time.date()
            self._load_day_orders(current_date + datetime.timedelta(days=1))
            # Clean old data
            self.data_loader.clean_old_data(current_date)

            # Process all events at this time
            should_call_solve = False

            for event in events:
                if event.event_type == EventType.ORDER_ADDED:
                    assert event.order is not None, f"ORDER_ADDED event must have order: {event}"
                    our_order_type: OrderType | None = None
                    if event.order.participant == OUR_PARTICIPANT:
                        our_order_type = event.order.order_type
                    # Use single-order clearing - process new order immediately
                    trades = self.order_book_manager.process_new_order(
                        event.order, self.current_time
                    )

                    # Validate order book integrity after clearing
                    self.order_book_manager.validate_order_book_integrity()

                    # Record trades in simulation result and track for block processing
                    for trade in trades:
                        self.simulation_result.add_trade(trade, self.current_time)

                        if our_order_type is not None:
                            _process_our_trade(self.block_trading_info, trade, our_order_type)

                    if self.time_step_secs is None:
                        should_call_solve = True
                elif event.event_type == EventType.ORDER_EXPIRED:
                    assert event.order is not None, f"ORDER_EXPIRED event must have order: {event}"
                    # Remove the specific expired order
                    self.order_book_manager.remove_order(event.order.id)

                    # Validate order book integrity after removal
                    self.order_book_manager.validate_order_book_integrity()

                    if self.time_step_secs is None:
                        should_call_solve = True
                elif event.event_type == EventType.BLOCK_END:
                    assert event.block_time is not None, (
                        f"BLOCK_END event must have block_time: {event}"
                    )
                    # Process block end - calculate SoC and BlockRecord for the completed block
                    self._process_block_end(event.block_time)
                elif event.event_type == EventType.TIME_STEP:
                    # Always call solve on time step events
                    should_call_solve = True
                elif event.event_type == EventType.SYSTEM_READY:
                    # System is ready to process new orders
                    self.system_processing = False
                elif event.event_type == EventType.PRICE_PUBLICATION:
                    assert event.publication_date is not None, (
                        f"PRICE_PUBLICATION event must have publication_date: {event}"
                    )
                    # Process day-ahead price publication
                    self._process_price_publication(event.publication_date)
            if self.current_time < self.init_time:
                # If we are still before the initial time, we don't call solve
                should_call_solve = False

            if self.system_processing:
                # If system is processing, skip solve to avoid concurrent bidding
                should_call_solve = False

            if should_call_solve:
                return True

    def presolve(self) -> bool:
        """Preprocess the current state before calling solve."""
        while self.step_time():
            return True
        return False

    def call_solve(self, solve: Callable[[Request], list[OrderRecord]]) -> None:
        """Call the solve function with current state."""
        # Calculate block time and update current block time if needed
        block_time = calculate_block_time(self.current_time)
        if block_time != self.current_block_time:
            # New block started
            self.current_block_time = block_time

        request = Request(
            time=self.current_time,
            block_time=self.current_block_time,
            block_soc=self.block_soc,
            block_trading_info=self.block_trading_info,
            order_book=self.order_book_manager.order_book,
            order_book_buy=self.order_book_manager.order_book_buy,
            order_book_sell=self.order_book_manager.order_book_sell,
            battery_property=self.battery_property,
            day_ahead_prices=self.day_ahead_prices,
        )

        n_orders = len(request.order_book)
        logger.debug(f"Call solve at {self.current_time} with {n_orders} orders")
        try:
            result = solve(request)
        except Exception as e:
            logger.error(f"Error calling solve function at {self.current_time}: {e}")
            raise e

        if result:
            logger.debug(f"Solve returned {len(result)} orders at {self.current_time}")

        # If solver returned any orders, mark system as processing and schedule ready event
        if result:
            self.system_processing = True
            ready_time = self.current_time + datetime.timedelta(seconds=self.system_delay_seconds)
            self.event_scheduler.schedule_system_ready_event(ready_time)

        # Schedule solve results as delayed order events
        delayed_time = self.current_time + datetime.timedelta(seconds=self.system_delay_seconds)
        # Filter orders to prevent out-of-period trades
        filtered_result = _filter_orders_by_end_time(result, self.end_time)
        self.event_scheduler.schedule_order_events(
            filtered_result, override_submission_time=delayed_time
        )

    def _process_block_end(self, completed_block_time: datetime.datetime) -> None:
        """Process the end of a completed block - update SoC and calculate BlockRecord."""

        # Store initial SoC (before delivery)
        initial_soc = self.block_soc

        # Get required delivery from block_trading_info
        block_info = self.block_trading_info.get(completed_block_time, BlockTradingInfo())
        required_delivery = block_info.trading_volume

        # Process delivery using electronics module
        self.block_soc, actual_delivery, imbalance_volume, imbalance_cost = process_block_delivery(
            self.block_soc, required_delivery, self.battery_property
        )

        # Create BlockRecord for the completed block (always create, even for zero trades)

        self.simulation_result.block_records[completed_block_time] = BlockRecord(
            block_time=completed_block_time,
            initial_soc=initial_soc,
            end_soc=self.block_soc,  # SoC after delivery
            sell_volume=block_info.sell_volume,
            sell_income=block_info.sell_income,
            buy_volume=block_info.buy_volume,
            buy_cost=block_info.buy_cost,
            trading_volume=block_info.trading_volume,
            trading_income=block_info.trading_income,
            imbalance_volume=imbalance_volume,
            imbalance_cost=imbalance_cost,
        )


if __name__ == "__main__":
    import time

    battery_property = BatteryProperty(
        rated_power=1.0,  # 1 MW
        rated_capacity=1.0,  # 1 MWh
        charging_loss_rate=0.05,  # 5% loss
        discharging_loss_rate=0.05,  # 5% loss
    )

    try:
        runner = SimulationRunner(
            battery_property=battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=Path("data/omie/orders"),
            trade_directory=Path("data/omie/trades"),
            marginal_price_directory=Path("data/omie/marginalpdbc"),
            is_operator_mode=False,
            system_delay_seconds=1,
        )
        start_time = time.time()
        runner.run_simulation(lambda _: [])
        logger.info("Simulation completed successfully!")
        logger.info(f"Total simulation time: {time.time() - start_time:.2f} seconds")
        result = runner.simulation_result
        output_dir = Path(f"simulation_results/results_{datetime.datetime.now():%Y%m%d_%H%M%S}")
        output_dir.mkdir(parents=True, exist_ok=True)
        export_simulator_result(result, output_dir, battery_property.rated_capacity)
    except Exception as e:
        logger.exception(f"Simulation failed: {e}")
        raise
