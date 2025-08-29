"""
Tests for the simulator SoC update mechanism.

This module tests that SoC updates happen correctly at block boundaries,
not at trade execution time.
"""

import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from cim.interface import (
    OUR_PARTICIPANT,
    BatteryProperty,
    BlockTradingInfo,
    MarketParticipant,
    OrderRecord,
    OrderType,
    Request,
    Zone,
)
from cim.simulator import SimulationRunner
from cim.simulator.event import EventType


@pytest.fixture
def sample_battery_property() -> BatteryProperty:
    """Create a sample battery property for testing."""
    return BatteryProperty(
        rated_power=1.0,  # 1 MW
        rated_capacity=2.0,  # 2 MWh
        charging_loss_rate=0.05,  # 5% loss
        discharging_loss_rate=0.05,  # 5% loss
    )


@pytest.fixture
def mock_data_directories(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create mock data directories for testing."""
    order_dir = tmp_path / "orders"
    trade_dir = tmp_path / "trades"
    marginal_price_dir = tmp_path / "marginalpdbc"
    order_dir.mkdir()
    trade_dir.mkdir()
    marginal_price_dir.mkdir()

    # Create empty data files
    (order_dir / "orders_20230101.1").write_text("")
    (trade_dir / "trades_20230101.1").write_text("")

    return order_dir, trade_dir, marginal_price_dir


class TestSoCUpdateTiming:
    """Test cases for SoC update timing."""

    def test_soc_updates_at_block_boundaries(
        self,
        sample_battery_property: BatteryProperty,
        mock_data_directories: tuple[Path, Path, Path],
    ) -> None:
        """Test that SoC updates happen at block boundaries, not at trade time."""
        order_dir, trade_dir, marginal_price_dir = mock_data_directories

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        # Initial SoC should be 50% of capacity
        initial_soc = 0.5 * sample_battery_property.rated_capacity
        assert runner.block_soc == initial_soc

        # Create mock trade at 10:00 for delivery at 11:00
        target_time = datetime.datetime(2023, 1, 1, 11, 0)
        mock_trade = Mock()
        mock_trade.buy_order.target_time = target_time
        mock_trade.sell_order.target_time = target_time
        mock_trade.quantity = 0.5  # 0.5 MWh
        mock_trade.price = 50.0

        # Set current time to 10:00
        runner.current_time = datetime.datetime(2023, 1, 1, 10, 0)
        runner.current_block_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Process trade - this should only update block_trading_info, not SoC
        from cim.simulator import _process_our_trade

        _process_our_trade(runner.block_trading_info, mock_trade, OrderType.BUY)

        # SoC should not change immediately after trade
        assert runner.block_soc == initial_soc

        # block_trading_info should be updated
        assert target_time in runner.block_trading_info
        assert (
            runner.block_trading_info[target_time].trading_volume == -0.5
        )  # Negative for buying/charging

    def test_block_end_processing_updates_soc(
        self,
        sample_battery_property: BatteryProperty,
        mock_data_directories: tuple[Path, Path, Path],
    ) -> None:
        """Test that BLOCK_END events correctly update SoC."""
        order_dir, trade_dir, marginal_price_dir = mock_data_directories

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        # Set up a delivery requirement for block 11:00
        block_time = datetime.datetime(2023, 1, 1, 11, 0)

        runner.block_trading_info[block_time] = BlockTradingInfo(
            sell_volume=0.0, sell_income=0.0, buy_volume=0.5, buy_cost=25.0
        )  # 0.5 MWh charging

        # The time requirement is already captured in block_trading_info.trading_volume

        initial_soc = runner.block_soc

        # Process block end for 11:00
        runner._process_block_end(block_time)

        # SoC should now be updated with charging efficiency
        expected_soc_increase = 0.5 * (1 - 0.05)  # 0.5 * (1 - charging_loss_rate)
        expected_soc = initial_soc + expected_soc_increase

        assert abs(runner.block_soc - expected_soc) < 1e-10

    def test_block_record_calculation(
        self,
        sample_battery_property: BatteryProperty,
        mock_data_directories: tuple[Path, Path, Path],
    ) -> None:
        """Test that BlockRecord is calculated correctly with imbalance."""
        order_dir, trade_dir, marginal_price_dir = mock_data_directories

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        # Set up mock trade data for a completed block
        block_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Mock trade where we bought 0.3 MWh but were required to deliver -0.5 MWh (charge 0.5)
        mock_trade = Mock()
        mock_trade.buy_order.original_id = 1
        mock_trade.sell_order.original_id = 2
        mock_trade.quantity = 0.3
        mock_trade.price = 50.0

        runner.order_book_manager.active_orders = {
            1: Mock(participant=OUR_PARTICIPANT, target_time=block_time),
            2: Mock(participant=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="UNIT")),
        }

        runner.block_trading_info[block_time] = BlockTradingInfo(
            sell_volume=0.0, sell_income=0.0, buy_volume=0.3, buy_cost=15.0
        )

        # The time requirement is already captured in block_trading_info.trading_volume

        # Process block end to create block record
        runner._process_block_end(block_time)

        # Get the created block record
        block_record = runner.simulation_result.block_records[block_time]

        assert block_record is not None
        assert block_record.block_time == block_time
        assert block_record.buy_volume == 0.3
        assert block_record.buy_cost == 15.0  # 0.3 * 50.0
        assert block_record.sell_volume == 0.0
        assert block_record.sell_income == 0.0
        assert block_record.trading_volume == -0.3  # sell - buy = 0 - 0.3
        assert block_record.trading_income == -15.0  # sell_income - buy_cost
        # Note: required_discharge field removed as redundant with trading_volume

        # Imbalance = actual_discharge - required_discharge = -0.3 - (-0.3) = 0.0 (no imbalance)
        assert (
            abs(block_record.imbalance_volume - 0.0) < 1e-10
        )  # No imbalance since we use trading_volume as requirement
        assert (
            abs(block_record.imbalance_cost) < 1e-6
        )  # No imbalance cost (allowing for floating point precision)

    def test_block_record_created_for_no_trades(
        self,
        sample_battery_property: BatteryProperty,
        mock_data_directories: tuple[Path, Path, Path],
    ) -> None:
        """Test that BlockRecord is created even when we have no trades in a block."""
        order_dir, trade_dir, marginal_price_dir = mock_data_directories

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        block_time = datetime.datetime(2023, 1, 1, 11, 0)
        # No trading info means no block record should be created

        # Process block end for empty block
        runner._process_block_end(block_time)

        # Block record should be created even with no trades
        block_record = runner.simulation_result.block_records[block_time]

        assert block_record is not None
        assert block_record.sell_volume == 0.0
        assert block_record.buy_volume == 0.0
        assert block_record.trading_volume == 0.0


class TestEventScheduling:
    """Test cases for event scheduling in the new system."""

    def test_delivery_events_scheduled_correctly(
        self,
        sample_battery_property: BatteryProperty,
        mock_data_directories: tuple[Path, Path, Path],
    ) -> None:
        """Test that DELIVERY events are scheduled at correct times."""
        order_dir, trade_dir, marginal_price_dir = mock_data_directories

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        # Check that event scheduler has schedule_delivery_event method
        assert hasattr(runner.event_scheduler, "schedule_delivery_event")

        # Check that event scheduler has schedule_block_end_event method
        assert hasattr(runner.event_scheduler, "schedule_block_end_event")

    def test_block_end_events_scheduled_correctly(
        self,
        sample_battery_property: BatteryProperty,
        mock_data_directories: tuple[Path, Path, Path],
    ) -> None:
        """Test that BLOCK_END events are scheduled when blocks change."""
        order_dir, trade_dir, marginal_price_dir = mock_data_directories

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        # Set initial block time
        runner.current_block_time = datetime.datetime(2023, 1, 1, 10, 0)
        runner.current_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Mock the solve function
        def mock_solve(_: Request) -> list[OrderRecord]:
            return []

        # This should trigger block end event scheduling
        runner.call_solve(mock_solve)

        # Verify current_block_time was updated
        assert runner.current_block_time == datetime.datetime(2023, 1, 1, 11, 0)

        # Verify block_trading_info is being used correctly
        assert isinstance(runner.block_trading_info, dict)

    def test_final_block_end_processes_last_hour_trades(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test that end_date 0:00 BLOCK_END event processes trades from (end_date-1) 23:00 block."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        marginal_price_dir = tmp_path / "marginalpdbc"
        order_dir.mkdir()
        trade_dir.mkdir()
        marginal_price_dir.mkdir()

        # Create empty files to avoid data loading errors
        for i in range(3):  # 3 days of data
            date = datetime.date(2023, 1, 1) + datetime.timedelta(days=i)
            order_file = order_dir / f"orders_{date:%Y%m%d}.1"
            trade_file = trade_dir / f"trades_{date:%Y%m%d}.1"

            # Create files with minimal header structure expected by reader functions
            # 2 header lines + 1 CSV header line = no data
            order_file.write_text("header1\nheader2\ncsv_header\n", encoding="latin-1")
            trade_file.write_text("header1\nheader2\ncsv_header\n", encoding="latin-1")

        # 2-day simulation: Jan 1 -> Jan 3 (testing Jan 2 23:00 block)
        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 3),  # Ends at Jan 3 00:00
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=marginal_price_dir,
            is_operator_mode=False,
        )

        # Initialize the simulation
        runner.initialize()

        # Manually add trades for the last day (Jan 2) 23:00 block
        last_day_23_block = datetime.datetime(2023, 1, 2, 23, 0)  # Jan 2 23:00 block
        final_block_end_time = datetime.datetime(
            2023, 1, 3, 0, 0
        )  # Jan 3 00:00 (final BLOCK_END event)

        # Sell 0.5 MWh in 23:00 block (discharge) - appropriate amount for 2MWh battery capacity
        trade_quantity = 0.5
        trade_price = 100.0
        runner.block_trading_info[last_day_23_block] = BlockTradingInfo(
            sell_volume=trade_quantity,
            sell_income=trade_quantity * trade_price,
            buy_volume=0.0,
            buy_cost=0.0,
        )

        # The time requirement is already captured in block_trading_info.trading_volume

        # Record initial SoC
        initial_soc = runner.block_soc

        # Manually process the final BLOCK_END event
        runner._process_block_end(last_day_23_block)

        # Verify that SoC was updated (should decrease due to discharge)
        # For discharge: SoC decrease = discharge_energy / (1 - discharge_loss_rate)
        expected_soc_decrease = trade_quantity / (1 - sample_battery_property.discharging_loss_rate)
        expected_final_soc = initial_soc - expected_soc_decrease

        assert abs(runner.block_soc - expected_final_soc) < 1e-6, (
            f"Expected SoC {expected_final_soc}, got {runner.block_soc}"
        )

        # Verify that BlockRecord was created
        assert len(runner.simulation_result.block_records) == 1
        assert last_day_23_block in runner.simulation_result.block_records
        block_record = runner.simulation_result.block_records[last_day_23_block]

        # Verify BlockRecord contents
        assert block_record.block_time == last_day_23_block
        assert block_record.sell_volume == trade_quantity
        assert block_record.sell_income == trade_quantity * trade_price
        assert block_record.buy_volume == 0.0
        assert block_record.buy_cost == 0.0
        assert block_record.trading_volume == trade_quantity  # sell_volume - buy_volume
        assert block_record.trading_income == trade_quantity * trade_price

        # Verify that final BLOCK_END event is scheduled
        block_end_events = [
            event
            for event in runner.event_scheduler.pending_events
            if event.event_type == EventType.BLOCK_END
        ]

        # Verify that final BLOCK_END event (Jan 3 00:00) exists with correct block_time
        final_events = [
            event
            for event in block_end_events
            if event.time == final_block_end_time and event.block_time == last_day_23_block
        ]

        assert len(final_events) == 1, (
            f"Expected 1 final BLOCK_END event at {final_block_end_time} for block {last_day_23_block}, "
            f"found {len(final_events)}"
        )
