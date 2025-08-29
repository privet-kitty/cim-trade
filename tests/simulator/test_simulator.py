import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from cim.interface import (
    BatteryProperty,
    BlockTradingInfo,
    DurationType,
    ExecutionCondition,
    MarketParticipant,
    OrderOnBook,
    OrderRecord,
    OrderType,
    Request,
    ValidityCondition,
    Zone,
)
from cim.simulator import DataLoader, SimulationRunner
from cim.simulator.event import EventType, SimulationEvent
from cim.simulator.orderbook import OrderBookManager, Trade


@pytest.fixture
def sample_battery_property() -> BatteryProperty:
    """Create a sample battery property for testing."""
    return BatteryProperty(
        rated_power=10.0,
        rated_capacity=40.0,
        charging_loss_rate=0.05,
        discharging_loss_rate=0.03,
    )


@pytest.fixture
def sample_market_participant() -> MarketParticipant:
    """Create a sample market participant for testing."""
    return MarketParticipant(zone=Zone.SPAIN, agent="TEST_AGENT", unit="TEST_UNIT")


@pytest.fixture
def sample_orders(sample_market_participant: MarketParticipant) -> list[OrderRecord]:
    """Create sample orders for testing."""
    return [
        OrderRecord(
            id=1,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=50.0,
            quantity=100.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        ),
        OrderRecord(
            id=2,
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=45.0,
            quantity=75.0,
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 30),
        ),
        OrderRecord(
            id=3,
            target_time=datetime.datetime(2023, 1, 1, 12, 0),
            duration_type=DurationType.QUARTER_HOUR,
            participant=sample_market_participant,
            price=55.0,
            quantity=50.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.IOC,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 10, 0),
        ),
    ]


@pytest.fixture
def iceberg_order(sample_market_participant: MarketParticipant) -> OrderRecord:
    """Create an iceberg order for testing."""
    return OrderRecord(
        id=4,
        target_time=datetime.datetime(2023, 1, 1, 13, 0),
        duration_type=DurationType.HOUR,
        participant=sample_market_participant,
        price=60.0,
        quantity=200.0,
        order_type=OrderType.BUY,
        execution_condition=ExecutionCondition.ICEBERG,
        validity_condition=ValidityCondition.GTD,
        reduced_quantity=50.0,
        peak_price_delta=1.0,
        submission_time=datetime.datetime(2023, 1, 1, 11, 0),
    )


class TestDataLoader:
    """Test cases for DataLoader."""

    def test_initialization(self, tmp_path: Path) -> None:
        """Test DataLoader initialization."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        loader = DataLoader(order_dir, trade_dir)
        assert loader.order_directory == order_dir
        assert loader.trade_directory == trade_dir
        assert len(loader.loaded_orders) == 0
        assert len(loader.loaded_trades) == 0

    @patch("cim.simulator.read_orders_file")
    @patch("cim.simulator.read_trades_file")
    def test_load_day_data_success(
        self,
        mock_read_trades: Mock,
        mock_read_orders: Mock,
        tmp_path: Path,
        sample_orders: list[OrderRecord],
    ) -> None:
        """Test successful loading of day data."""
        # Setup mock return values
        mock_read_orders.return_value = sample_orders
        mock_read_trades.return_value = []

        # Create test files
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        order_file = order_dir / "orders_20230101.1"
        trade_file = trade_dir / "trades_20230101.1"
        order_file.touch()
        trade_file.touch()

        loader = DataLoader(order_dir, trade_dir)
        orders, trades = loader.load_day_data(datetime.date(2023, 1, 1))

        # Only HOUR orders should be returned (first 2 orders)
        expected_orders = [
            order for order in sample_orders if order.duration_type == DurationType.HOUR
        ]
        assert orders == expected_orders
        assert trades == []
        assert datetime.date(2023, 1, 1) in loader.loaded_orders
        assert datetime.date(2023, 1, 1) in loader.loaded_trades

        mock_read_orders.assert_called_once_with(order_file)
        mock_read_trades.assert_called_once_with(trade_file)

    def test_load_day_data_missing_files(self, tmp_path: Path) -> None:
        """Test loading day data with missing files."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        loader = DataLoader(order_dir, trade_dir)
        orders, trades = loader.load_day_data(datetime.date(2023, 1, 1))

        assert orders == []
        assert trades == []

    def test_clean_old_data(self, tmp_path: Path, sample_orders: list[OrderRecord]) -> None:
        """Test cleaning old data."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        loader = DataLoader(order_dir, trade_dir)

        # Add some data for different dates
        old_date = datetime.date(2023, 1, 1)
        recent_date = datetime.date(2023, 1, 5)

        loader.loaded_orders[old_date] = sample_orders
        loader.loaded_orders[recent_date] = sample_orders
        loader.loaded_trades[old_date] = []
        loader.loaded_trades[recent_date] = []

        # Clean old data (keep 2 days)
        loader.clean_old_data(datetime.date(2023, 1, 5), keep_days=2)

        # Old date should be removed, recent date should remain
        assert old_date not in loader.loaded_orders
        assert recent_date in loader.loaded_orders
        assert old_date not in loader.loaded_trades
        assert recent_date in loader.loaded_trades

    @patch("cim.simulator.read_orders_file")
    @patch("cim.simulator.read_trades_file")
    def test_load_day_data_no_duplicate_loading(
        self,
        mock_read_trades: Mock,
        mock_read_orders: Mock,
        tmp_path: Path,
        sample_orders: list[OrderRecord],
    ) -> None:
        """Test that load_day_data doesn't reload already loaded data."""
        # Setup mock return values
        mock_read_orders.return_value = sample_orders
        mock_read_trades.return_value = []

        # Create test files
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        order_file = order_dir / "orders_20230101.1"
        trade_file = trade_dir / "trades_20230101.1"
        order_file.touch()
        trade_file.touch()

        loader = DataLoader(order_dir, trade_dir)
        target_date = datetime.date(2023, 1, 1)

        # First call should load data
        orders1, trades1 = loader.load_day_data(target_date)
        assert mock_read_orders.call_count == 1
        assert mock_read_trades.call_count == 1

        # Second call should not reload data
        orders2, trades2 = loader.load_day_data(target_date)
        assert mock_read_orders.call_count == 1  # Should not increase
        assert mock_read_trades.call_count == 1  # Should not increase

        # Results should be the same - only HOUR orders
        expected_orders = [
            order for order in sample_orders if order.duration_type == DurationType.HOUR
        ]
        assert orders1 == orders2 == expected_orders
        assert trades1 == trades2 == []


class TestSimulationRunner:
    """Test cases for SimulationRunner."""

    def test_initialization(self, sample_battery_property: BatteryProperty, tmp_path: Path) -> None:
        """Test SimulationRunner initialization."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        assert runner.battery_property == sample_battery_property
        assert runner.init_date == datetime.date(2023, 1, 1)
        assert runner.end_date == datetime.date(2023, 1, 2)
        assert runner.time_step_secs == 3600
        assert not runner.is_operator_mode
        assert runner.block_soc == 0.5 * sample_battery_property.rated_capacity

    @patch("cim.simulator.read_orders_file")
    @patch("cim.simulator.read_trades_file")
    def test_initialize(
        self,
        mock_read_trades: Mock,
        mock_read_orders: Mock,
        sample_battery_property: BatteryProperty,
        sample_orders: list[OrderRecord],
        tmp_path: Path,
    ) -> None:
        """Test simulation initialization."""
        # Setup mocks
        mock_read_orders.return_value = sample_orders
        mock_read_trades.return_value = []

        # Create test files
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        for i in range(2):
            date = datetime.date(2023, 1, 1) + datetime.timedelta(days=i)
            order_file = order_dir / f"orders_{date:%Y%m%d}.1"
            trade_file = trade_dir / f"trades_{date:%Y%m%d}.1"
            order_file.touch()
            trade_file.touch()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 3),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        runner.initialize()

        # Should have loaded 2 days of data
        assert len(runner.data_loader.loaded_orders) == 2
        # Should have scheduled events for orders
        assert len(runner.event_scheduler.pending_events) > 0

    def test_step_time_no_events(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test step_time when no events are available."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        # With no events scheduled, step_time should return False
        should_call_solve = runner.step_time()
        assert not should_call_solve

    def test_presolve_loop(self, sample_battery_property: BatteryProperty, tmp_path: Path) -> None:
        """Test presolve loop when simulation ends immediately."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 1),  # Same day, should end immediately
            time_step_secs=None,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        should_continue = runner.presolve()
        assert not should_continue


@pytest.fixture
def order_book_manager() -> OrderBookManager:
    """Create an OrderBookManager for testing."""
    return OrderBookManager(is_operator_mode=False)


@pytest.fixture
def sample_order_record(sample_market_participant: MarketParticipant) -> OrderRecord:
    """Create a sample order record for testing."""
    return OrderRecord(
        id=1,
        target_time=datetime.datetime(2023, 1, 1, 10, 0),
        duration_type=DurationType.HOUR,
        participant=sample_market_participant,
        price=50.0,
        quantity=100.0,
        order_type=OrderType.BUY,
        execution_condition=ExecutionCondition.NONE,
        validity_condition=ValidityCondition.GTD,
        reduced_quantity=None,
        peak_price_delta=None,
        submission_time=datetime.datetime(2023, 1, 1, 9, 0),
    )


class TestBatteryIntegration:
    """Test cases for battery simulation integration."""

    def test_battery_state_initialization(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test that battery state is properly initialized."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        # Check battery state initialization
        expected_initial_soc = 0.5 * sample_battery_property.rated_capacity
        assert runner.block_soc == expected_initial_soc

    def test_request_contains_battery_fields(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test that Request object contains all required battery fields."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        # Mock solve function that captures the request
        captured_request = None

        def mock_solve(request: Request) -> list[OrderRecord]:
            nonlocal captured_request
            captured_request = request
            return []

        runner.call_solve(mock_solve)

        # Verify request contains battery fields
        assert captured_request is not None
        assert hasattr(captured_request, "block_time")
        assert hasattr(captured_request, "block_soc")
        assert hasattr(captured_request, "block_trading_info")
        assert captured_request.block_time == runner.current_block_time
        assert captured_request.block_soc == runner.block_soc
        assert isinstance(captured_request.block_trading_info, dict)

    def test_block_transition_creates_new_record(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test that transitioning to a new block schedules block end events."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        # Store initial values
        initial_block_time = runner.current_block_time
        initial_trading_info_count = len(runner.block_trading_info)

        # Simulate time advancement to next block
        runner.current_time = datetime.datetime(2023, 1, 1, 1, 0)  # Move to next hour

        def mock_solve(request: Request) -> list[OrderRecord]:
            return []

        # This should trigger block transition
        runner.call_solve(mock_solve)

        # Verify new block was created
        assert runner.current_block_time != initial_block_time
        assert runner.current_block_time == datetime.datetime(2023, 1, 1, 1, 0)
        # block_trading_info should be preserved across blocks
        assert len(runner.block_trading_info) >= initial_trading_info_count

    def test_finalize_block_adds_to_results(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test that processing a block end adds it to simulation results."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        initial_count = len(runner.simulation_result.block_records)

        # Add trading info for this block
        runner.block_trading_info[runner.current_block_time] = BlockTradingInfo(
            sell_volume=1.0, sell_income=50.0, buy_volume=0.0, buy_cost=0.0
        )

        # Manually process block end
        runner._process_block_end(runner.current_block_time)

        # Verify block was added to results
        assert len(runner.simulation_result.block_records) == initial_count + 1
        assert runner.current_block_time in runner.simulation_result.block_records


class TestBlockTradingInfo:
    """Test cases for block trading info management."""

    def test_block_trading_info_in_request(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test that block trading info is included in request."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        # Add trading info
        delivery_time = datetime.datetime(2023, 1, 1, 15, 0)
        discharge_mw = 5.0

        runner.block_trading_info[delivery_time] = BlockTradingInfo(
            sell_volume=discharge_mw, sell_income=discharge_mw * 50.0, buy_volume=0.0, buy_cost=0.0
        )

        captured_request = None

        def mock_solve(request: Request) -> list[OrderRecord]:
            nonlocal captured_request
            captured_request = request
            return []

        runner.call_solve(mock_solve)

        # Verify request contains block trading info
        assert captured_request is not None
        assert len(captured_request.block_trading_info) == 1
        assert delivery_time in captured_request.block_trading_info
        assert captured_request.block_trading_info[delivery_time].trading_volume == discharge_mw

    def test_negative_discharge_charge_requirement(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test block trading info with negative values (charging)."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        delivery_time = datetime.datetime(2023, 1, 1, 15, 0)
        charge_mw = -3.0  # Negative indicates charging

        runner.block_trading_info[delivery_time] = BlockTradingInfo(
            sell_volume=0.0, sell_income=0.0, buy_volume=-charge_mw, buy_cost=-charge_mw * 50.0
        )

        assert runner.block_trading_info[delivery_time].trading_volume == charge_mw

    def test_multiple_block_trading_info(
        self, sample_battery_property: BatteryProperty, tmp_path: Path
    ) -> None:
        """Test managing multiple block trading info entries."""
        order_dir = tmp_path / "orders"
        trade_dir = tmp_path / "trades"
        order_dir.mkdir()
        trade_dir.mkdir()

        runner = SimulationRunner(
            battery_property=sample_battery_property,
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,
            order_directory=order_dir,
            trade_directory=trade_dir,
            marginal_price_directory=tmp_path / "marginalpdbc",
            is_operator_mode=False,
        )

        # Add multiple requirements
        requirements = {
            datetime.datetime(2023, 1, 1, 15, 0): 5.0,
            datetime.datetime(2023, 1, 1, 16, 0): -3.0,
            datetime.datetime(2023, 1, 1, 17, 0): 8.0,
            datetime.datetime(2023, 1, 1, 18, 0): 0.0,
        }

        for delivery_time, trading_volume in requirements.items():
            if trading_volume > 0:
                # Selling (discharging)
                runner.block_trading_info[delivery_time] = BlockTradingInfo(
                    sell_volume=trading_volume,
                    sell_income=trading_volume * 50.0,
                    buy_volume=0.0,
                    buy_cost=0.0,
                )
            elif trading_volume < 0:
                # Buying (charging)
                runner.block_trading_info[delivery_time] = BlockTradingInfo(
                    sell_volume=0.0,
                    sell_income=0.0,
                    buy_volume=-trading_volume,
                    buy_cost=-trading_volume * 50.0,
                )
            else:
                # Zero trading volume
                runner.block_trading_info[delivery_time] = BlockTradingInfo(
                    sell_volume=0.0, sell_income=0.0, buy_volume=0.0, buy_cost=0.0
                )

        # Verify all requirements are stored correctly
        assert len(runner.block_trading_info) == len(requirements)
        for delivery_time, expected_trading_volume in requirements.items():
            assert (
                runner.block_trading_info[delivery_time].trading_volume == expected_trading_volume
            )


class TestSystemDelayFeature:
    """Test cases for system delay and processing state management."""

    def test_system_delay_parameter(self) -> None:
        """Test that system delay parameter is properly set."""
        runner = SimulationRunner(
            battery_property=BatteryProperty(
                rated_power=1.0,
                rated_capacity=1.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.05,
            ),
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=Path("/tmp"),
            trade_directory=Path("/tmp"),
            marginal_price_directory=Path("/tmp"),
            is_operator_mode=False,
            system_delay_seconds=10,
        )

        assert runner.system_delay_seconds == 10
        assert runner.system_processing is False

    def test_system_processing_flag_management(self) -> None:
        """Test that system processing flag is managed correctly."""
        runner = SimulationRunner(
            battery_property=BatteryProperty(
                rated_power=1.0,
                rated_capacity=1.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.05,
            ),
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=None,
            order_directory=Path("/tmp"),
            trade_directory=Path("/tmp"),
            marginal_price_directory=Path("/tmp"),
            is_operator_mode=False,
            system_delay_seconds=5,
        )

        # Mock the data loader and event scheduler
        runner.data_loader = Mock()
        runner.data_loader.load_day_data = Mock(return_value=([], []))
        runner.data_loader.clean_old_data = Mock()

        # Initialize time
        runner.current_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Mock solve function that returns orders
        def mock_solve(request: Request) -> list[OrderRecord]:
            return [
                OrderRecord(
                    id=1,
                    target_time=datetime.datetime(2023, 1, 1, 11, 0),
                    duration_type=DurationType.HOUR,
                    price=50.0,
                    quantity=100.0,
                    order_type=OrderType.BUY,
                    execution_condition=ExecutionCondition.NONE,
                    validity_condition=ValidityCondition.GTD,
                    submission_time=datetime.datetime(2023, 1, 1, 10, 0),
                    participant=MarketParticipant(zone=Zone.PORTUGAL, agent="US", unit="UNIT1"),
                    reduced_quantity=100.0,
                    peak_price_delta=0.0,
                )
            ]

        # Initially system is not processing
        assert runner.system_processing is False

        # Call solve - should set processing flag and schedule ready event
        runner.call_solve(mock_solve)

        # System should now be processing
        assert runner.system_processing is True

        # Verify that SYSTEM_READY event was scheduled
        pending_events = runner.event_scheduler.pending_events
        system_ready_events = [e for e in pending_events if e.event_type == EventType.SYSTEM_READY]
        assert len(system_ready_events) == 1

        # The ready event should be scheduled 5 seconds later
        expected_time = datetime.datetime(2023, 1, 1, 10, 0, 5)
        assert system_ready_events[0].time == expected_time

    def test_solve_skipped_when_system_processing(self) -> None:
        """Test that solve is skipped when system is processing."""
        runner = SimulationRunner(
            battery_property=BatteryProperty(
                rated_power=1.0,
                rated_capacity=1.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.05,
            ),
            init_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
            time_step_secs=3600,  # Use fixed time steps
            order_directory=Path("/tmp"),
            trade_directory=Path("/tmp"),
            marginal_price_directory=Path("/tmp"),
            is_operator_mode=False,
            system_delay_seconds=10,
        )

        # Mock the data loader and event scheduler
        runner.data_loader = Mock()
        runner.data_loader.load_day_data = Mock(return_value=([], []))
        runner.data_loader.clean_old_data = Mock()

        # Set system as processing
        runner.system_processing = True

        # Set up a time step event
        runner.current_time = datetime.datetime(2023, 1, 1, 10, 0)

        time_step_event = SimulationEvent(
            time=datetime.datetime(2023, 1, 1, 10, 0),
            event_type=EventType.TIME_STEP,
        )
        runner.event_scheduler.pending_events = [time_step_event]

        # step_time should return False (don't call solve) because system is processing
        result = runner.step_time()
        assert result is False


class TestDurationFilteringFeature:
    """Test cases for duration-based order filtering."""

    def test_filter_supported_duration_orders(self) -> None:
        """Test that only HOUR orders are kept and others are filtered."""
        from cim.simulator import _filter_supported_duration_orders

        # Create mixed duration orders
        sample_participant = MarketParticipant(zone=Zone.SPAIN, agent="TEST", unit="UNIT1")

        orders = [
            OrderRecord(
                id=1,
                target_time=datetime.datetime(2023, 1, 1, 10, 0),
                duration_type=DurationType.HOUR,
                participant=sample_participant,
                price=50.0,
                quantity=100.0,
                order_type=OrderType.BUY,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 9, 0),
            ),
            OrderRecord(
                id=2,
                target_time=datetime.datetime(2023, 1, 1, 10, 15),
                duration_type=DurationType.QUARTER_HOUR,
                participant=sample_participant,
                price=45.0,
                quantity=75.0,
                order_type=OrderType.SELL,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 9, 0),
            ),
            OrderRecord(
                id=3,
                target_time=datetime.datetime(2023, 1, 1, 12, 0),
                duration_type=DurationType.QUARTER_HOUR,
                participant=sample_participant,
                price=55.0,
                quantity=50.0,
                order_type=OrderType.BUY,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 10, 0),
            ),
            OrderRecord(
                id=4,
                target_time=datetime.datetime(2023, 1, 1, 11, 0),
                duration_type=DurationType.HOUR,
                participant=sample_participant,
                price=60.0,
                quantity=25.0,
                order_type=OrderType.SELL,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 10, 30),
            ),
        ]

        # Filter orders
        filtered_orders = _filter_supported_duration_orders(orders)

        # Should only have HOUR orders (ids 1 and 4)
        assert len(filtered_orders) == 2
        assert filtered_orders[0].id == 1
        assert filtered_orders[1].id == 4
        assert all(order.duration_type == DurationType.HOUR for order in filtered_orders)


class TestEndTimeFilteringFeature:
    """Test the end time filtering feature."""

    def test_filter_orders_by_end_time(self) -> None:
        """Test filtering of orders with target_time >= end_time."""
        from cim.simulator import _filter_orders_by_end_time

        end_time = datetime.datetime(2023, 1, 1, 12, 0)

        # Create orders with various target times
        orders = [
            OrderRecord(
                id=1,
                target_time=datetime.datetime(2023, 1, 1, 10, 0),  # Before end_time
                duration_type=DurationType.HOUR,
                participant=MarketParticipant(zone=Zone.SPAIN, agent="TEST", unit="TEST"),
                price=50.0,
                quantity=10.0,
                order_type=OrderType.BUY,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 9, 0),
            ),
            OrderRecord(
                id=2,
                target_time=datetime.datetime(2023, 1, 1, 11, 0),  # Before end_time
                duration_type=DurationType.HOUR,
                participant=MarketParticipant(zone=Zone.SPAIN, agent="TEST", unit="TEST"),
                price=55.0,
                quantity=15.0,
                order_type=OrderType.SELL,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 9, 30),
            ),
            OrderRecord(
                id=3,
                target_time=datetime.datetime(
                    2023, 1, 1, 12, 0
                ),  # Equal to end_time (should be filtered)
                duration_type=DurationType.HOUR,
                participant=MarketParticipant(zone=Zone.SPAIN, agent="TEST", unit="TEST"),
                price=60.0,
                quantity=20.0,
                order_type=OrderType.BUY,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 10, 0),
            ),
            OrderRecord(
                id=4,
                target_time=datetime.datetime(
                    2023, 1, 1, 13, 0
                ),  # After end_time (should be filtered)
                duration_type=DurationType.HOUR,
                participant=MarketParticipant(zone=Zone.SPAIN, agent="TEST", unit="TEST"),
                price=65.0,
                quantity=25.0,
                order_type=OrderType.SELL,
                execution_condition=ExecutionCondition.NONE,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=None,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 10, 30),
            ),
        ]

        filtered_orders = _filter_orders_by_end_time(orders, end_time)

        # Only orders with target_time < end_time should remain
        assert len(filtered_orders) == 2
        assert all(order.target_time < end_time for order in filtered_orders)
        assert filtered_orders[0].id == 1
        assert filtered_orders[1].id == 2


class TestProcessOurTrade:
    """Test the _process_our_trade private function."""

    def test_process_our_trade_buy_order(self) -> None:
        """Test processing a buy order (we are buying/charging)."""
        from cim.simulator import _process_our_trade

        # Create initial empty block trading info
        block_trading_info: dict[datetime.datetime, BlockTradingInfo] = {}

        # Create a buy order for us
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        buy_order = OrderOnBook(
            chunk_id=-1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create a sell order from another participant
        sell_order = OrderOnBook(
            chunk_id=-2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create a trade
        trade = Trade(
            buy_order=buy_order,
            sell_order=sell_order,
            price=50.0,
            quantity=10.0,
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=MarketParticipant(zone=Zone.SPAIN, agent="OUR", unit="TEST"),
            seller=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="TEST"),
        )

        # Process the trade as our buy order
        _process_our_trade(block_trading_info, trade, OrderType.BUY)

        # Check that block trading info was updated correctly
        assert target_time in block_trading_info
        info = block_trading_info[target_time]
        assert info.buy_volume == 10.0
        assert info.buy_cost == 500.0  # 10.0 * 50.0
        assert info.sell_volume == 0.0
        assert info.sell_income == 0.0
        assert info.trading_volume == -10.0  # net buying (negative)
        assert info.trading_income == -500.0  # net cost (negative)

    def test_process_our_trade_sell_order(self) -> None:
        """Test processing a sell order (we are selling/discharging)."""
        from cim.simulator import _process_our_trade

        # Create initial empty block trading info
        block_trading_info: dict[datetime.datetime, BlockTradingInfo] = {}

        # Create a sell order for us
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        sell_order = OrderOnBook(
            chunk_id=-1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=60.0,
            quantity=5.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create a buy order from another participant
        buy_order = OrderOnBook(
            chunk_id=-2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=60.0,
            quantity=5.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create a trade
        trade = Trade(
            buy_order=buy_order,
            sell_order=sell_order,
            price=60.0,
            quantity=5.0,
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="TEST"),
            seller=MarketParticipant(zone=Zone.SPAIN, agent="OUR", unit="TEST"),
        )

        # Process the trade as our sell order
        _process_our_trade(block_trading_info, trade, OrderType.SELL)

        # Check that block trading info was updated correctly
        assert target_time in block_trading_info
        info = block_trading_info[target_time]
        assert info.sell_volume == 5.0
        assert info.sell_income == 300.0  # 5.0 * 60.0
        assert info.buy_volume == 0.0
        assert info.buy_cost == 0.0
        assert info.trading_volume == 5.0  # net selling (positive)
        assert info.trading_income == 300.0  # net income (positive)

    def test_process_our_trade_multiple_trades(self) -> None:
        """Test processing multiple trades for the same time block."""
        from cim.simulator import _process_our_trade

        # Create initial empty block trading info
        block_trading_info: dict[datetime.datetime, BlockTradingInfo] = {}

        target_time = datetime.datetime(2023, 1, 1, 10, 0)

        # First trade: we buy 10 MWh at 50 EUR/MWh
        buy_order1 = OrderOnBook(
            chunk_id=-1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        sell_order1 = OrderOnBook(
            chunk_id=-2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        trade1 = Trade(
            buy_order=buy_order1,
            sell_order=sell_order1,
            price=50.0,
            quantity=10.0,
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=MarketParticipant(zone=Zone.SPAIN, agent="OUR", unit="TEST"),
            seller=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="TEST"),
        )

        # Second trade: we sell 15 MWh at 60 EUR/MWh
        sell_order2 = OrderOnBook(
            chunk_id=-3,
            original_id=3,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=60.0,
            quantity=15.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        buy_order2 = OrderOnBook(
            chunk_id=-4,
            original_id=4,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=60.0,
            quantity=15.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        trade2 = Trade(
            buy_order=buy_order2,
            sell_order=sell_order2,
            price=60.0,
            quantity=15.0,
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="TEST"),
            seller=MarketParticipant(zone=Zone.SPAIN, agent="OUR", unit="TEST"),
        )

        # Process both trades
        _process_our_trade(block_trading_info, trade1, OrderType.BUY)
        _process_our_trade(block_trading_info, trade2, OrderType.SELL)

        # Check accumulated results
        assert target_time in block_trading_info
        info = block_trading_info[target_time]
        assert info.buy_volume == 10.0
        assert info.buy_cost == 500.0  # 10.0 * 50.0
        assert info.sell_volume == 15.0
        assert info.sell_income == 900.0  # 15.0 * 60.0
        assert info.trading_volume == 5.0  # 15.0 - 10.0 (net selling)
        assert info.trading_income == 400.0  # 900.0 - 500.0 (net income)

    def test_process_our_trade_mismatched_target_times(self) -> None:
        """Test that mismatched target times raise an assertion error."""
        from cim.simulator import _process_our_trade

        block_trading_info: dict[datetime.datetime, BlockTradingInfo] = {}

        # Create orders with different target times
        buy_order = OrderOnBook(
            chunk_id=-1,
            original_id=1,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        sell_order = OrderOnBook(
            chunk_id=-2,
            original_id=2,
            target_time=datetime.datetime(2023, 1, 1, 11, 0),  # Different time
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        trade = Trade(
            buy_order=buy_order,
            sell_order=sell_order,
            price=50.0,
            quantity=10.0,
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=MarketParticipant(zone=Zone.SPAIN, agent="OUR", unit="TEST"),
            seller=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="TEST"),
        )

        # This should raise an assertion error
        with pytest.raises(AssertionError, match="Trade target times do not match"):
            _process_our_trade(block_trading_info, trade, OrderType.BUY)

    def test_process_our_trade_negative_quantity(self) -> None:
        """Test that negative quantities raise an assertion error."""
        from cim.simulator import _process_our_trade

        block_trading_info: dict[datetime.datetime, BlockTradingInfo] = {}

        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        buy_order = OrderOnBook(
            chunk_id=-1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        sell_order = OrderOnBook(
            chunk_id=-2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create a trade with negative quantity
        trade = Trade(
            buy_order=buy_order,
            sell_order=sell_order,
            price=50.0,
            quantity=-5.0,  # Negative quantity
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=MarketParticipant(zone=Zone.SPAIN, agent="OUR", unit="TEST"),
            seller=MarketParticipant(zone=Zone.SPAIN, agent="OTHER", unit="TEST"),
        )

        # This should raise an assertion error
        with pytest.raises(AssertionError, match="Trade quantity must be non-negative"):
            _process_our_trade(block_trading_info, trade, OrderType.BUY)
