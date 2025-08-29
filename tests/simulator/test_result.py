import datetime
import tempfile
from pathlib import Path

import pytest

from cim.interface import (
    OUR_PARTICIPANT,
    DurationType,
    ExecutionCondition,
    MarketParticipant,
    OrderOnBook,
    OrderRecord,
    OrderType,
    ValidityCondition,
    Zone,
)
from cim.simulator.orderbook import OrderBookManager, Trade
from cim.simulator.result import (
    MarketParticipantSummary,
    OurTradeRecord,
    SimulatorResult,
    calculate_overall_statistics,
    export_simulator_result,
    get_flattened_fieldnames,
    load_block_records,
    load_our_trades,
    load_overall_statistics,
)


@pytest.fixture
def sample_market_participant() -> MarketParticipant:
    """Create a sample market participant for testing."""
    return MarketParticipant(zone=Zone.PORTUGAL, agent="TEST_AGENT", unit="TEST_UNIT")


@pytest.fixture
def order_book_manager() -> OrderBookManager:
    """Create an OrderBookManager for testing."""
    return OrderBookManager(is_operator_mode=False)


@pytest.fixture
def sample_orders(sample_market_participant: MarketParticipant) -> list[OrderRecord]:
    """Create sample orders for testing."""
    return [
        OrderRecord(
            id=1,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            participant=OUR_PARTICIPANT,  # We are the buyer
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
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,  # Counterparty is the seller
            price=45.0,
            quantity=100.0,
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 30),
        ),
    ]


class TestSimulatorResult:
    """Test cases for SimulatorResult."""

    def test_initialization(self) -> None:
        """Test SimulatorResult initialization."""
        result = SimulatorResult(
            our_trades=[],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )
        assert len(result.our_trades) == 0
        assert len(result.participant_summaries) == 0

    def test_add_trade_with_our_participant_as_buyer(
        self, sample_orders: list[OrderRecord], order_book_manager: OrderBookManager
    ) -> None:
        """Test adding a trade where our participant is the buyer."""
        result = SimulatorResult(
            our_trades=[],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        buy_chunk = OrderOnBook(
            original_id=sample_orders[0].id,
            target_time=sample_orders[0].target_time,
            duration_type=sample_orders[0].duration_type,
            price=sample_orders[0].price,
            quantity=sample_orders[0].quantity,
            order_type=sample_orders[0].order_type,
            submission_time=sample_orders[0].submission_time,
        )

        sell_chunk = OrderOnBook(
            original_id=sample_orders[1].id,
            target_time=sample_orders[1].target_time,
            duration_type=sample_orders[1].duration_type,
            price=sample_orders[1].price,
            quantity=sample_orders[1].quantity,
            order_type=sample_orders[1].order_type,
            submission_time=sample_orders[1].submission_time,
        )

        # Add active orders to manager for lookup
        order_book_manager.active_orders[sample_orders[0].id] = sample_orders[0]
        order_book_manager.active_orders[sample_orders[1].id] = sample_orders[1]

        # Create a trade
        trade = Trade(
            buy_order=buy_chunk,
            sell_order=sell_chunk,
            price=47.5,
            quantity=100.0,
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            buyer=sample_orders[0].participant,  # OUR_PARTICIPANT (buyer)
            seller=sample_orders[1].participant,  # sample_market_participant (seller)
        )

        result.add_trade(trade, datetime.datetime(2023, 1, 1, 10, 0))

        # Check our trades
        assert len(result.our_trades) == 1
        our_trade = result.our_trades[0]
        assert our_trade.quantity == -100.0  # Negative because we are buying
        assert our_trade.price == 47.5
        assert our_trade.counterparty.agent == "TEST_AGENT"

        # Check participant summaries
        assert len(result.participant_summaries) == 2  # OUR_PARTICIPANT and sample_participant


class TestCSVExport:
    """Test cases for CSV export functionality."""

    def test_export_empty_result(self) -> None:
        """Test exporting empty simulation result."""
        result = SimulatorResult(
            our_trades=[],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            export_simulator_result(result, output_path)

            # Check files exist
            assert (output_path / "our_trades.csv").exists()
            assert (output_path / "participant_summary.csv").exists()

            # Check headers are present
            trades_content = (output_path / "our_trades.csv").read_text()
            assert (
                "trade_time,target_time,price,quantity,counterparty.zone,counterparty.agent,counterparty.unit"
                in trades_content
            )

            summary_content = (output_path / "participant_summary.csv").read_text()
            assert (
                "participant.zone,participant.agent,participant.unit,total_buy_volume,total_sell_volume,total_buy_cost,total_sell_income,trading_volume,trading_income"
                in summary_content
            )

    def test_export_with_data(self) -> None:
        """Test exporting simulation result with data."""
        # Create sample data
        sample_trade = OurTradeRecord(
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            price=50.0,
            quantity=-100.0,  # Negative for buying
            counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
        )

        sample_summary = MarketParticipantSummary(
            participant=OUR_PARTICIPANT,
            total_buy_volume=100.0,
            total_sell_volume=0.0,
            total_buy_cost=5000.0,
            total_sell_income=0.0,
            trading_volume=-100.0,  # sell_volume - buy_volume = 0 - 100 = -100
            trading_income=-5000.0,  # sell_income - buy_cost = 0 - 5000 = -5000
        )

        result = SimulatorResult(
            our_trades=[sample_trade],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        # Manually add summary to dict for testing
        key = (
            sample_summary.participant.zone,
            sample_summary.participant.agent,
            sample_summary.participant.unit,
        )
        result.participant_summaries[key] = sample_summary

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            export_simulator_result(result, output_path)

            # Check trades file content
            trades_content = (output_path / "our_trades.csv").read_text()
            assert "2023-01-01T10:00:00" in trades_content
            assert "50.0" in trades_content
            assert "-100.0" in trades_content  # Negative quantity for buying

            # Check summary file content
            summary_content = (output_path / "participant_summary.csv").read_text()
            assert "SIMULATOR" in summary_content
            assert "100.0" in summary_content
            assert "5000.0" in summary_content


class TestOverallStatistics:
    """Test cases for overall statistics calculation."""

    def test_calculate_overall_statistics_empty_result(self) -> None:
        """Test overall statistics calculation with empty result."""
        result = SimulatorResult(
            our_trades=[],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )
        stats = calculate_overall_statistics(result, 100.0)

        assert stats.n_trades == 0
        assert stats.trading_volume == 0.0
        assert stats.trading_income == 0.0

    def test_calculate_overall_statistics_with_data(self) -> None:
        """Test overall statistics calculation with sample data."""
        from cim.simulator.electronics import BlockRecord

        # Create sample trades
        sample_trades = [
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 10, 0),
                target_time=datetime.datetime(2023, 1, 1, 11, 0),
                price=50.0,
                quantity=-100.0,  # Buying
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            ),
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 14, 0),
                target_time=datetime.datetime(2023, 1, 1, 15, 0),
                price=60.0,
                quantity=80.0,  # Selling
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT2"),
            ),
        ]

        # Create sample block records
        block_records = {
            datetime.datetime(2023, 1, 1, 11, 0): BlockRecord(
                block_time=datetime.datetime(2023, 1, 1, 11, 0),
                initial_soc=50.0,
                end_soc=45.0,
                trading_volume=-100.0,
                trading_income=-5000.0,
                sell_volume=0.0,
                sell_income=0.0,
                buy_volume=100.0,
                buy_cost=5000.0,
                imbalance_volume=0.0,
                imbalance_cost=0.0,
            ),
            datetime.datetime(2023, 1, 1, 15, 0): BlockRecord(
                block_time=datetime.datetime(2023, 1, 1, 15, 0),
                initial_soc=45.0,
                end_soc=48.0,
                trading_volume=80.0,
                trading_income=4800.0,
                sell_volume=80.0,
                sell_income=4800.0,
                buy_volume=0.0,
                buy_cost=0.0,
                imbalance_volume=0.0,
                imbalance_cost=0.0,
            ),
        }

        result = SimulatorResult(
            our_trades=sample_trades,
            participant_summaries={},
            block_records=block_records,
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )
        stats = calculate_overall_statistics(result, 100.0)  # 100 MWh battery capacity

        # Verify basic statistics
        assert stats.n_trades == 2
        assert stats.trading_volume == 180.0  # 100 + 80
        assert stats.total_buy_volume == 100.0
        assert stats.total_sell_volume == 80.0
        assert stats.total_buy_cost == 5000.0
        assert stats.total_sell_income == 4800.0
        assert stats.trading_income == -200.0  # 4800 - 5000
        assert stats.avg_buy_price == 50.0
        assert stats.avg_sell_price == 60.0
        assert stats.avg_spread == 10.0
        assert stats.total_imbalance_cost == 0.0
        assert stats.imbalance_occurrence_rate == 0.0

    def test_time_based_max_drawdown_calculation(self) -> None:
        """Test that max drawdown is calculated correctly using time-based P&L."""
        # Create trades at specific times to test time-based drawdown calculation
        # 10:00: +100 (cumulative: 100, peak: 100, drawdown: 0)
        # 11:00: -150 (cumulative: -50, peak: 100, drawdown: 150)
        # 11:00: +50  (cumulative: 0, peak: 100, drawdown: 100) - same time as previous
        # 12:00: +200 (cumulative: 200, peak: 200, drawdown: 0)
        # 13:00: -350 (cumulative: -150, peak: 200, drawdown: 350)
        # Max drawdown should be 350

        sample_trades = [
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 10, 0),
                target_time=datetime.datetime(2023, 1, 1, 11, 0),
                price=100.0,
                quantity=1.0,  # +100 profit
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            ),
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 11, 0),
                target_time=datetime.datetime(2023, 1, 1, 12, 0),
                price=150.0,
                quantity=-1.0,  # -150 profit
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            ),
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 11, 0),  # Same time as previous
                target_time=datetime.datetime(2023, 1, 1, 12, 0),
                price=50.0,
                quantity=1.0,  # +50 profit (combined with previous: -100 net)
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            ),
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 12, 0),
                target_time=datetime.datetime(2023, 1, 1, 13, 0),
                price=200.0,
                quantity=1.0,  # +200 profit
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            ),
            OurTradeRecord(
                trade_time=datetime.datetime(2023, 1, 1, 13, 0),
                target_time=datetime.datetime(2023, 1, 1, 14, 0),
                price=350.0,
                quantity=-1.0,  # -350 profit
                counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            ),
        ]

        result = SimulatorResult(
            our_trades=sample_trades,
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )
        stats = calculate_overall_statistics(result, 100.0)

        # Max drawdown should be 350 (from peak of 200 to low of -150)
        assert stats.max_drawdown == 350.0

    def test_export_with_overall_statistics(self) -> None:
        """Test export includes overall statistics JSON when battery capacity is provided."""
        sample_trade = OurTradeRecord(
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            price=50.0,
            quantity=-100.0,
            counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
        )

        result = SimulatorResult(
            our_trades=[sample_trade],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            export_simulator_result(result, output_path, battery_capacity=100.0)

            # Check that overall statistics JSON file was created
            assert (output_path / "overall_statistics.json").exists()

            # Check JSON content
            import json

            with open(output_path / "overall_statistics.json") as f:
                stats_data = json.load(f)
            assert stats_data["n_trades"] == 1
            assert stats_data["total_buy_volume"] == 100.0
            assert "simulation_start" in stats_data
            assert "simulation_end" in stats_data


class TestGetFlattenedFieldnames:
    """Test cases for get_flattened_fieldnames function."""

    def test_get_flattened_fieldnames_consistency_with_flatten_dict(self) -> None:
        """Test that get_flattened_fieldnames produces the same keys as flatten_dict."""
        from cim.general_util import flatten_dict
        from cim.simulator.electronics import BlockRecord

        # Test with OurTradeRecord
        sample_trade = OurTradeRecord(
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            price=50.0,
            quantity=100.0,
            counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
        )

        # Get field names from model class
        fieldnames_from_class = get_flattened_fieldnames(OurTradeRecord)

        # Get field names from flatten_dict
        flattened_instance = flatten_dict(sample_trade.model_dump(mode="json"))
        fieldnames_from_instance = list(flattened_instance.keys())

        # They should be identical
        assert fieldnames_from_class == fieldnames_from_instance

        # Test with MarketParticipantSummary
        sample_summary = MarketParticipantSummary(
            participant=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
            total_buy_volume=100.0,
            total_sell_volume=50.0,
            total_buy_cost=5000.0,
            total_sell_income=2500.0,
            trading_volume=-50.0,
            trading_income=-2500.0,
        )

        fieldnames_from_class = get_flattened_fieldnames(MarketParticipantSummary)
        flattened_instance = flatten_dict(sample_summary.model_dump(mode="json"))
        fieldnames_from_instance = list(flattened_instance.keys())

        assert fieldnames_from_class == fieldnames_from_instance

        # Test with BlockRecord
        sample_block = BlockRecord(
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            initial_soc=50.0,
            end_soc=45.0,
            trading_volume=100.0,
            trading_income=5000.0,
            sell_volume=100.0,
            sell_income=5000.0,
            buy_volume=0.0,
            buy_cost=0.0,
            imbalance_volume=0.0,
            imbalance_cost=0.0,
        )

        fieldnames_from_class = get_flattened_fieldnames(BlockRecord)
        flattened_instance = flatten_dict(sample_block.model_dump(mode="json"))
        fieldnames_from_instance = list(flattened_instance.keys())

        assert fieldnames_from_class == fieldnames_from_instance

    def test_get_flattened_fieldnames_our_trade_record(self) -> None:
        """Test get_flattened_fieldnames for OurTradeRecord specifically."""
        fieldnames = get_flattened_fieldnames(OurTradeRecord)

        expected = [
            "trade_time",
            "target_time",
            "price",
            "quantity",
            "counterparty.zone",
            "counterparty.agent",
            "counterparty.unit",
        ]

        assert fieldnames == expected

    def test_get_flattened_fieldnames_market_participant_summary(self) -> None:
        """Test get_flattened_fieldnames for MarketParticipantSummary specifically."""
        fieldnames = get_flattened_fieldnames(MarketParticipantSummary)

        expected = [
            "participant.zone",
            "participant.agent",
            "participant.unit",
            "total_buy_volume",
            "total_sell_volume",
            "total_buy_cost",
            "total_sell_income",
            "trading_volume",
            "trading_income",
        ]

        assert fieldnames == expected


class TestLoadFunctions:
    """Test cases for CSV/JSON load functions."""

    def test_load_our_trades_roundtrip(self) -> None:
        """Test that load_our_trades can read data exported by export_simulator_result."""
        # Create sample trade
        sample_trade = OurTradeRecord(
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            price=50.0,
            quantity=-100.0,
            counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
        )

        result = SimulatorResult(
            our_trades=[sample_trade],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            export_simulator_result(result, output_path)

            # Load the exported data
            loaded_trades = load_our_trades(output_path / "our_trades.csv")

            # Verify the data matches
            assert len(loaded_trades) == 1
            loaded_trade = loaded_trades[0]
            assert loaded_trade.trade_time == sample_trade.trade_time
            assert loaded_trade.target_time == sample_trade.target_time
            assert loaded_trade.price == sample_trade.price
            assert loaded_trade.quantity == sample_trade.quantity
            assert loaded_trade.counterparty.zone == sample_trade.counterparty.zone
            assert loaded_trade.counterparty.agent == sample_trade.counterparty.agent
            assert loaded_trade.counterparty.unit == sample_trade.counterparty.unit

    def test_load_block_records_roundtrip(self) -> None:
        """Test that load_block_records can read data exported by export_simulator_result."""
        from cim.simulator.electronics import BlockRecord

        # Create sample block record
        sample_block = BlockRecord(
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            initial_soc=50.0,
            end_soc=45.0,
            trading_volume=100.0,
            trading_income=5000.0,
            sell_volume=100.0,
            sell_income=5000.0,
            buy_volume=0.0,
            buy_cost=0.0,
            imbalance_volume=0.0,
            imbalance_cost=0.0,
        )

        result = SimulatorResult(
            our_trades=[],
            participant_summaries={},
            block_records={sample_block.block_time: sample_block},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            export_simulator_result(result, output_path)

            # Load the exported data
            loaded_records = load_block_records(output_path / "block_records.csv")

            # Verify the data matches
            assert len(loaded_records) == 1
            loaded_record = loaded_records[sample_block.block_time]
            assert loaded_record.block_time == sample_block.block_time
            assert loaded_record.initial_soc == sample_block.initial_soc
            assert loaded_record.end_soc == sample_block.end_soc
            assert loaded_record.trading_volume == sample_block.trading_volume
            assert loaded_record.trading_income == sample_block.trading_income
            assert loaded_record.sell_volume == sample_block.sell_volume
            assert loaded_record.sell_income == sample_block.sell_income
            assert loaded_record.buy_volume == sample_block.buy_volume
            assert loaded_record.buy_cost == sample_block.buy_cost
            assert loaded_record.imbalance_volume == sample_block.imbalance_volume
            assert loaded_record.imbalance_cost == sample_block.imbalance_cost

    def test_load_overall_statistics_roundtrip(self) -> None:
        """Test that load_overall_statistics can read data exported by export_simulator_result."""
        # Create sample trade for statistics calculation
        sample_trade = OurTradeRecord(
            trade_time=datetime.datetime(2023, 1, 1, 10, 0),
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            price=50.0,
            quantity=-100.0,
            counterparty=MarketParticipant(zone=Zone.PORTUGAL, agent="TEST", unit="UNIT1"),
        )

        result = SimulatorResult(
            our_trades=[sample_trade],
            participant_summaries={},
            block_records={},
            simulation_start=datetime.datetime(2023, 1, 1, 0, 0),
            simulation_end=datetime.datetime(2023, 1, 2, 0, 0),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            export_simulator_result(result, output_path, battery_capacity=100.0)

            # Load the exported statistics
            loaded_stats = load_overall_statistics(output_path / "overall_statistics.json")

            # Calculate expected statistics for comparison
            expected_stats = calculate_overall_statistics(result, 100.0)

            # Verify the data matches
            assert loaded_stats.simulation_start == expected_stats.simulation_start
            assert loaded_stats.simulation_end == expected_stats.simulation_end
            assert loaded_stats.n_trades == expected_stats.n_trades
            assert loaded_stats.trading_income == expected_stats.trading_income
            assert loaded_stats.trading_volume == expected_stats.trading_volume
            assert loaded_stats.total_buy_volume == expected_stats.total_buy_volume
            assert loaded_stats.total_buy_cost == expected_stats.total_buy_cost
