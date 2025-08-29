import datetime

import pytest

from cim.interface import (
    DurationType,
    ExecutionCondition,
    MarketParticipant,
    OrderRecord,
    OrderType,
    ValidityCondition,
    Zone,
)
from cim.market_util import split_iceberg_order


@pytest.fixture
def sample_market_participant() -> MarketParticipant:
    """Create a sample market participant for testing."""
    return MarketParticipant(zone=Zone.SPAIN, agent="TEST_AGENT", unit="TEST_UNIT")


@pytest.fixture
def base_iceberg_order(sample_market_participant: MarketParticipant) -> OrderRecord:
    """Create a base ICEBERG order for testing."""
    return OrderRecord(
        id=1,
        target_time=datetime.datetime(2023, 1, 1, 10, 0),
        duration_type=DurationType.HOUR,
        participant=sample_market_participant,
        price=50.0,
        quantity=100.0,
        order_type=OrderType.BUY,
        execution_condition=ExecutionCondition.ICEBERG,
        validity_condition=ValidityCondition.GTD,
        reduced_quantity=25.0,
        peak_price_delta=2.0,
        submission_time=datetime.datetime(2023, 1, 1, 9, 0),
    )


class TestSplitIcebergOrder:
    """Test cases for the split_iceberg_order function."""

    def test_non_iceberg_order_raises_error(self) -> None:
        """Test that non-ICEBERG orders raise a ValueError."""
        regular_order = OrderRecord(
            id=1,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            participant=MarketParticipant(zone=Zone.SPAIN, agent="TEST", unit="TEST"),
            price=50.0,
            quantity=100.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        with pytest.raises(ValueError, match="Order must be an ICEBERG order"):
            split_iceberg_order(regular_order)

    def test_invalid_reduced_quantity_raises_error(self, base_iceberg_order: OrderRecord) -> None:
        """Test that invalid reduced_quantity raises a ValueError."""
        # Test with None reduced_quantity
        base_iceberg_order.reduced_quantity = None
        with pytest.raises(ValueError, match="ICEBERG order must have valid reduced_quantity"):
            split_iceberg_order(base_iceberg_order)

        # Test with zero reduced_quantity
        base_iceberg_order.reduced_quantity = 0.0
        with pytest.raises(ValueError, match="ICEBERG order must have valid reduced_quantity"):
            split_iceberg_order(base_iceberg_order)

        # Test with negative reduced_quantity
        base_iceberg_order.reduced_quantity = -10.0
        with pytest.raises(ValueError, match="ICEBERG order must have valid reduced_quantity"):
            split_iceberg_order(base_iceberg_order)

    def test_multiple_chunks(self, base_iceberg_order: OrderRecord) -> None:
        """Test ICEBERG order splitting creates multiple chunks."""
        chunks = split_iceberg_order(base_iceberg_order)

        # Should create 4 chunks (100 / 25 = 4)
        assert len(chunks) == 4

        total_quantity = 0.0
        for i, chunk in enumerate(chunks):
            assert chunk.original_id == base_iceberg_order.id
            assert chunk.target_time == base_iceberg_order.target_time
            assert chunk.duration_type == base_iceberg_order.duration_type
            assert chunk.order_type == base_iceberg_order.order_type
            assert chunk.submission_time == base_iceberg_order.submission_time

            # Check quantity (should be reduced_quantity except possibly last chunk)
            assert chunk.quantity == base_iceberg_order.reduced_quantity
            total_quantity += chunk.quantity

            # Check price increments
            peak_delta = base_iceberg_order.peak_price_delta or 0.0
            expected_price = base_iceberg_order.price + (peak_delta * i)
            assert chunk.price == expected_price

        # Total quantity should equal original order quantity
        assert total_quantity == base_iceberg_order.quantity

    def test_with_remainder(self, base_iceberg_order: OrderRecord) -> None:
        """Test ICEBERG order splitting when quantity doesn't divide evenly."""
        # Set quantity to 90 and reduced_quantity to 25 (90 / 25 = 3.6, so 4 chunks needed)
        base_iceberg_order.quantity = 90.0
        base_iceberg_order.reduced_quantity = 25.0

        chunks = split_iceberg_order(base_iceberg_order)

        # Should create 4 chunks
        assert len(chunks) == 4

        total_quantity = 0.0
        for i, chunk in enumerate(chunks):
            if i < 3:  # First 3 chunks should have full reduced_quantity
                assert chunk.quantity == 25.0
            else:  # Last chunk should have remainder (90 - 3*25 = 15)
                assert chunk.quantity == 15.0

            total_quantity += chunk.quantity

            # Check price increments
            peak_delta = base_iceberg_order.peak_price_delta or 0.0
            expected_price = base_iceberg_order.price + (peak_delta * i)
            assert chunk.price == expected_price

        # Total quantity should equal original order quantity
        assert total_quantity == base_iceberg_order.quantity

    def test_no_peak_price_delta(self, base_iceberg_order: OrderRecord) -> None:
        """Test ICEBERG order splitting with no peak price delta."""
        base_iceberg_order.peak_price_delta = None

        chunks = split_iceberg_order(base_iceberg_order)

        # All chunks should have the same price as the original order
        for chunk in chunks:
            assert chunk.price == base_iceberg_order.price

    def test_zero_peak_price_delta(self, base_iceberg_order: OrderRecord) -> None:
        """Test ICEBERG order splitting with zero peak price delta."""
        base_iceberg_order.peak_price_delta = 0.0

        chunks = split_iceberg_order(base_iceberg_order)

        # All chunks should have the same price as the original order
        for chunk in chunks:
            assert chunk.price == base_iceberg_order.price

    def test_unique_chunk_ids(self, base_iceberg_order: OrderRecord) -> None:
        """Test that all chunks get unique chunk IDs."""
        chunks = split_iceberg_order(base_iceberg_order)

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))  # All chunk IDs should be unique

    def test_sell_order_splitting(self, base_iceberg_order: OrderRecord) -> None:
        """Test ICEBERG order splitting for SELL orders."""
        base_iceberg_order.order_type = OrderType.SELL

        chunks = split_iceberg_order(base_iceberg_order)

        for chunk in chunks:
            assert chunk.order_type == OrderType.SELL

    def test_quarter_hour_duration(self, base_iceberg_order: OrderRecord) -> None:
        """Test ICEBERG order splitting for QUARTER_HOUR duration."""
        base_iceberg_order.duration_type = DurationType.QUARTER_HOUR

        chunks = split_iceberg_order(base_iceberg_order)

        for chunk in chunks:
            assert chunk.duration_type == DurationType.QUARTER_HOUR
