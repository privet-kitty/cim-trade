import datetime

import pytest

from cim.interface import (
    DurationType,
    ExecutionCondition,
    MarketParticipant,
    OrderOnBook,
    OrderRecord,
    OrderType,
    ValidityCondition,
    Zone,
)
from cim.simulator.orderbook import (
    OrderBookManager,
    _can_match_orders,
    _create_trade_between_chunks,
)


@pytest.fixture
def sample_market_participant() -> MarketParticipant:
    """Create a sample market participant for testing."""
    return MarketParticipant(zone=Zone.SPAIN, agent="TEST_AGENT", unit="TEST_UNIT")


@pytest.fixture
def sample_buyer_participant() -> MarketParticipant:
    """Create a sample buyer participant for testing."""
    return MarketParticipant(zone=Zone.SPAIN, agent="BUYER_AGENT", unit="BUYER_UNIT")


@pytest.fixture
def sample_seller_participant() -> MarketParticipant:
    """Create a sample seller participant for testing."""
    return MarketParticipant(zone=Zone.SPAIN, agent="SELLER_AGENT", unit="SELLER_UNIT")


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
            quantity=150.0,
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
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=55.0,
            quantity=80.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.FOK,
            validity_condition=ValidityCondition.GFS,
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


class TestOrderBookManager:
    """Test cases for OrderBookManager."""

    def test_initialization(self) -> None:
        """Test OrderBookManager initialization."""
        manager = OrderBookManager(is_operator_mode=False)
        assert not manager.is_operator_mode
        assert len(manager.active_orders) == 0
        assert len(manager.order_book) == 0
        assert len(manager.order_book_buy) == 0
        assert len(manager.order_book_sell) == 0

    def test_remove_order_by_id(self, sample_orders: list[OrderRecord]) -> None:
        """Test removing a specific order by ID."""
        manager = OrderBookManager(is_operator_mode=False)
        order = sample_orders[0]

        # Add order first using process_new_order
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)
        manager.process_new_order(order, clearing_time)
        assert order.id in manager.active_orders

        # Remove order by ID
        manager.remove_order(order.id)
        assert order.id not in manager.active_orders
        assert len(manager.order_book) == 0
        assert order.target_time not in manager.order_book_buy

    def test_order_book_sorting_buy_orders(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that buy orders are sorted correctly (descending price)."""
        manager = OrderBookManager(is_operator_mode=False)

        # Create orders with different prices at same target time
        target_time = datetime.datetime(2023, 1, 1, 10, 0)

        high_price_order = OrderRecord(
            id=100,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=60.0,
            quantity=100.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        low_price_order = OrderRecord(
            id=101,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=40.0,
            quantity=80.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)
        manager.process_new_order(high_price_order, clearing_time)
        manager.process_new_order(low_price_order, clearing_time)

        buy_orders = manager.order_book_buy[target_time]
        assert len(buy_orders) == 2
        # First order should have higher price (descending order)
        assert buy_orders[0].price > buy_orders[1].price

    def test_order_book_sorting_sell_orders(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that sell orders are sorted correctly (ascending price)."""
        manager = OrderBookManager(is_operator_mode=False)

        # Create sell orders with different prices at same target time
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        high_price_order = OrderRecord(
            id=200,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=60.0,
            quantity=150.0,
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 30),
        )

        low_price_order = OrderRecord(
            id=201,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=40.0,
            quantity=100.0,
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        clearing_time = datetime.datetime(2023, 1, 1, 11, 0)
        manager.process_new_order(high_price_order, clearing_time)
        manager.process_new_order(low_price_order, clearing_time)

        sell_orders = manager.order_book_sell[target_time]
        assert len(sell_orders) == 2
        # First order should have lower price (ascending order)
        assert sell_orders[0].price < sell_orders[1].price


class TestOrderBookManagerConsistency:
    """Test consistency of OrderBookManager internal state after operations."""

    def _check_consistency(self, manager: OrderBookManager) -> None:
        """Check that all internal data structures are consistent."""
        # 1. Every chunk_id in order_book should have a corresponding original_id in active_orders
        for chunk_id, chunk in manager.order_book.items():
            assert chunk.original_id in manager.active_orders, (
                f"Chunk {chunk_id} references unknown active order {chunk.original_id}"
            )

        # 2. Every original_id in order_id_to_chunk_ids should be in active_orders
        for original_id in manager.order_id_to_chunk_ids:
            assert original_id in manager.active_orders, (
                f"order_id_to_chunk_ids contains unknown active order {original_id}"
            )

        # 3. Every chunk_id in order_id_to_chunk_ids should exist in order_book
        for original_id, chunk_ids in manager.order_id_to_chunk_ids.items():
            for chunk_id in chunk_ids:
                assert chunk_id in manager.order_book, (
                    f"order_id_to_chunk_ids references non-existent chunk {chunk_id}"
                )

        # 4. Every chunk in order_book should be referenced in order_id_to_chunk_ids
        for chunk_id, chunk in manager.order_book.items():
            assert chunk_id in manager.order_id_to_chunk_ids[chunk.original_id], (
                f"Chunk {chunk_id} not found in order_id_to_chunk_ids"
            )

        # 5. Every chunk in order_book should exist in sorted order books
        for chunk_id, chunk in manager.order_book.items():
            target_time = chunk.target_time
            if chunk.order_type == OrderType.BUY:
                assert target_time in manager.order_book_buy, (
                    f"Buy chunk {chunk_id} not found in order_book_buy"
                )
                assert chunk in manager.order_book_buy[target_time], (
                    f"Buy chunk {chunk_id} not in sorted order book"
                )
            elif chunk.order_type == OrderType.SELL:
                assert target_time in manager.order_book_sell, (
                    f"Sell chunk {chunk_id} not found in order_book_sell"
                )
                assert chunk in manager.order_book_sell[target_time], (
                    f"Sell chunk {chunk_id} not in sorted order book"
                )

        # 6. Every chunk in sorted order books should exist in order_book
        for target_time, sorted_orders in manager.order_book_buy.items():
            for order in sorted_orders:
                assert order.chunk_id in manager.order_book, (
                    f"Buy order {order.chunk_id} in sorted book not found in order_book"
                )

        for target_time, sorted_orders in manager.order_book_sell.items():
            for order in sorted_orders:
                assert order.chunk_id in manager.order_book, (
                    f"Sell order {order.chunk_id} in sorted book not found in order_book"
                )

        # 7. Iceberg state consistency
        for order_id in manager.iceberg_state.iceberg_orders:
            assert order_id in manager.active_orders, (
                f"Iceberg order {order_id} not in active_orders"
            )

    def test_add_order_consistency(self, sample_market_participant: MarketParticipant) -> None:
        """Test that add_order maintains consistency."""
        manager = OrderBookManager(is_operator_mode=False)

        order = OrderRecord(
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

        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)
        manager.process_new_order(order, clearing_time)
        self._check_consistency(manager)

        # Should have one order in all structures
        assert len(manager.active_orders) == 1
        assert len(manager.order_book) == 1
        assert len(manager.order_id_to_chunk_ids) == 1
        assert len(manager.order_book_buy) == 1

    def test_add_iceberg_order_consistency(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that adding iceberg orders maintains consistency."""
        manager = OrderBookManager(is_operator_mode=True)

        iceberg_order = OrderRecord(
            id=2,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=240.0,  # Will be split into 3 chunks of 80 each
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.ICEBERG,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=80.0,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 10),
        )

        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)
        manager.process_new_order(iceberg_order, clearing_time)
        self._check_consistency(manager)

        # Should have one active order but multiple chunks
        assert len(manager.active_orders) == 1
        assert len(manager.order_book) == 3  # 3 chunks for 240/80
        assert len(manager.order_id_to_chunk_ids[2]) == 3

    def test_remove_order_consistency(self, sample_market_participant: MarketParticipant) -> None:
        """Test that remove_order maintains consistency."""
        manager = OrderBookManager(is_operator_mode=False)

        order = OrderRecord(
            id=3,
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

        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)
        manager.process_new_order(order, clearing_time)
        self._check_consistency(manager)

        manager.remove_order(3)
        self._check_consistency(manager)

        # Should be empty after removal
        assert len(manager.active_orders) == 0
        assert len(manager.order_book) == 0
        assert len(manager.order_id_to_chunk_ids) == 0
        assert len(manager.order_book_buy) == 0

    def test_multiple_operations_consistency(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test consistency after multiple complex operations."""
        manager = OrderBookManager(is_operator_mode=True)

        # Add multiple orders of different types
        orders = [
            OrderRecord(
                id=7,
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
                id=8,
                target_time=datetime.datetime(2023, 1, 1, 10, 0),
                duration_type=DurationType.HOUR,
                participant=sample_market_participant,
                price=90.0,
                quantity=160.0,
                order_type=OrderType.SELL,
                execution_condition=ExecutionCondition.ICEBERG,
                validity_condition=ValidityCondition.GTD,
                reduced_quantity=80.0,
                peak_price_delta=None,
                submission_time=datetime.datetime(2023, 1, 1, 9, 10),
            ),
        ]

        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)
        for order in orders:
            manager.process_new_order(order, clearing_time)
            self._check_consistency(manager)

        # Check consistency after adding multiple orders
        self._check_consistency(manager)

        # Remove entire regular order (id=7)
        manager.remove_order(7)
        self._check_consistency(manager)

        # Final state should be consistent
        assert len(manager.active_orders) == 1  # Only iceberg order remaining
        assert 8 in manager.active_orders
        assert 7 not in manager.active_orders


class TestOrderBookValidation:
    """Test cases for order book integrity validation."""

    def test_valid_order_book_passes_validation(self) -> None:
        """Test that valid order book (buy price < sell price) passes validation."""
        manager = OrderBookManager(is_operator_mode=False)
        target_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create buy order at lower price
        buy_order = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=90.0,  # Buy at 90
            quantity=100.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create sell order at higher price
        sell_order = OrderOnBook(
            chunk_id=2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=95.0,  # Sell at 95
            quantity=100.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Add orders using the proper internal method
        manager._add_to_sorted_order_book(buy_order)
        manager.order_book[buy_order.chunk_id] = buy_order
        manager._add_to_sorted_order_book(sell_order)
        manager.order_book[sell_order.chunk_id] = sell_order

        # Should not raise any exception
        manager.validate_order_book_integrity()

    def test_invalid_order_book_fails_validation(self) -> None:
        """Test that invalid order book (buy price >= sell price) fails validation."""
        manager = OrderBookManager(is_operator_mode=False)
        target_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create buy order at higher price
        buy_order = OrderOnBook(
            chunk_id=3,
            original_id=3,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=100.0,  # Buy at 100
            quantity=100.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create sell order at lower price
        sell_order = OrderOnBook(
            chunk_id=4,
            original_id=4,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=95.0,  # Sell at 95 (< 100)
            quantity=100.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Add orders using the proper internal method
        manager._add_to_sorted_order_book(buy_order)
        manager.order_book[buy_order.chunk_id] = buy_order
        manager._add_to_sorted_order_book(sell_order)
        manager.order_book[sell_order.chunk_id] = sell_order

        # Should raise ValueError
        with pytest.raises(ValueError, match="Order book integrity violation"):
            manager.validate_order_book_integrity()

    def test_empty_order_book_passes_validation(self) -> None:
        """Test that empty order book passes validation."""
        manager = OrderBookManager(is_operator_mode=False)

        # Should not raise any exception
        manager.validate_order_book_integrity()

    def test_single_side_order_book_passes_validation(self) -> None:
        """Test that order book with only buy or only sell orders passes validation."""
        manager = OrderBookManager(is_operator_mode=False)
        target_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Only buy orders
        buy_order = OrderOnBook(
            chunk_id=5,
            original_id=5,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=90.0,
            quantity=100.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Add buy order using the proper internal method
        manager._add_to_sorted_order_book(buy_order)
        manager.order_book[buy_order.chunk_id] = buy_order

        # Should not raise any exception
        manager.validate_order_book_integrity()

        # Clear and test with only sell orders
        manager.order_book_buy.clear()
        manager.order_book.clear()

        sell_order = OrderOnBook(
            chunk_id=6,
            original_id=6,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=95.0,
            quantity=100.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Add sell order using the proper internal method
        manager._add_to_sorted_order_book(sell_order)
        manager.order_book[sell_order.chunk_id] = sell_order

        # Should not raise any exception
        manager.validate_order_book_integrity()


@pytest.fixture
def order_book_manager() -> OrderBookManager:
    """Create an OrderBookManager for testing."""
    return OrderBookManager(is_operator_mode=False)


@pytest.fixture
def operator_mode_manager() -> OrderBookManager:
    """Create an OrderBookManager in operator mode for testing."""
    return OrderBookManager(is_operator_mode=True)


class TestSingleOrderClearing:
    """Test cases for single-order clearing functionality."""

    def test_simple_buy_sell_match(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test basic buy/sell order matching."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create sell order first
        sell_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=50.0,
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create matching buy order
        buy_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,
            quantity=30.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process sell order first (no match)
        trades1 = order_book_manager.process_new_order(sell_order, clearing_time)
        assert len(trades1) == 0

        # Process buy order (should match)
        trades2 = order_book_manager.process_new_order(buy_order, clearing_time)
        assert len(trades2) == 1

        trade = trades2[0]
        assert trade.quantity == 30.0
        assert trade.price == 90.0  # Sell order price (continuous trading)
        assert trade.buy_order.original_id == 2
        assert trade.sell_order.original_id == 1

    def test_no_match_price_gap(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test orders that don't match due to price gap."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create high-priced sell order
        sell_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,  # High sell price
            quantity=50.0,
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create low-priced buy order
        buy_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=80.0,  # Low buy price
            quantity=30.0,
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process both orders (no match expected)
        trades1 = order_book_manager.process_new_order(sell_order, clearing_time)
        trades2 = order_book_manager.process_new_order(buy_order, clearing_time)

        assert len(trades1) == 0
        assert len(trades2) == 0

    def test_fok_order_success(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test FOK order that can be completely filled."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create sell order with sufficient quantity
        sell_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=100.0,  # More than FOK needs
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create FOK buy order
        fok_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,
            quantity=80.0,  # Can be filled by sell order
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.FOK,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process orders
        trades1 = order_book_manager.process_new_order(sell_order, clearing_time)
        trades2 = order_book_manager.process_new_order(fok_order, clearing_time)

        assert len(trades1) == 0
        assert len(trades2) == 1

        trade = trades2[0]
        assert trade.quantity == 80.0  # Full FOK quantity
        assert trade.price == 90.0

    def test_fok_order_cancellation(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test FOK order that cannot be completely filled - should be cancelled."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create sell order with insufficient quantity
        sell_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=50.0,  # Less than FOK needs
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create FOK buy order that needs more
        fok_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,
            quantity=80.0,  # More than sell order can provide
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.FOK,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process orders
        trades1 = order_book_manager.process_new_order(sell_order, clearing_time)
        trades2 = order_book_manager.process_new_order(fok_order, clearing_time)

        assert len(trades1) == 0
        assert len(trades2) == 0  # FOK cancelled

    def test_ioc_order_partial_fill(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test IOC order with partial fill - remainder should be cancelled."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create sell order with partial quantity
        sell_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=50.0,  # Less than IOC total
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create IOC buy order
        ioc_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,
            quantity=80.0,  # More than sell order
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.IOC,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process orders
        trades1 = order_book_manager.process_new_order(sell_order, clearing_time)
        trades2 = order_book_manager.process_new_order(ioc_order, clearing_time)

        assert len(trades1) == 0
        assert len(trades2) == 1

        trade = trades2[0]
        assert trade.quantity == 50.0  # Partial fill only
        assert trade.price == 90.0

    def test_iceberg_order_basic(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test basic iceberg order functionality."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create buy order that will match iceberg
        buy_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,
            quantity=80.0,  # Matches one iceberg chunk
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.NONE,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create iceberg sell order
        iceberg_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=200.0,  # Total iceberg quantity
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.ICEBERG,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=80.0,  # Each chunk is 80 units
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process buy order first
        trades1 = order_book_manager.process_new_order(buy_order, clearing_time)
        assert len(trades1) == 0

        # Process iceberg order (should match with buy order)
        trades2 = order_book_manager.process_new_order(iceberg_order, clearing_time)
        assert len(trades2) == 1

        trade = trades2[0]
        assert trade.quantity == 80.0
        assert trade.price == 100.0  # Resting buy order price (continuous trading)

    def test_fok_with_iceberg_success(
        self, order_book_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test FOK order that can be filled using iceberg capacity."""
        target_time = datetime.datetime(2023, 1, 1, 10, 0)
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create iceberg sell order with sufficient total capacity
        iceberg_order = OrderRecord(
            id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=90.0,
            quantity=200.0,  # Total capacity (enough for FOK)
            order_type=OrderType.SELL,
            execution_condition=ExecutionCondition.ICEBERG,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=80.0,  # Each chunk is 80 units
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        # Create FOK buy order needing multiple chunks
        fok_order = OrderRecord(
            id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            participant=sample_market_participant,
            price=100.0,
            quantity=150.0,  # Needs ~2 iceberg chunks
            order_type=OrderType.BUY,
            execution_condition=ExecutionCondition.FOK,
            validity_condition=ValidityCondition.GTD,
            reduced_quantity=None,
            peak_price_delta=None,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Process iceberg order first
        trades1 = order_book_manager.process_new_order(iceberg_order, clearing_time)
        assert len(trades1) == 0

        # Process FOK order (should succeed because iceberg has enough total capacity)
        trades2 = order_book_manager.process_new_order(fok_order, clearing_time)
        assert len(trades2) > 0

        total_traded = sum(trade.quantity for trade in trades2)
        assert total_traded == 150.0  # Full FOK quantity filled


@pytest.fixture
def sample_buy_chunk() -> OrderOnBook:
    """Create a sample buy order chunk."""
    return OrderOnBook(
        chunk_id=-1,  # Use negative ID to avoid conflicts
        original_id=1,
        target_time=datetime.datetime(2023, 1, 1, 10, 0),
        duration_type=DurationType.HOUR,
        price=100.0,
        quantity=50.0,
        order_type=OrderType.BUY,
        submission_time=datetime.datetime(2023, 1, 1, 9, 0),
    )


@pytest.fixture
def sample_sell_chunk() -> OrderOnBook:
    """Create a sample sell order chunk."""
    return OrderOnBook(
        chunk_id=-2,  # Use negative ID to avoid conflicts
        original_id=2,
        target_time=datetime.datetime(2023, 1, 1, 10, 0),
        duration_type=DurationType.HOUR,
        price=90.0,
        quantity=30.0,
        order_type=OrderType.SELL,
        submission_time=datetime.datetime(2023, 1, 1, 9, 5),
    )


class TestCanMatchOrders:
    """Test cases for _can_match_orders function."""

    def test_buy_sell_compatible_price(
        self, sample_buy_chunk: OrderOnBook, sample_sell_chunk: OrderOnBook
    ) -> None:
        """Test buy/sell orders with compatible prices (can match)."""
        # Buy at 100, sell at 90 -> should match
        assert _can_match_orders(sample_buy_chunk, sample_sell_chunk) is True

    def test_sell_buy_compatible_price(
        self, sample_buy_chunk: OrderOnBook, sample_sell_chunk: OrderOnBook
    ) -> None:
        """Test sell/buy orders with compatible prices (can match)."""
        # Sell at 90, buy at 100 -> should match
        assert _can_match_orders(sample_sell_chunk, sample_buy_chunk) is True

    def test_buy_sell_incompatible_price(
        self, sample_buy_chunk: OrderOnBook, sample_sell_chunk: OrderOnBook
    ) -> None:
        """Test buy/sell orders with incompatible prices (cannot match)."""
        # Lower buy price than sell price - create new chunk with lower price
        buy_chunk_low = OrderOnBook(
            chunk_id=-5,
            original_id=5,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            price=80.0,  # Buy at 80, sell at 90 -> cannot match
            quantity=50.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )
        assert _can_match_orders(buy_chunk_low, sample_sell_chunk) is False

    def test_negative_prices(self) -> None:
        """Test matching with negative prices (common in electricity markets)."""
        buy_negative = OrderOnBook(
            chunk_id=-3,
            original_id=3,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            price=-1.0,  # Willing to pay -1.0 (receive 1.0)
            quantity=50.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        )

        sell_negative = OrderOnBook(
            chunk_id=-4,
            original_id=4,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            price=-5.0,  # Willing to sell at -5.0 (pay 5.0)
            quantity=30.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        )

        # Buy at -1.0, sell at -5.0 -> should match (-1.0 >= -5.0)
        assert _can_match_orders(buy_negative, sell_negative) is True


class TestCreateTradeBetweenChunks:
    """Test cases for _create_trade_between_chunks function."""

    def test_buy_sell_trade_new_chunk_is_buy(
        self,
        sample_buy_chunk: OrderOnBook,
        sample_sell_chunk: OrderOnBook,
        sample_buyer_participant: MarketParticipant,
        sample_seller_participant: MarketParticipant,
    ) -> None:
        """Test creating trade when new chunk is buy order."""
        trade_time = datetime.datetime(2023, 1, 1, 10, 0)
        quantity = 25.0

        trade = _create_trade_between_chunks(
            sample_buy_chunk,
            sample_sell_chunk,
            quantity,
            trade_time,
            sample_buyer_participant,
            sample_seller_participant,
            current_chunk_is_new=True,
        )

        assert trade.buy_order == sample_buy_chunk
        assert trade.sell_order == sample_sell_chunk
        assert trade.quantity == quantity
        assert trade.trade_time == trade_time
        assert trade.buyer == sample_buyer_participant
        assert trade.seller == sample_seller_participant
        # Resting order (sell) price should be used
        assert trade.price == sample_sell_chunk.price

    def test_sell_buy_trade_new_chunk_is_sell(
        self,
        sample_buy_chunk: OrderOnBook,
        sample_sell_chunk: OrderOnBook,
        sample_buyer_participant: MarketParticipant,
        sample_seller_participant: MarketParticipant,
    ) -> None:
        """Test creating trade when new chunk is sell order."""
        trade_time = datetime.datetime(2023, 1, 1, 10, 15)
        quantity = 20.0

        trade = _create_trade_between_chunks(
            sample_sell_chunk,
            sample_buy_chunk,
            quantity,
            trade_time,
            sample_buyer_participant,
            sample_seller_participant,
            current_chunk_is_new=True,
        )

        assert trade.buy_order == sample_buy_chunk
        assert trade.sell_order == sample_sell_chunk
        assert trade.quantity == quantity
        assert trade.trade_time == trade_time
        assert trade.buyer == sample_buyer_participant
        assert trade.seller == sample_seller_participant
        # Resting order (buy) price should be used
        assert trade.price == sample_buy_chunk.price

    def test_trade_resting_order_pricing(
        self,
        sample_buy_chunk: OrderOnBook,
        sample_sell_chunk: OrderOnBook,
        sample_buyer_participant: MarketParticipant,
        sample_seller_participant: MarketParticipant,
    ) -> None:
        """Test that resting order price is always used."""
        trade_time = datetime.datetime(2023, 1, 1, 10, 30)
        quantity = 15.0

        # When first chunk is new (resting = second chunk)
        trade1 = _create_trade_between_chunks(
            sample_buy_chunk,
            sample_sell_chunk,
            quantity,
            trade_time,
            sample_buyer_participant,
            sample_seller_participant,
            current_chunk_is_new=True,
        )
        assert trade1.price == sample_sell_chunk.price  # Resting sell order price
        assert trade1.buyer == sample_buyer_participant
        assert trade1.seller == sample_seller_participant

        # When first chunk is resting (current_chunk_is_new=False)
        trade2 = _create_trade_between_chunks(
            sample_buy_chunk,
            sample_sell_chunk,
            quantity,
            trade_time,
            sample_buyer_participant,
            sample_seller_participant,
            current_chunk_is_new=False,
        )
        assert trade2.price == sample_buy_chunk.price  # Resting buy order price
        assert trade2.buyer == sample_buyer_participant
        assert trade2.seller == sample_seller_participant
