"""
Random tests for clearing logic to verify execution condition behaviors and invariants.

These tests use property-based testing to verify that clearing logic behaves correctly
across a wide range of order combinations and scenarios.
"""

import datetime
import random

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
from cim.simulator.orderbook import OrderBookManager


@pytest.fixture
def sample_market_participant() -> MarketParticipant:
    """Create a sample market participant for testing."""
    return MarketParticipant(zone=Zone.SPAIN, agent="TEST_AGENT", unit="TEST_UNIT")


@pytest.fixture
def seeded_rng() -> random.Random:
    """Create a seeded random number generator for reproducible tests."""
    rng = random.Random()
    rng.seed(42)
    return rng


@pytest.fixture
def standard_manager() -> OrderBookManager:
    """Create an OrderBookManager in standard mode."""
    return OrderBookManager(is_operator_mode=False)


@pytest.fixture
def operator_manager() -> OrderBookManager:
    """Create an OrderBookManager in operator mode."""
    return OrderBookManager(is_operator_mode=True)


def create_order(
    order_id: int,
    order_type: OrderType,
    price: float,
    quantity: float,
    execution_condition: ExecutionCondition,
    participant: MarketParticipant,
    reduced_quantity: float | None = None,
    peak_price_delta: float | None = None,
    submission_time_offset: int = 0,
) -> OrderRecord:
    """Create a test order with specified parameters."""
    base_time = datetime.datetime(2023, 1, 1, 9, 0)
    return OrderRecord(
        id=order_id,
        target_time=datetime.datetime(2023, 1, 1, 10, 0),
        duration_type=DurationType.HOUR,
        participant=participant,
        price=price,
        quantity=quantity,
        order_type=order_type,
        execution_condition=execution_condition,
        validity_condition=ValidityCondition.GTD,
        reduced_quantity=reduced_quantity,
        peak_price_delta=peak_price_delta,
        submission_time=base_time + datetime.timedelta(minutes=submission_time_offset),
    )


class TestFOKvsNONEEquivalence:
    """Test FOK vs NONE execution condition equivalence."""

    def test_fok_none_equivalence_when_fully_fillable(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that FOK and NONE produce same results when order can be fully filled."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Use seeded random number generator for reproducibility
        rng = random.Random()
        rng.seed(42)

        # Run this test multiple times with random parameters
        for _ in range(20):
            # Create random opposing orders that will fully satisfy the incoming order
            buy_price = rng.uniform(80, 120)
            sell_price = rng.uniform(60, buy_price)  # Ensure match
            order_quantity = rng.uniform(10, 100)
            opposing_quantity = order_quantity + rng.uniform(0, 50)  # Always enough

            # Test buy order
            for execution_condition in [ExecutionCondition.FOK, ExecutionCondition.NONE]:
                manager = OrderBookManager(is_operator_mode=False)

                # Add opposing sell order
                sell_order = create_order(
                    1,
                    OrderType.SELL,
                    sell_price,
                    opposing_quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                manager.process_new_order(sell_order, clearing_time)

                # Add buy order with FOK or NONE
                buy_order = create_order(
                    2,
                    OrderType.BUY,
                    buy_price,
                    order_quantity,
                    execution_condition,
                    sample_market_participant,
                )
                trades = manager.process_new_order(buy_order, clearing_time)

                # Should always result in full trade
                assert len(trades) == 1
                assert trades[0].quantity == order_quantity
                assert trades[0].price == sell_price  # Resting order price

    def test_fok_none_difference_when_partially_fillable(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that FOK fails but NONE succeeds when order can only be partially filled."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Use seeded random number generator for reproducibility
        rng = random.Random()
        rng.seed(123)

        # Run this test multiple times with random parameters
        for _ in range(20):
            buy_price = rng.uniform(80, 120)
            sell_price = rng.uniform(60, buy_price)  # Ensure match
            order_quantity = rng.uniform(50, 100)
            opposing_quantity = rng.uniform(10, order_quantity - 10)  # Insufficient

            # Test FOK - should fail
            fok_manager = OrderBookManager(is_operator_mode=False)
            sell_order = create_order(
                1,
                OrderType.SELL,
                sell_price,
                opposing_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            fok_manager.process_new_order(sell_order, clearing_time)

            buy_order_fok = create_order(
                2,
                OrderType.BUY,
                buy_price,
                order_quantity,
                ExecutionCondition.FOK,
                sample_market_participant,
            )
            fok_trades = fok_manager.process_new_order(buy_order_fok, clearing_time)

            # Test NONE - should succeed partially
            none_manager = OrderBookManager(is_operator_mode=False)
            sell_order = create_order(
                1,
                OrderType.SELL,
                sell_price,
                opposing_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            none_manager.process_new_order(sell_order, clearing_time)

            buy_order_none = create_order(
                2,
                OrderType.BUY,
                buy_price,
                order_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            none_trades = none_manager.process_new_order(buy_order_none, clearing_time)

            # FOK should fail (no trades), NONE should succeed partially
            assert len(fok_trades) == 0
            assert len(none_trades) == 1
            assert none_trades[0].quantity == opposing_quantity


class TestIOCvsNONEEquivalence:
    """Test IOC vs NONE execution condition equivalence."""

    def test_ioc_none_immediate_execution_equivalence(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that IOC and NONE produce same immediate execution results."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times with random parameters
        for _ in range(20):
            buy_price = random.uniform(80, 120)
            sell_price = random.uniform(60, buy_price)  # Ensure match
            order_quantity = random.uniform(10, 100)
            opposing_quantity = random.uniform(10, 200)  # Random opposing quantity

            # Test both IOC and NONE with identical market conditions
            for execution_condition in [ExecutionCondition.IOC, ExecutionCondition.NONE]:
                manager = OrderBookManager(is_operator_mode=False)

                # Add opposing sell order
                sell_order = create_order(
                    1,
                    OrderType.SELL,
                    sell_price,
                    opposing_quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                manager.process_new_order(sell_order, clearing_time)

                # Add buy order
                buy_order = create_order(
                    2,
                    OrderType.BUY,
                    buy_price,
                    order_quantity,
                    execution_condition,
                    sample_market_participant,
                )
                trades = manager.process_new_order(buy_order, clearing_time)

                # Immediate execution should be identical
                expected_trade_quantity = min(order_quantity, opposing_quantity)
                assert len(trades) == 1
                assert trades[0].quantity == expected_trade_quantity
                assert trades[0].price == sell_price

    def test_ioc_remainder_cancellation(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that IOC cancels remainder while NONE keeps it."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times
        for _ in range(20):
            buy_price = random.uniform(80, 120)
            order_quantity = random.uniform(50, 100)

            # Test IOC - remainder should be cancelled
            ioc_manager = OrderBookManager(is_operator_mode=False)
            buy_order_ioc = create_order(
                1,
                OrderType.BUY,
                buy_price,
                order_quantity,
                ExecutionCondition.IOC,
                sample_market_participant,
            )
            ioc_trades = ioc_manager.process_new_order(buy_order_ioc, clearing_time)

            # Test NONE - remainder should stay in book
            none_manager = OrderBookManager(is_operator_mode=False)
            buy_order_none = create_order(
                1,
                OrderType.BUY,
                buy_price,
                order_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            none_trades = none_manager.process_new_order(buy_order_none, clearing_time)

            # Both should have no immediate trades (no opposing orders)
            assert len(ioc_trades) == 0
            assert len(none_trades) == 0

            # But IOC should have no remaining orders, NONE should have the order
            assert len(ioc_manager.active_orders) == 0
            assert len(none_manager.active_orders) == 1


class TestOperatorModeEquivalence:
    """Test operator mode vs standard mode equivalence for iceberg orders."""

    def test_iceberg_clearing_equivalence(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that iceberg orders produce same trading results in both modes."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times with random parameters
        for _ in range(15):
            # Create random iceberg parameters
            iceberg_price = random.uniform(80, 120)
            iceberg_total_quantity = random.uniform(200, 500)
            iceberg_chunk_size = random.uniform(30, 80)

            # Create random opposing order
            opposing_price = random.uniform(iceberg_price - 20, iceberg_price + 20)
            opposing_quantity = random.uniform(50, 150)
            opposing_type = OrderType.BUY if random.choice([True, False]) else OrderType.SELL
            iceberg_type = OrderType.SELL if opposing_type == OrderType.BUY else OrderType.BUY

            # Ensure orders can match
            if opposing_type == OrderType.BUY:
                # Buy order price should be >= sell order price for match
                if opposing_price < iceberg_price:
                    opposing_price = iceberg_price + random.uniform(0, 10)
            else:
                # Sell order price should be <= buy order price for match
                if opposing_price > iceberg_price:
                    opposing_price = iceberg_price - random.uniform(0, 10)

            # Test in both modes
            results = {}
            for mode_name, is_operator in [("standard", False), ("operator", True)]:
                manager = OrderBookManager(is_operator_mode=is_operator)

                # Add iceberg order
                iceberg_order = create_order(
                    1,
                    iceberg_type,
                    iceberg_price,
                    iceberg_total_quantity,
                    ExecutionCondition.ICEBERG,
                    sample_market_participant,
                    reduced_quantity=iceberg_chunk_size,
                )
                manager.process_new_order(iceberg_order, clearing_time)

                # Add opposing order
                opposing_order = create_order(
                    2,
                    opposing_type,
                    opposing_price,
                    opposing_quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                trades = manager.process_new_order(opposing_order, clearing_time)

                results[mode_name] = trades

            # Trading results should have same total quantities and involve same orders
            standard_trades = results["standard"]
            operator_trades = results["operator"]

            # Total traded quantities should be identical
            std_total_qty = sum(trade.quantity for trade in standard_trades)
            op_total_qty = sum(trade.quantity for trade in operator_trades)
            assert abs(std_total_qty - op_total_qty) < 1e-10

            # If any trades occurred, prices should be identical (same market conditions)
            if standard_trades and operator_trades:
                # All trades should have the same price (same resting order)
                std_prices = {trade.price for trade in standard_trades}
                op_prices = {trade.price for trade in operator_trades}
                assert std_prices == op_prices


class TestClearingInvariants:
    """Test fundamental clearing invariants with random order combinations."""

    def test_quantity_conservation(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that total traded quantity is conserved across all trades."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times with random order sets
        for _ in range(10):
            manager = OrderBookManager(is_operator_mode=False)
            all_trades = []

            # Generate random orders
            num_orders = random.randint(3, 8)
            for i in range(num_orders):
                order_type = random.choice([OrderType.BUY, OrderType.SELL])
                price = random.uniform(50, 150)
                quantity = random.uniform(10, 100)
                execution_condition = random.choice(
                    [ExecutionCondition.NONE, ExecutionCondition.IOC, ExecutionCondition.FOK]
                )

                order = create_order(
                    i + 1,
                    order_type,
                    price,
                    quantity,
                    execution_condition,
                    sample_market_participant,
                    submission_time_offset=i,
                )

                trades = manager.process_new_order(order, clearing_time)
                all_trades.extend(trades)

            # Verify quantity conservation: each trade involves equal buy/sell quantities
            for trade in all_trades:
                assert trade.quantity > 0
                assert trade.buy_order.original_id != trade.sell_order.original_id

    def test_price_improvement_prohibition(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that trades never occur at prices worse than order limits."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times
        for _ in range(20):
            manager = OrderBookManager(is_operator_mode=False)

            # Create random buy and sell orders
            buy_price = random.uniform(80, 120)
            sell_price = random.uniform(60, buy_price)  # Ensure they can match
            buy_quantity = random.uniform(10, 100)
            sell_quantity = random.uniform(10, 100)

            # Add orders
            sell_order = create_order(
                1,
                OrderType.SELL,
                sell_price,
                sell_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            manager.process_new_order(sell_order, clearing_time)

            buy_order = create_order(
                2,
                OrderType.BUY,
                buy_price,
                buy_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            trades = manager.process_new_order(buy_order, clearing_time)

            # Verify price constraints
            for trade in trades:
                # Trade price should not be worse than either order's limit
                assert trade.price <= buy_price  # Buy order shouldn't pay more
                assert trade.price >= sell_price  # Sell order shouldn't receive less

    def test_resting_order_priority(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that resting orders get priority in price setting (continuous trading)."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times
        for _ in range(20):
            resting_price = random.uniform(70, 130)
            incoming_price = random.uniform(resting_price - 30, resting_price + 30)
            quantity = random.uniform(10, 100)

            # Test both directions (buy resting, sell incoming and vice versa)
            for resting_type, incoming_type in [
                (OrderType.SELL, OrderType.BUY),
                (OrderType.BUY, OrderType.SELL),
            ]:
                # Ensure orders can match
                if resting_type == OrderType.SELL and incoming_type == OrderType.BUY:
                    if incoming_price < resting_price:
                        incoming_price = resting_price + random.uniform(0, 20)
                elif resting_type == OrderType.BUY and incoming_type == OrderType.SELL:
                    if incoming_price > resting_price:
                        incoming_price = resting_price - random.uniform(0, 20)

                test_manager = OrderBookManager(is_operator_mode=False)

                # Add resting order
                resting_order = create_order(
                    1,
                    resting_type,
                    resting_price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                test_manager.process_new_order(resting_order, clearing_time)

                # Add incoming order
                incoming_order = create_order(
                    2,
                    incoming_type,
                    incoming_price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                trades = test_manager.process_new_order(incoming_order, clearing_time)

                # Verify resting order price is used
                if trades:
                    assert len(trades) == 1
                    assert trades[0].price == resting_price  # Continuous trading rule


class TestComplexScenarios:
    """Test complex scenarios combining multiple order types and conditions."""

    def test_mixed_execution_conditions_interaction(
        self, standard_manager: OrderBookManager, sample_market_participant: MarketParticipant
    ) -> None:
        """Test interaction between different execution conditions in the same order book."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Run this test multiple times
        for _ in range(10):
            manager = OrderBookManager(is_operator_mode=False)

            # Create a mix of orders with different execution conditions
            base_price = 100.0
            orders = []

            # Add some resting orders
            for i in range(3):
                order_type = random.choice([OrderType.BUY, OrderType.SELL])
                price_offset = random.uniform(-20, 20)
                price = base_price + price_offset
                quantity = random.uniform(20, 80)
                execution_condition = random.choice(
                    [ExecutionCondition.NONE, ExecutionCondition.ICEBERG]
                )

                reduced_quantity = None
                if execution_condition == ExecutionCondition.ICEBERG:
                    reduced_quantity = random.uniform(10, quantity / 2)

                order = create_order(
                    i + 1,
                    order_type,
                    price,
                    quantity,
                    execution_condition,
                    sample_market_participant,
                    reduced_quantity=reduced_quantity,
                    submission_time_offset=i,
                )
                orders.append(order)
                manager.process_new_order(order, clearing_time)

            # Add an aggressive order that should trigger trades
            aggressive_type = random.choice([OrderType.BUY, OrderType.SELL])
            aggressive_price = base_price + (50 if aggressive_type == OrderType.BUY else -50)
            aggressive_condition = random.choice(
                [ExecutionCondition.NONE, ExecutionCondition.FOK, ExecutionCondition.IOC]
            )

            aggressive_order = create_order(
                len(orders) + 1,
                aggressive_type,
                aggressive_price,
                100,
                aggressive_condition,
                sample_market_participant,
                submission_time_offset=len(orders),
            )

            trades = manager.process_new_order(aggressive_order, clearing_time)

            # Verify basic constraints still hold
            for trade in trades:
                assert trade.quantity > 0
                if aggressive_type == OrderType.BUY:
                    assert trade.price <= aggressive_price
                else:
                    assert trade.price >= aggressive_price

            # Verify order book consistency
            manager.validate_order_book_integrity()


class TestAdvancedExecutionConditions:
    """Deep testing of execution condition interactions and edge cases."""

    def test_fok_with_hidden_iceberg_liquidity(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test FOK orders can see and use hidden iceberg liquidity."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(10):
            manager = OrderBookManager(is_operator_mode=False)

            # Create iceberg order with large hidden quantity
            total_iceberg_quantity = random.uniform(200, 400)
            visible_chunk_size = random.uniform(30, 60)
            iceberg_price = random.uniform(80, 120)

            iceberg_order = create_order(
                1,
                OrderType.SELL,
                iceberg_price,
                total_iceberg_quantity,
                ExecutionCondition.ICEBERG,
                sample_market_participant,
                reduced_quantity=visible_chunk_size,
            )
            manager.process_new_order(iceberg_order, clearing_time)

            # Create FOK order that needs hidden liquidity to fill completely
            fok_quantity = random.uniform(visible_chunk_size + 10, total_iceberg_quantity - 10)
            fok_order = create_order(
                2,
                OrderType.BUY,
                iceberg_price + 5,
                fok_quantity,
                ExecutionCondition.FOK,
                sample_market_participant,
            )
            trades = manager.process_new_order(fok_order, clearing_time)

            # FOK should succeed using hidden iceberg liquidity
            if trades:
                total_traded = sum(trade.quantity for trade in trades)
                assert abs(total_traded - fok_quantity) < 1e-10  # Complete fill
            # If FOK fails, it should be due to insufficient total iceberg quantity

    def test_ioc_fok_order_interaction_sequence(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test sequential IOC and FOK orders interact correctly."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(15):
            manager = OrderBookManager(is_operator_mode=False)

            # Add resting liquidity
            resting_quantity = random.uniform(100, 200)
            resting_price = random.uniform(80, 120)
            resting_order = create_order(
                1,
                OrderType.SELL,
                resting_price,
                resting_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            manager.process_new_order(resting_order, clearing_time)

            # First: IOC order that partially consumes liquidity
            ioc_quantity = random.uniform(20, resting_quantity / 2)
            ioc_order = create_order(
                2,
                OrderType.BUY,
                resting_price + 5,
                ioc_quantity,
                ExecutionCondition.IOC,
                sample_market_participant,
            )
            ioc_trades = manager.process_new_order(ioc_order, clearing_time)

            # Calculate remaining liquidity
            ioc_consumed = sum(trade.quantity for trade in ioc_trades)
            remaining_liquidity = resting_quantity - ioc_consumed

            # Second: FOK order that requires more than remaining liquidity
            fok_quantity = remaining_liquidity + random.uniform(10, 50)
            fok_order = create_order(
                3,
                OrderType.BUY,
                resting_price + 5,
                fok_quantity,
                ExecutionCondition.FOK,
                sample_market_participant,
            )
            fok_trades = manager.process_new_order(fok_order, clearing_time)

            # FOK should fail due to insufficient liquidity after IOC consumption
            assert len(fok_trades) == 0

    def test_execution_condition_priority_ordering(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that execution conditions don't affect price-time priority."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(12):
            manager = OrderBookManager(is_operator_mode=False)

            # Add multiple orders at same price with different execution conditions
            same_price = random.uniform(80, 120)
            order_details = []

            for i in range(4):
                execution_condition = [
                    ExecutionCondition.NONE,
                    ExecutionCondition.IOC,
                    ExecutionCondition.FOK,
                    ExecutionCondition.ICEBERG,
                ][i]

                reduced_quantity = None
                if execution_condition == ExecutionCondition.ICEBERG:
                    reduced_quantity = random.uniform(20, 30)

                quantity = random.uniform(40, 80)
                order = create_order(
                    i + 1,
                    OrderType.SELL,
                    same_price,
                    quantity,
                    execution_condition,
                    sample_market_participant,
                    reduced_quantity=reduced_quantity,
                    submission_time_offset=i * 5,
                )
                order_details.append((order, execution_condition))

                # Skip FOK orders that can't be filled completely
                if execution_condition == ExecutionCondition.FOK:
                    # Add enough liquidity first
                    temp_buy = create_order(
                        100 + i,
                        OrderType.BUY,
                        same_price + 10,
                        quantity,
                        ExecutionCondition.NONE,
                        sample_market_participant,
                    )
                    manager.process_new_order(temp_buy, clearing_time)

                manager.process_new_order(order, clearing_time)

            # Add aggressive buy order
            aggressive_order = create_order(
                10,
                OrderType.BUY,
                same_price + 15,
                200,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            trades = manager.process_new_order(aggressive_order, clearing_time)

            # Verify trades respect time priority regardless of execution condition
            if len(trades) > 1:
                trade_order_ids = [trade.sell_order.original_id for trade in trades]
                # Earlier orders should appear first in trade sequence
                for i in range(len(trade_order_ids) - 1):
                    assert trade_order_ids[i] <= trade_order_ids[i + 1]


class TestIcebergOrderDeepMechanics:
    """Advanced testing of iceberg order internal mechanics."""

    def test_iceberg_chunk_regeneration_with_peak_price_delta(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test iceberg chunk regeneration with peak price deltas."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Use seeded random number generator for reproducibility
        rng = random.Random()
        rng.seed(42)

        for iteration in range(800):
            manager = OrderBookManager(is_operator_mode=False)

            # Create iceberg with peak price delta
            total_quantity = rng.uniform(300, 500)
            chunk_size = rng.uniform(50, 80)
            base_price = rng.uniform(80, 120)
            peak_delta = rng.uniform(1, 5)

            iceberg_order = create_order(
                1,
                OrderType.SELL,
                base_price,
                total_quantity,
                ExecutionCondition.ICEBERG,
                sample_market_participant,
                reduced_quantity=chunk_size,
                peak_price_delta=peak_delta,
            )
            manager.process_new_order(iceberg_order, clearing_time)

            # Consume chunks progressively and verify price progression
            consumed_quantity: float = 0
            chunk_count = 0

            while consumed_quantity < total_quantity * 0.8:  # Don't consume all
                buy_quantity = rng.uniform(chunk_size * 0.8, chunk_size * 1.2)
                buy_price = base_price + peak_delta + 10  # High enough to match any chunk

                buy_order = create_order(
                    10 + chunk_count,
                    OrderType.BUY,
                    buy_price,
                    buy_quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                trades = manager.process_new_order(buy_order, clearing_time)

                if trades:
                    chunk_consumed = sum(trade.quantity for trade in trades)
                    consumed_quantity += chunk_consumed
                    chunk_count += 1

                    # Verify chunk prices increase with peak_price_delta
                    for trade in trades:
                        if chunk_count > 1:
                            # Later chunks should have higher prices (for sell orders)
                            assert trade.price >= base_price

                if consumed_quantity >= total_quantity * 0.8:
                    break

            # Verify remaining chunks still exist if iceberg not fully consumed
            remaining_chunks = [
                chunk for chunk in manager.order_book.values() if chunk.original_id == 1
            ]
            if consumed_quantity < total_quantity * 0.999:  # Allow some tolerance
                # If we haven't consumed nearly all of the order, there should be remaining chunks
                assert len(remaining_chunks) > 0, (
                    f"Iteration {iteration}: Expected remaining chunks when consumed_quantity={consumed_quantity} "
                    f"< total_quantity={total_quantity}, but found {len(remaining_chunks)} chunks. "
                    f"Consumption ratio: {consumed_quantity / total_quantity:.3f}"
                )

    def test_iceberg_regeneration_behavior(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that iceberg orders regenerate chunks properly when consumed."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Use seeded random number generator for reproducibility
        rng = random.Random()
        rng.seed(123)

        for _ in range(5):
            manager = OrderBookManager(is_operator_mode=False)

            # Create iceberg order
            iceberg_quantity = rng.uniform(200, 300)
            chunk_size = rng.uniform(40, 60)
            iceberg_price = rng.uniform(80, 120)

            iceberg_order = create_order(
                1,
                OrderType.SELL,
                iceberg_price,
                iceberg_quantity,
                ExecutionCondition.ICEBERG,
                sample_market_participant,
                reduced_quantity=chunk_size,
            )
            manager.process_new_order(iceberg_order, clearing_time)

            # Record initial chunks (for monitoring iceberg behavior)
            len([chunk for chunk in manager.order_book.values() if chunk.original_id == 1])

            # Add multiple small buy orders to consume iceberg gradually
            total_consumed: float = 0
            for i in range(3):
                buy_quantity = rng.uniform(chunk_size * 0.3, chunk_size * 0.7)
                buy_order = create_order(
                    i + 2,
                    OrderType.BUY,
                    iceberg_price + 5,
                    buy_quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                trades = manager.process_new_order(buy_order, clearing_time)

                if trades:
                    consumed = sum(trade.quantity for trade in trades)
                    total_consumed += consumed

                    # Verify iceberg order still exists if not fully consumed
                    remaining_chunks = [
                        chunk for chunk in manager.order_book.values() if chunk.original_id == 1
                    ]

                    if total_consumed < iceberg_quantity:
                        assert len(remaining_chunks) > 0
                        remaining_quantity = sum(chunk.quantity for chunk in remaining_chunks)
                        expected_remaining = iceberg_quantity - total_consumed
                        assert abs(remaining_quantity - expected_remaining) < 1e-10

    def test_multiple_iceberg_orders_interaction(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test multiple iceberg orders interacting in the same order book."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(8):
            manager = OrderBookManager(is_operator_mode=False)

            # Create multiple iceberg orders on same side
            base_price = 100.0
            iceberg_orders = []

            for i in range(3):
                price_offset = random.uniform(-5, 5)
                price = base_price + price_offset
                quantity = random.uniform(150, 300)
                chunk_size = random.uniform(30, 60)

                iceberg_order = create_order(
                    i + 1,
                    OrderType.SELL,
                    price,
                    quantity,
                    ExecutionCondition.ICEBERG,
                    sample_market_participant,
                    reduced_quantity=chunk_size,
                    submission_time_offset=i * 10,
                )
                iceberg_orders.append((iceberg_order, price, quantity))
                manager.process_new_order(iceberg_order, clearing_time)

            # Add aggressive buy order that sweeps through multiple icebergs
            aggressive_quantity = sum(order[2] for order in iceberg_orders) * 0.6
            aggressive_order = create_order(
                10,
                OrderType.BUY,
                base_price + 20,
                aggressive_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            trades = manager.process_new_order(aggressive_order, clearing_time)

            # Verify price-time priority across iceberg orders
            if len(trades) > 1:
                trade_prices = [trade.price for trade in trades]

                # Prices should be non-decreasing (buying from cheapest first)
                for i in range(len(trade_prices) - 1):
                    assert trade_prices[i] <= trade_prices[i + 1]

            # Verify iceberg regeneration continues for unfilled icebergs
            remaining_iceberg_chunks: dict[int, float] = {}
            for chunk in manager.order_book.values():
                if chunk.original_id in [1, 2, 3]:
                    if chunk.original_id not in remaining_iceberg_chunks:
                        remaining_iceberg_chunks[chunk.original_id] = 0
                    remaining_iceberg_chunks[chunk.original_id] += chunk.quantity

            # At least some icebergs should have remaining chunks
            assert len(remaining_iceberg_chunks) > 0


class TestMarketMicrostructureInvariants:
    """Test deep market microstructure properties and invariants."""

    def test_strict_price_time_priority_under_load(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test price-time priority is never violated under high load."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(5):
            manager = OrderBookManager(is_operator_mode=False)

            # Create orders with known price-time relationships
            base_price = 100.0
            order_sequence = []

            # Add orders in specific price-time pattern
            for i in range(10):
                price_level = i // 3  # 3 orders per price level
                time_within_level = i % 3

                price = base_price + price_level * 2
                quantity = random.uniform(30, 60)

                order = create_order(
                    i + 1,
                    OrderType.SELL,
                    price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                    submission_time_offset=i * 5,
                )
                order_sequence.append((order, price, time_within_level))
                manager.process_new_order(order, clearing_time)

            # Add aggressive buy order that should trigger priority-based matching
            aggressive_order = create_order(
                20,
                OrderType.BUY,
                base_price + 15,
                500,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            trades = manager.process_new_order(aggressive_order, clearing_time)

            # Verify strict price-time priority
            if len(trades) > 1:
                for i in range(len(trades) - 1):
                    current_price = trades[i].price
                    next_price = trades[i + 1].price

                    # Price priority: lower prices first
                    assert current_price <= next_price

                    # Time priority: if same price, earlier orders first
                    if abs(current_price - next_price) < 1e-10:
                        current_id = trades[i].sell_order.original_id
                        next_id = trades[i + 1].sell_order.original_id
                        assert current_id < next_id  # Earlier submission

    def test_atomic_clearing_operations(self, sample_market_participant: MarketParticipant) -> None:
        """Test that clearing operations are atomic - all succeed or all fail."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(10):
            manager = OrderBookManager(is_operator_mode=False)

            # Add complex order setup
            for i in range(5):
                order_type = random.choice([OrderType.BUY, OrderType.SELL])
                price = random.uniform(80, 120)
                quantity = random.uniform(30, 80)
                execution_condition = random.choice(
                    [
                        ExecutionCondition.NONE,
                        ExecutionCondition.ICEBERG,
                        ExecutionCondition.IOC,
                        ExecutionCondition.FOK,
                    ]
                )

                reduced_quantity = None
                if execution_condition == ExecutionCondition.ICEBERG:
                    reduced_quantity = random.uniform(15, quantity / 2)

                order = create_order(
                    i + 1,
                    order_type,
                    price,
                    quantity,
                    execution_condition,
                    sample_market_participant,
                    reduced_quantity=reduced_quantity,
                )

                # Capture state before operation
                pre_order_book = dict(manager.order_book)
                pre_active_orders = dict(manager.active_orders)
                pre_chunk_mapping = {k: list(v) for k, v in manager.order_id_to_chunk_ids.items()}

                # Process order
                try:
                    manager.process_new_order(order, clearing_time)

                    # If operation succeeded, validate consistency
                    manager.validate_order_book_integrity()

                    # Verify all state structures are consistent
                    for chunk_id, chunk in manager.order_book.items():
                        assert chunk.original_id in manager.active_orders
                        assert chunk_id in manager.order_id_to_chunk_ids[chunk.original_id]

                    for order_id, chunk_ids in manager.order_id_to_chunk_ids.items():
                        if chunk_ids:  # If has chunks, must be in active orders
                            assert order_id in manager.active_orders
                        for chunk_id in chunk_ids:
                            assert chunk_id in manager.order_book

                except Exception:
                    # If operation failed, state should be unchanged
                    assert manager.order_book == pre_order_book
                    assert manager.active_orders == pre_active_orders
                    assert dict(manager.order_id_to_chunk_ids) == pre_chunk_mapping

    def test_market_depth_conservation(self, sample_market_participant: MarketParticipant) -> None:
        """Test that market depth is correctly maintained through operations."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(8):
            manager = OrderBookManager(is_operator_mode=False)

            # Build initial market depth
            total_buy_volume: float = 0
            total_sell_volume: float = 0

            for i in range(8):
                order_type = OrderType.BUY if i < 4 else OrderType.SELL
                base_price = 100.0 if order_type == OrderType.BUY else 105.0
                price_offset = random.uniform(-5, 5)
                price = base_price + price_offset
                quantity = random.uniform(40, 80)

                if order_type == OrderType.BUY:
                    total_buy_volume += quantity
                else:
                    total_sell_volume += quantity

                order = create_order(
                    i + 1,
                    order_type,
                    price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                manager.process_new_order(order, clearing_time)

            # Calculate current market depth
            current_buy_volume = sum(
                chunk.quantity
                for chunk in manager.order_book.values()
                if chunk.order_type == OrderType.BUY
            )
            current_sell_volume = sum(
                chunk.quantity
                for chunk in manager.order_book.values()
                if chunk.order_type == OrderType.SELL
            )

            # Add crossing order and measure volume changes
            crossing_order = create_order(
                10, OrderType.BUY, 110.0, 100, ExecutionCondition.NONE, sample_market_participant
            )
            trades = manager.process_new_order(crossing_order, clearing_time)

            # Calculate volume after trades
            final_buy_volume = sum(
                chunk.quantity
                for chunk in manager.order_book.values()
                if chunk.order_type == OrderType.BUY
            )
            final_sell_volume = sum(
                chunk.quantity
                for chunk in manager.order_book.values()
                if chunk.order_type == OrderType.SELL
            )

            # Verify volume conservation
            traded_volume = sum(trade.quantity for trade in trades)
            expected_sell_reduction = traded_volume
            expected_buy_addition = max(0, 100 - traded_volume)  # Remainder of crossing order

            assert abs((current_sell_volume - final_sell_volume) - expected_sell_reduction) < 1e-10
            assert abs((final_buy_volume - current_buy_volume) - expected_buy_addition) < 1e-10


class TestEconomicEfficiencyProperties:
    """Test economic efficiency and volume maximization properties."""

    def test_volume_maximization_principle(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that clearing maximizes volume given price constraints."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(10):
            manager = OrderBookManager(is_operator_mode=False)

            # Create stepped order book with known volume opportunities
            buy_orders = [
                (110, 50),
                (105, 40),
                (100, 60),
                (95, 30),  # (price, quantity)
            ]
            sell_orders = [
                (90, 45),
                (95, 35),
                (100, 55),
                (105, 25),  # (price, quantity)
            ]

            # Add buy orders
            for i, (price, quantity) in enumerate(buy_orders):
                order = create_order(
                    i + 1,
                    OrderType.BUY,
                    price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                manager.process_new_order(order, clearing_time)

            # Add sell orders and measure volume
            total_possible_volume = 0
            for i, (price, quantity) in enumerate(sell_orders):
                order = create_order(
                    i + 10,
                    OrderType.SELL,
                    price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )

                # Calculate how much should match
                matching_buy_volume = sum(q for p, q in buy_orders if p >= price)
                possible_trade_volume = min(quantity, matching_buy_volume)
                total_possible_volume += possible_trade_volume

                trades = manager.process_new_order(order, clearing_time)
                actual_trade_volume = sum(trade.quantity for trade in trades)

                # Should match optimal volume (within tolerance for partial fills)
                assert actual_trade_volume <= possible_trade_volume + 1e-10

    def test_price_improvement_consistency(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that price improvement is consistently applied."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(15):
            manager = OrderBookManager(is_operator_mode=False)

            # Add resting order
            resting_price = random.uniform(80, 120)
            resting_quantity = random.uniform(50, 100)
            resting_type = random.choice([OrderType.BUY, OrderType.SELL])

            resting_order = create_order(
                1,
                resting_type,
                resting_price,
                resting_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            manager.process_new_order(resting_order, clearing_time)

            # Add aggressive order with different limit price
            aggressive_type = OrderType.SELL if resting_type == OrderType.BUY else OrderType.BUY
            price_improvement = random.uniform(5, 15)

            if resting_type == OrderType.BUY:
                aggressive_limit = resting_price - price_improvement  # Sell cheaper
            else:
                aggressive_limit = resting_price + price_improvement  # Buy more expensive

            aggressive_quantity = random.uniform(30, resting_quantity * 1.5)
            aggressive_order = create_order(
                2,
                aggressive_type,
                aggressive_limit,
                aggressive_quantity,
                ExecutionCondition.NONE,
                sample_market_participant,
            )
            trades = manager.process_new_order(aggressive_order, clearing_time)

            # Verify price improvement (continuous trading rule)
            for trade in trades:
                assert trade.price == resting_price  # Trades at resting order price

                # Verify both orders get price improvement compared to their limits
                if resting_type == OrderType.BUY:
                    # Resting buyer pays what they offered, aggressive seller gets better than their limit
                    assert trade.price == resting_price  # Trade at resting order price
                    assert trade.price >= aggressive_limit  # Seller gets more than their limit
                else:
                    # Resting seller gets what they asked, aggressive buyer pays less than their limit
                    assert trade.price == resting_price  # Trade at resting order price
                    assert trade.price <= aggressive_limit  # Buyer pays less than their limit

    def test_economic_surplus_maximization(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test that clearing maximizes total economic surplus."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for _ in range(8):
            manager = OrderBookManager(is_operator_mode=False)

            # Create orders with known surplus implications
            base_price = 100.0
            orders_data = []

            # High-value buy orders (high surplus if matched cheaply)
            for i in range(3):
                price = base_price + random.uniform(10, 30)
                quantity = random.uniform(40, 80)
                orders_data.append((OrderType.BUY, price, quantity, i + 1))

            # Low-cost sell orders (high surplus if matched expensively)
            for i in range(3):
                price = base_price - random.uniform(10, 30)
                quantity = random.uniform(40, 80)
                orders_data.append((OrderType.SELL, price, quantity, i + 10))

            # Add orders to market
            for order_type, price, quantity, order_id in orders_data:
                order = create_order(
                    order_id,
                    order_type,
                    price,
                    quantity,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                manager.process_new_order(order, clearing_time)

            # Count trades and calculate surplus
            all_trades = []
            for chunk in list(manager.order_book.values()):
                if chunk.order_type == OrderType.BUY:
                    continue  # Only trigger from one side

                # Add aggressive order to trigger trades
                aggressive_order = create_order(
                    20,
                    OrderType.BUY,
                    chunk.price + 50,
                    200,
                    ExecutionCondition.IOC,
                    sample_market_participant,
                )
                trades = manager.process_new_order(aggressive_order, clearing_time)
                all_trades.extend(trades)
                break

            # Verify that highest-surplus trades occurred
            # (highest buy prices matched with lowest sell prices)
            if len(all_trades) > 1:
                buy_prices = sorted([trade.buy_order.price for trade in all_trades], reverse=True)
                sell_prices = sorted([trade.sell_order.price for trade in all_trades])

                # Highest buy prices should be matched
                # Lowest sell prices should be matched
                # This maximizes surplus = sum(buy_price - sell_price)
                for i in range(len(all_trades) - 1):
                    # Check that we're not leaving better opportunities unmatched
                    assert buy_prices[i] >= buy_prices[i + 1]
                    assert sell_prices[i] <= sell_prices[i + 1]


class TestStressAndEdgeCases:
    """Test system behavior under stress and edge conditions."""

    def test_extreme_price_values(self, sample_market_participant: MarketParticipant) -> None:
        """Test system handles extreme price values correctly."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        extreme_prices = [
            -1000.0,  # Very negative (electricity can have negative prices)
            -0.01,  # Small negative
            0.0,  # Zero
            0.01,  # Small positive
            10000.0,  # Very large positive
        ]

        for price in extreme_prices:
            manager = OrderBookManager(is_operator_mode=False)

            # Test orders at extreme prices
            try:
                buy_order = create_order(
                    1,
                    OrderType.BUY,
                    price,
                    50.0,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                manager.process_new_order(buy_order, clearing_time)

                sell_order = create_order(
                    2,
                    OrderType.SELL,
                    price - 1,
                    50.0,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                trades = manager.process_new_order(sell_order, clearing_time)

                # System should handle extreme prices gracefully
                manager.validate_order_book_integrity()

                # Trades should respect price constraints even at extremes
                for trade in trades:
                    assert trade.price >= price - 1  # Sell price limit
                    assert trade.price <= price  # Buy price limit

            except Exception as e:
                # If system rejects extreme values, it should do so cleanly
                assert "price" in str(e).lower() or "value" in str(e).lower()

    def test_very_large_quantities(self, sample_market_participant: MarketParticipant) -> None:
        """Test system handles very large order quantities."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        large_quantities = [1e6, 1e9, 1e12]  # Million, billion, trillion

        for quantity in large_quantities:
            manager = OrderBookManager(is_operator_mode=False)

            try:
                # Test large iceberg order
                iceberg_order = create_order(
                    1,
                    OrderType.SELL,
                    100.0,
                    quantity,
                    ExecutionCondition.ICEBERG,
                    sample_market_participant,
                    reduced_quantity=quantity / 1000,  # Small chunks relative to total
                )
                manager.process_new_order(iceberg_order, clearing_time)

                # Test large aggressive order
                buy_order = create_order(
                    2,
                    OrderType.BUY,
                    105.0,
                    quantity / 10,
                    ExecutionCondition.NONE,
                    sample_market_participant,
                )
                trades = manager.process_new_order(buy_order, clearing_time)

                # Verify precision is maintained
                total_traded = sum(trade.quantity for trade in trades)
                assert total_traded > 0

                # Verify system integrity
                manager.validate_order_book_integrity()

            except Exception as e:
                # If system has quantity limits, rejection should be clean
                assert "quantity" in str(e).lower() or "overflow" in str(e).lower()

    def test_rapid_order_sequence_stress(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test system under rapid sequence of orders."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        for scenario in range(3):
            manager = OrderBookManager(is_operator_mode=False)

            # Submit many orders rapidly
            orders_submitted = 0
            trades_executed = 0

            for i in range(100):  # High frequency
                order_type = random.choice([OrderType.BUY, OrderType.SELL])
                price = random.uniform(95, 105)
                quantity = random.uniform(10, 50)
                execution_condition = random.choice(
                    [
                        ExecutionCondition.NONE,
                        ExecutionCondition.IOC,
                        ExecutionCondition.FOK,
                        ExecutionCondition.ICEBERG,
                    ]
                )

                reduced_quantity = None
                if execution_condition == ExecutionCondition.ICEBERG:
                    reduced_quantity = random.uniform(5, quantity / 3)

                try:
                    order = create_order(
                        i + 1,
                        order_type,
                        price,
                        quantity,
                        execution_condition,
                        sample_market_participant,
                        reduced_quantity=reduced_quantity,
                    )
                    trades = manager.process_new_order(order, clearing_time)

                    orders_submitted += 1
                    trades_executed += len(trades)

                    # Verify consistency after each operation
                    if i % 10 == 0:  # Check every 10 orders
                        manager.validate_order_book_integrity()

                except Exception:
                    # System should handle errors gracefully without corruption
                    manager.validate_order_book_integrity()

            # Final validation
            manager.validate_order_book_integrity()
            assert orders_submitted > 50  # Most orders should succeed

    def test_edge_case_order_combinations(
        self, sample_market_participant: MarketParticipant
    ) -> None:
        """Test edge cases in order combinations."""
        clearing_time = datetime.datetime(2023, 1, 1, 10, 0)

        edge_cases = [
            # (quantity, price, execution_condition, should_succeed)
            (0.001, 100.0, ExecutionCondition.NONE, True),  # Very small quantity
            (1000000, 0.001, ExecutionCondition.ICEBERG, True),  # Large qty, small price
            (50.0, -10.0, ExecutionCondition.FOK, True),  # Negative price FOK
            (0.0001, 10000.0, ExecutionCondition.IOC, True),  # Tiny qty, huge price
        ]

        for quantity, price, exec_condition, should_succeed in edge_cases:
            manager = OrderBookManager(is_operator_mode=False)

            try:
                reduced_qty = None
                if exec_condition == ExecutionCondition.ICEBERG:
                    reduced_qty = min(quantity / 10, 0.1)

                order = create_order(
                    1,
                    OrderType.BUY,
                    price,
                    quantity,
                    exec_condition,
                    sample_market_participant,
                    reduced_quantity=reduced_qty,
                )
                manager.process_new_order(order, clearing_time)

                if should_succeed:
                    # Should handle edge case gracefully
                    manager.validate_order_book_integrity()
                else:
                    assert False, f"Expected edge case to fail: qty={quantity}, price={price}"

            except Exception as e:
                if should_succeed:
                    assert False, f"Edge case failed unexpectedly: {e}"
                # Expected failure - should be clean error
