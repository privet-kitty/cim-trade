"""
Tests for the rolling intrinsic optimizer.

This module tests the MILP-based arbitrage strategy implementation.
"""

import datetime
from typing import Any
from unittest.mock import Mock

import pytest
from sortedcontainers import SortedList

from cim.interface import (
    BatteryProperty,
    BlockTradingInfo,
    DurationType,
    ExecutionCondition,
    OrderOnBook,
    OrderRecord,
    OrderType,
    Request,
)
from cim.optimizer.rolling_intrinsic import (
    OptimizationVars,
    RollingIntrinsicOptimizer,
    _filter_orders,
    _generate_orders,
    _generate_time_points,
    _get_optimization_end_time,
)


@pytest.fixture
def sample_battery_property() -> BatteryProperty:
    """Create a sample battery property for testing."""
    return BatteryProperty(
        rated_power=10.0,  # 10 MW
        rated_capacity=40.0,  # 40 MWh
        charging_loss_rate=0.05,  # 5% loss
        discharging_loss_rate=0.03,  # 3% loss
    )


@pytest.fixture
def sample_request(sample_battery_property: BatteryProperty) -> Request:
    """Create a sample request with order book data."""
    current_time = datetime.datetime(2023, 1, 1, 10, 30)
    block_time = datetime.datetime(2023, 1, 1, 10, 0)

    # Create sample orders
    target_time_1 = datetime.datetime(2023, 1, 1, 11, 0)
    target_time_2 = datetime.datetime(2023, 1, 1, 12, 0)

    buy_order_1 = OrderOnBook(
        chunk_id=1,
        original_id=1,
        target_time=target_time_1,
        duration_type=DurationType.HOUR,
        price=50.0,
        quantity=5.0,
        order_type=OrderType.BUY,
        submission_time=current_time,
    )

    buy_order_2 = OrderOnBook(
        chunk_id=2,
        original_id=2,
        target_time=target_time_2,
        duration_type=DurationType.HOUR,
        price=45.0,
        quantity=8.0,
        order_type=OrderType.BUY,
        submission_time=current_time,
    )

    sell_order_1 = OrderOnBook(
        chunk_id=3,
        original_id=3,
        target_time=target_time_1,
        duration_type=DurationType.HOUR,
        price=55.0,
        quantity=6.0,
        order_type=OrderType.SELL,
        submission_time=current_time,
    )

    sell_order_2 = OrderOnBook(
        chunk_id=4,
        original_id=4,
        target_time=target_time_2,
        duration_type=DurationType.HOUR,
        price=60.0,
        quantity=4.0,
        order_type=OrderType.SELL,
        submission_time=current_time,
    )

    # Build order book
    order_book = {
        1: buy_order_1,
        2: buy_order_2,
        3: sell_order_1,
        4: sell_order_2,
    }

    order_book_buy = {
        target_time_1: SortedList([buy_order_1], key=OrderOnBook.buy_order_key),
        target_time_2: SortedList([buy_order_2], key=OrderOnBook.buy_order_key),
    }

    order_book_sell = {
        target_time_1: SortedList([sell_order_1], key=OrderOnBook.sell_order_key),
        target_time_2: SortedList([sell_order_2], key=OrderOnBook.sell_order_key),
    }

    return Request(
        time=current_time,
        block_time=block_time,
        block_soc=20.0,  # 50% of 40 MWh capacity
        block_trading_info={},
        order_book=order_book,
        order_book_buy=order_book_buy,
        order_book_sell=order_book_sell,
        battery_property=sample_battery_property,
        day_ahead_prices={},
    )


class TestPrivateFunctions:
    """Test cases for private helper functions."""

    def test_generate_time_points_basic(self) -> None:
        """Test basic time points generation."""
        start = datetime.datetime(2023, 1, 1, 10, 0)
        end = datetime.datetime(2023, 1, 1, 12, 0)

        time_points = list(_generate_time_points(start, end, 1))

        expected = [
            datetime.datetime(2023, 1, 1, 10, 0),
            datetime.datetime(2023, 1, 1, 11, 0),
            datetime.datetime(2023, 1, 1, 12, 0),
        ]
        assert time_points == expected

    def test_generate_time_points_same_time(self) -> None:
        """Test time points generation when start and end are the same."""
        start = datetime.datetime(2023, 1, 1, 10, 0)
        end = datetime.datetime(2023, 1, 1, 10, 0)

        time_points = list(_generate_time_points(start, end, 1))

        assert time_points == [start]

    def test_generate_time_points_different_intervals(self) -> None:
        """Test time points generation with different intervals."""
        start = datetime.datetime(2023, 1, 1, 10, 0)
        end = datetime.datetime(2023, 1, 1, 16, 0)

        # 2-hour intervals
        time_points = list(_generate_time_points(start, end, 2))

        expected = [
            datetime.datetime(2023, 1, 1, 10, 0),
            datetime.datetime(2023, 1, 1, 12, 0),
            datetime.datetime(2023, 1, 1, 14, 0),
            datetime.datetime(2023, 1, 1, 16, 0),
        ]
        assert time_points == expected

    def test_generate_time_points_generator_behavior(self) -> None:
        """Test that _generate_time_points returns a generator."""
        start = datetime.datetime(2023, 1, 1, 10, 0)
        end = datetime.datetime(2023, 1, 1, 12, 0)

        # Should be a generator, not a list
        generator = _generate_time_points(start, end, 1)
        assert hasattr(generator, "__iter__")
        assert hasattr(generator, "__next__")

        # Should be able to iterate multiple times by creating new generators
        first_run = list(_generate_time_points(start, end, 1))
        second_run = list(_generate_time_points(start, end, 1))
        assert first_run == second_run

    def test_get_optimization_end_time(self, sample_request: Request) -> None:
        """Test optimization end time calculation (now returns exclusive end)."""
        end_time = _get_optimization_end_time(sample_request)

        # After fix: returns exclusive end (latest target_time + 1 hour)
        # sample_request has orders at 11:00 and 12:00, so exclusive end is 13:00
        expected_end_time = datetime.datetime(2023, 1, 1, 13, 0)
        assert end_time == expected_end_time

    def test_get_optimization_end_time_empty_order_book(self) -> None:
        """Test optimization end time with empty order book."""
        empty_request = Request(
            time=datetime.datetime(2023, 1, 1, 10, 30),
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            block_soc=20.0,
            block_trading_info={},
            order_book={},
            order_book_buy={},
            order_book_sell={},
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        end_time = _get_optimization_end_time(empty_request)

        # After fix: should return block_time + 1 hour when no orders (exclusive end)
        assert end_time == datetime.datetime(2023, 1, 1, 11, 0)

    def test_filter_orders(self, sample_request: Request) -> None:
        """Test order filtering based on battery constraints."""
        filtered_orders = _filter_orders(sample_request)

        # Check that orders are present for target times
        target_time_1 = datetime.datetime(2023, 1, 1, 11, 0)
        target_time_2 = datetime.datetime(2023, 1, 1, 12, 0)

        assert target_time_1 in filtered_orders
        assert target_time_2 in filtered_orders
        assert "buy" in filtered_orders[target_time_1]
        assert "sell" in filtered_orders[target_time_1]
        assert "buy" in filtered_orders[target_time_2]
        assert "sell" in filtered_orders[target_time_2]

        assert len(filtered_orders[target_time_1]["buy"]) == 1
        assert len(filtered_orders[target_time_1]["sell"]) == 1
        assert len(filtered_orders[target_time_2]["buy"]) == 1
        assert len(filtered_orders[target_time_2]["sell"]) == 1

    def test_filter_orders_capacity_limit(self) -> None:
        """Test that order filtering respects battery capacity limits."""
        # Create request with many large orders
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Create multiple large buy orders (total > rated_power)
        large_orders = []
        for i in range(5):
            order = OrderOnBook(
                chunk_id=i + 1,
                original_id=i + 1,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=50.0 + i,  # Different prices for sorting
                quantity=8.0,  # 8 MW each, total 40 MW > 10 MW rated_power
                order_type=OrderType.BUY,
                submission_time=current_time,
            )
            large_orders.append(order)

        order_book_buy = {target_time: SortedList(large_orders, key=OrderOnBook.buy_order_key)}

        small_battery = BatteryProperty(
            rated_power=10.0,  # Only 10 MW
            rated_capacity=40.0,
            charging_loss_rate=0.05,
            discharging_loss_rate=0.03,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=20.0,
            block_trading_info={},
            order_book={i + 1: order for i, order in enumerate(large_orders)},
            order_book_buy=order_book_buy,
            order_book_sell={},
            battery_property=small_battery,
            day_ahead_prices={},
        )

        filtered_orders = _filter_orders(request)

        # Should filter orders, allowing for partial execution of the last order
        buy_orders = filtered_orders[target_time]["buy"]

        # The filter should include orders that might be partially executed
        # So total capacity could exceed rated_power, but should be reasonable
        assert len(buy_orders) <= 3  # Should not include too many orders

        # Check that without the last order, we're under capacity
        if len(buy_orders) > 1:
            capacity_without_last = sum(order.quantity for order in buy_orders[:-1])
            assert capacity_without_last <= small_battery.rated_power


class TestRollingIntrinsicOptimizer:
    """Test cases for RollingIntrinsicOptimizer arbitrage logic."""

    def test_initialization(self) -> None:
        """Test optimizer initialization."""
        optimizer = RollingIntrinsicOptimizer(solver_time_limit_ms=5000)
        assert optimizer.solver_time_limit_ms == 5000

    def test_profitable_discharge_strategy(self) -> None:
        """Test that optimizer chooses optimal discharge strategy."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Create scenario: buy at 40€/MWh, sell at 60€/MWh
        # With existing SoC, selling directly is more profitable than arbitrage
        buy_order = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=40.0,
            quantity=5.0,
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        sell_order = OrderOnBook(
            chunk_id=2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=60.0,
            quantity=5.0,
            order_type=OrderType.SELL,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=20.0,  # Sufficient charge for discharge
            block_trading_info={},
            order_book={1: buy_order, 2: sell_order},
            order_book_buy={target_time: SortedList([buy_order], key=OrderOnBook.buy_order_key)},
            order_book_sell={target_time: SortedList([sell_order], key=OrderOnBook.sell_order_key)},
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should choose to sell to the buyer (40€/MWh) rather than buy from the seller (60€/MWh)
        # because selling to buyer gives profit, buying from seller costs money
        assert len(result) == 1
        assert result[0].order_type == OrderType.SELL  # We sell to the buyer
        assert result[0].price == 40.0  # At the buyer's offered price
        assert result[0].quantity == 5.0

    def test_forced_arbitrage_low_soc(self) -> None:
        """Test arbitrage when battery SoC is low, forcing buy-sell cycle."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Clear arbitrage opportunity with large spread
        # Market buyer willing to pay 80€/MWh (we sell to them)
        buy_order = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=80.0,  # High price buyer
            quantity=3.0,
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        # Market seller offering at 20€/MWh (we buy from them)
        sell_order = OrderOnBook(
            chunk_id=2,
            original_id=2,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=20.0,  # Low price seller
            quantity=3.0,
            order_type=OrderType.SELL,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=1.0,  # Very low SoC - need to buy energy for arbitrage
            block_trading_info={},
            order_book={1: buy_order, 2: sell_order},
            order_book_buy={target_time: SortedList([buy_order], key=OrderOnBook.buy_order_key)},
            order_book_sell={target_time: SortedList([sell_order], key=OrderOnBook.sell_order_key)},
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate exactly 2 orders for arbitrage: buy and sell simultaneously
        assert len(result) == 2, (
            f"Should generate exactly 2 orders for arbitrage, got {len(result)}"
        )

        # Separate orders by type
        buy_orders = [o for o in result if o.order_type == OrderType.BUY]  # We buy from sellers
        sell_orders = [o for o in result if o.order_type == OrderType.SELL]  # We sell to buyers

        assert len(buy_orders) == 1, f"Should generate exactly 1 buy order, got {len(buy_orders)}"
        assert len(sell_orders) == 1, (
            f"Should generate exactly 1 sell order, got {len(sell_orders)}"
        )

        # Verify sell order (we sell to expensive buyer)
        sell_order_result: OrderRecord = sell_orders[0]
        assert sell_order_result.target_time == target_time, (
            f"Sell order should target 11:00, got {sell_order_result.target_time}"
        )
        assert sell_order_result.price == 80.0, (
            f"Sell order should be at 80€/MWh, got {sell_order_result.price}"
        )
        assert sell_order_result.quantity == 3.0, (
            f"Sell quantity should be exactly 3.0MW, got {sell_order_result.quantity}"
        )
        assert sell_order_result.execution_condition == ExecutionCondition.IOC, (
            "Should use IOC execution"
        )
        assert sell_order_result.submission_time == current_time, (
            "Should have correct submission time"
        )

        # Verify buy order (we buy from cheap seller)
        buy_order_result: OrderRecord = buy_orders[0]
        assert buy_order_result.target_time == target_time, (
            f"Buy order should target 11:00, got {buy_order_result.target_time}"
        )
        assert buy_order_result.price == 20.0, (
            f"Buy order should be at 20€/MWh, got {buy_order_result.price}"
        )
        # Expected quantity 2.030MW: Calculated from physically accurate MILP with simultaneous charge/discharge prohibition
        # New formulation prohibits simultaneous charging and discharging, so only discharge mode is used
        # SoC constraint: final_soc = starting_soc - discharge_energy / discharging_efficiency >= 0
        # Maximum discharge: 1.0 - discharge_energy / 0.97 >= 0 → discharge_energy <= 0.97 MW
        # Energy balance: discharge_energy - charge_energy = our_sell - our_buy + confirmed
        # Discharge-only mode: charge_energy = 0, so 0.97 - 0 = 3.0 - our_buy + 0
        # Solving: our_buy = 3.0 - 0.97 = 2.030 MW
        assert buy_order_result.quantity == pytest.approx(2.030, abs=0.001), (
            f"Buy quantity should be ~2.030MW, got {buy_order_result.quantity}"
        )
        assert buy_order_result.execution_condition == ExecutionCondition.IOC, (
            "Should use IOC execution"
        )
        assert buy_order_result.submission_time == current_time, (
            "Should have correct submission time"
        )

    def test_no_arbitrage_but_profitable_discharge(self) -> None:
        """Test case where no arbitrage exists but discharge from existing SoC is profitable."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Only a buyer exists - no arbitrage opportunity, but can sell existing energy
        buy_order = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=50.0,  # Good price for selling existing energy
            quantity=4.0,
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=25.0,  # Sufficient SoC for discharge
            block_trading_info={},
            order_book={1: buy_order},
            order_book_buy={target_time: SortedList([buy_order], key=OrderOnBook.buy_order_key)},
            order_book_sell={},  # No sellers - no arbitrage possible
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate exactly one sell order to the buyer
        assert len(result) == 1, f"Should generate exactly 1 order, got {len(result)}"

        order = result[0]
        assert order.order_type == OrderType.SELL, "Should be a sell order (discharge)"
        assert order.price == 50.0, f"Should sell at buyer's price 50€/MWh, got {order.price}"
        assert order.quantity == 4.0, f"Sell quantity should be exactly 4.0MW, got {order.quantity}"
        assert order.target_time == target_time, "Should target correct time"
        assert order.execution_condition == ExecutionCondition.IOC, "Should use IOC execution"
        assert order.submission_time == current_time, "Should have correct submission time"

        # Verify no buy orders (no arbitrage)
        buy_orders = [o for o in result if o.order_type == OrderType.BUY]
        assert len(buy_orders) == 0, "Should not generate any buy orders (no arbitrage)"

        # Verify SoC constraint
        required_soc = order.quantity / (1 - request.battery_property.discharging_loss_rate)
        assert request.block_soc >= required_soc, (
            f"SoC constraint violated: need {required_soc:.2f}MWh but only have {request.block_soc}MWh"
        )

    def test_truly_no_trading_opportunity(self) -> None:
        """Test case where no trading should occur - empty order book."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)

        # Create scenario with no trading opportunities: empty order book
        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=20.0,
            block_trading_info={},
            order_book={},  # No orders available
            order_book_buy={},  # No buy orders
            order_book_sell={},  # No sell orders
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate no orders when no market opportunities exist
        assert len(result) == 0, (
            f"Should generate no orders with empty order book, but got {len(result)} orders"
        )

    def test_intertemporal_arbitrage(self) -> None:
        """Test arbitrage across different time periods: buy cheap at t1, sell expensive at t2."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time_1 = datetime.datetime(2023, 1, 1, 11, 0)  # Buy at 11:00
        target_time_2 = datetime.datetime(2023, 1, 1, 12, 0)  # Sell at 12:00 (different time)

        # Create clear intertemporal arbitrage opportunity:
        # Cheap seller at 11:00 (we can buy from them at 10€/MWh)
        sell_order_t1 = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time_1,
            duration_type=DurationType.HOUR,
            price=10.0,  # Very cheap seller at t1
            quantity=1.0,  # Small quantity for clear arbitrage
            order_type=OrderType.SELL,
            submission_time=current_time,
        )

        # Expensive buyer at 12:00 (we can sell to them at 100€/MWh)
        buy_order_t2 = OrderOnBook(
            chunk_id=2,
            original_id=2,
            target_time=target_time_2,
            duration_type=DurationType.HOUR,
            price=100.0,  # Very expensive buyer at t2
            quantity=1.0,  # Small quantity for clear arbitrage
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=0.0,  # Zero SoC - must buy before selling
            block_trading_info={},
            order_book={1: sell_order_t1, 2: buy_order_t2},
            order_book_buy={
                target_time_2: SortedList([buy_order_t2], key=OrderOnBook.buy_order_key)
            },
            order_book_sell={
                target_time_1: SortedList([sell_order_t1], key=OrderOnBook.sell_order_key)
            },
            battery_property=BatteryProperty(
                rated_power=5.0,  # Reduced power limit
                rated_capacity=5.0,  # Small capacity to force efficiency
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate exactly 2 orders for intertemporal arbitrage
        assert len(result) == 2, (
            f"Should generate exactly 2 orders for arbitrage, got {len(result)}"
        )

        # Separate orders by type
        buy_orders = [o for o in result if o.order_type == OrderType.BUY]  # We buy from sellers
        sell_orders = [o for o in result if o.order_type == OrderType.SELL]  # We sell to buyers

        assert len(buy_orders) == 1, f"Should generate exactly 1 buy order, got {len(buy_orders)}"
        assert len(sell_orders) == 1, (
            f"Should generate exactly 1 sell order, got {len(sell_orders)}"
        )

        # Verify buy order (we buy from cheap seller at t1)
        buy_order = buy_orders[0]
        assert buy_order.target_time == target_time_1, (
            f"Buy order should target t1, got {buy_order.target_time}"
        )
        assert buy_order.price == 10.0, f"Buy order should be at 10€/MWh, got {buy_order.price}"
        assert buy_order.quantity == pytest.approx(1.0, abs=0.001), (
            f"Buy quantity should be ~1.0MW, got {buy_order.quantity}"
        )
        assert buy_order.execution_condition == ExecutionCondition.IOC, "Should use IOC execution"
        assert buy_order.submission_time == current_time, "Should have correct submission time"

        # Verify sell order (we sell to expensive buyer at t2)
        sell_order = sell_orders[0]
        assert sell_order.target_time == target_time_2, (
            f"Sell order should target t2, got {sell_order.target_time}"
        )
        assert sell_order.price == 100.0, (
            f"Sell order should be at 100€/MWh, got {sell_order.price}"
        )
        # Expected quantity 0.9215MW: Intertemporal arbitrage with physical efficiency losses
        # Buy 1.0MW at t1 → SoC increases by 1.0 * 0.95 = 0.95 MWh
        # Sell at t2 → Maximum = 0.95 * 0.97 = 0.9215 MW (efficiency product)
        assert sell_order.quantity == pytest.approx(0.9215, abs=0.001), (
            f"Sell quantity should be ~0.9215MW, got {sell_order.quantity}"
        )
        assert sell_order.execution_condition == ExecutionCondition.IOC, "Should use IOC execution"
        assert sell_order.submission_time == current_time, "Should have correct submission time"

    def test_capacity_constraint_optimization(self) -> None:
        """Test that optimizer respects battery capacity constraints."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Create multiple profitable opportunities but limited capacity
        buy_orders = [
            OrderOnBook(
                chunk_id=1,
                original_id=1,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=30.0,
                quantity=6.0,
                order_type=OrderType.BUY,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=2,
                original_id=2,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=35.0,
                quantity=6.0,
                order_type=OrderType.BUY,
                submission_time=current_time,
            ),
        ]

        sell_orders = [
            OrderOnBook(
                chunk_id=3,
                original_id=3,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=70.0,
                quantity=6.0,
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=4,
                original_id=4,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=65.0,
                quantity=6.0,
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
        ]

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=20.0,
            block_trading_info={},
            order_book={1: buy_orders[0], 2: buy_orders[1], 3: sell_orders[0], 4: sell_orders[1]},
            order_book_buy={target_time: SortedList(buy_orders, key=OrderOnBook.buy_order_key)},
            order_book_sell={target_time: SortedList(sell_orders, key=OrderOnBook.sell_order_key)},
            battery_property=BatteryProperty(
                rated_power=8.0,  # Limited to 8MW
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate exactly 2 sell orders (no arbitrage profitable, only direct sales)
        assert len(result) == 2, f"Should generate exactly 2 orders, got {len(result)}"

        # All orders should be sell orders (selling existing SoC)
        buy_orders_result = [o for o in result if o.order_type == OrderType.BUY]
        sell_orders_result = [o for o in result if o.order_type == OrderType.SELL]

        assert len(buy_orders_result) == 0, (
            f"Should generate no buy orders, got {len(buy_orders_result)}"
        )
        assert len(sell_orders_result) == 2, (
            f"Should generate exactly 2 sell orders, got {len(sell_orders_result)}"
        )

        # Verify sell orders prioritize highest paying buyers within 8MW capacity constraint
        # Should sell: 6MW at 35€/MWh + 2MW at 30€/MWh = 8MW total
        sell_at_35 = [o for o in sell_orders_result if o.price == 35.0]
        sell_at_30 = [o for o in sell_orders_result if o.price == 30.0]

        assert len(sell_at_35) == 1, (
            f"Should have exactly 1 sell order at 35€/MWh, got {len(sell_at_35)}"
        )
        assert len(sell_at_30) == 1, (
            f"Should have exactly 1 sell order at 30€/MWh, got {len(sell_at_30)}"
        )

        # Verify exact quantities
        assert sell_at_35[0].quantity == 6.0, (
            f"Should sell exactly 6.0MW at 35€/MWh, got {sell_at_35[0].quantity}"
        )
        assert sell_at_30[0].quantity == 2.0, (
            f"Should sell exactly 2.0MW at 30€/MWh, got {sell_at_30[0].quantity}"
        )

        # Verify other order properties
        for order in sell_orders_result:
            assert order.target_time == target_time, (
                f"Should target correct time, got {order.target_time}"
            )
            assert order.execution_condition == ExecutionCondition.IOC, "Should use IOC execution"
            assert order.submission_time == current_time, "Should have correct submission time"

        # Verify total capacity constraint
        total_sell_quantity = sum(o.quantity for o in sell_orders_result)
        assert total_sell_quantity == 8.0, (
            f"Total sell quantity should be exactly 8.0MW, got {total_sell_quantity}"
        )

    def test_empty_order_book(self) -> None:
        """Test behavior with empty order book."""
        empty_request = Request(
            time=datetime.datetime(2023, 1, 1, 10, 30),
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            block_soc=20.0,
            block_trading_info={},
            order_book={},
            order_book_buy={},
            order_book_sell={},
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(empty_request)

        # Should return empty list when no orders available
        assert result == []

    def test_block_trading_info_with_soc_constraints(self) -> None:
        """Test block_trading_info interaction with SoC constraints limiting additional trades."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Create profitable buy order (market opportunity)
        buy_order = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=80.0,  # High price - very profitable
            quantity=5.0,
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=2.0,  # Limited SoC - only 2 MWh available
            block_trading_info={
                target_time: BlockTradingInfo(
                    sell_volume=1.5, sell_income=1.5 * 50.0, buy_volume=0.0, buy_cost=0.0
                ),  # Already committed to discharge 1.5MW
            },
            order_book={1: buy_order},
            order_book_buy={target_time: SortedList([buy_order], key=OrderOnBook.buy_order_key)},
            order_book_sell={},
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate partial sell order respecting SoC constraints
        assert len(result) == 1, f"Should generate one sell order, got {len(result)}"

        sell_order = result[0]
        assert sell_order.order_type == OrderType.SELL, "Should sell to the buyer"
        assert sell_order.price == 80.0, "Should match buyer's price"

        # Calculate expected quantity considering SoC constraint:
        # Starting SoC: 2.0 MWh
        # Block trading info: 1.5 MW discharge committed
        # SoC after block_trading_info: 2.0 - 1.5/0.97 ≈ 2.0 - 1.546 ≈ 0.454 MWh remaining
        # Maximum additional discharge: 0.454 * 0.97 ≈ 0.440 MW
        # So should sell approximately 0.44 MW (partial fulfillment of 5MW opportunity)
        expected_quantity = (2.0 - 1.5 / (1 - 0.03)) * (1 - 0.03)
        assert sell_order.quantity == pytest.approx(expected_quantity, abs=0.01), (
            f"Should sell ~{expected_quantity:.3f}MW respecting SoC constraint, got {sell_order.quantity}"
        )

        # Verify the order is profitable despite being partial
        assert sell_order.quantity > 0, "Should generate positive quantity"
        assert sell_order.quantity < 5.0, "Should be partial order due to SoC constraint"

    def test_multiple_price_levels_correct_pricing(self) -> None:
        """Test that optimizer correctly prices orders across multiple price levels."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Create multiple sell orders at different prices (ascending order in order book)
        sell_orders = [
            OrderOnBook(
                chunk_id=1,
                original_id=1,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=10.0,  # Cheapest
                quantity=1.0,
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=2,
                original_id=2,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=20.0,  # Mid price
                quantity=2.0,
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=3,
                original_id=3,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=30.0,  # Most expensive
                quantity=2.0,
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
        ]

        # Create multiple buy orders at different prices (descending order in order book)
        buy_orders = [
            OrderOnBook(
                chunk_id=4,
                original_id=4,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=100.0,  # Highest price
                quantity=1.5,
                order_type=OrderType.BUY,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=5,
                original_id=5,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=80.0,  # Mid price
                quantity=2.0,
                order_type=OrderType.BUY,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=6,
                original_id=6,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=60.0,  # Lower price
                quantity=1.5,
                order_type=OrderType.BUY,
                submission_time=current_time,
            ),
        ]

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=5.0,  # Low SoC to encourage buying
            block_trading_info={},
            order_book={
                1: sell_orders[0],
                2: sell_orders[1],
                3: sell_orders[2],
                4: buy_orders[0],
                5: buy_orders[1],
                6: buy_orders[2],
            },
            order_book_buy={target_time: SortedList(buy_orders, key=OrderOnBook.buy_order_key)},
            order_book_sell={target_time: SortedList(sell_orders, key=OrderOnBook.sell_order_key)},
            battery_property=BatteryProperty(
                rated_power=8.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Analyze the orders
        buy_orders_result = [o for o in result if o.order_type == OrderType.BUY]
        sell_orders_result = [o for o in result if o.order_type == OrderType.SELL]

        # Based on optimizer behavior: complex multi-level arbitrage and direct sales
        assert len(result) == 4, f"Should generate exactly 4 orders, got {len(result)}"

        assert len(buy_orders_result) == 1, (
            f"Should generate exactly 1 buy order, got {len(buy_orders_result)}"
        )
        assert len(sell_orders_result) == 3, (
            f"Should generate exactly 3 sell orders, got {len(sell_orders_result)}"
        )

        # Verify buy order: minimal purchase from cheapest source
        buy_at_10 = [o for o in buy_orders_result if o.price == 10.0]

        assert len(buy_at_10) == 1, f"Should buy exactly once at 10€/MWh, got {len(buy_at_10)}"
        # Expected quantity 0.15MW: Physically accurate MILP with discharge-only mode
        # Starting SoC: 5.0 MWh, Total sales: 1.5MW@100€ + 2.0MW@80€ + 1.5MW@60€ = 5.0MW
        # Discharge-only mode: charge_energy = 0, discharge_energy = our_sell - our_buy
        # SoC constraint: final_soc = starting_soc - discharge_energy / discharging_efficiency >= 0
        # Maximum discharge: 5.0 - discharge_energy / 0.97 >= 0 → discharge_energy <= 4.85 MW
        # Energy balance: discharge_energy = 5.0 - our_buy, so 5.0 - our_buy <= 4.85
        # Solving: our_buy >= 5.0 - 4.85 = 0.15 MW (minimum purchase for SoC constraint)
        assert buy_at_10[0].quantity == pytest.approx(0.15, abs=0.001), (
            f"Should buy ~0.15MW at 10€/MWh, got {buy_at_10[0].quantity}"
        )

        # Verify sell orders: sell existing SoC to all high-paying buyers
        sell_at_100 = [o for o in sell_orders_result if o.price == 100.0]
        sell_at_80 = [o for o in sell_orders_result if o.price == 80.0]
        sell_at_60 = [o for o in sell_orders_result if o.price == 60.0]

        assert len(sell_at_100) == 1, (
            f"Should sell exactly once at 100€/MWh, got {len(sell_at_100)}"
        )
        assert len(sell_at_80) == 1, f"Should sell exactly once at 80€/MWh, got {len(sell_at_80)}"
        assert len(sell_at_60) == 1, f"Should sell exactly once at 60€/MWh, got {len(sell_at_60)}"

        assert sell_at_100[0].quantity == 1.5, (
            f"Should sell exactly 1.5MW at 100€/MWh, got {sell_at_100[0].quantity}"
        )
        assert sell_at_80[0].quantity == 2.0, (
            f"Should sell exactly 2.0MW at 80€/MWh, got {sell_at_80[0].quantity}"
        )
        assert sell_at_60[0].quantity == 1.5, (
            f"Should sell exactly 1.5MW at 60€/MWh, got {sell_at_60[0].quantity}"
        )

        # Verify all orders have correct properties
        for order in result:
            assert order.target_time == target_time, (
                f"Should target correct time, got {order.target_time}"
            )
            assert order.execution_condition == ExecutionCondition.IOC, "Should use IOC execution"
            assert order.submission_time == current_time, "Should have correct submission time"

    def test_partial_order_execution_across_price_levels(self) -> None:
        """Test partial execution across multiple price levels like the example: 2.5MW across 10€/1MW + 20€/2MW."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Exact scenario from the user's example
        # Sell orders: 10€/1MW, 20€/2MW
        sell_orders = [
            OrderOnBook(
                chunk_id=1,
                original_id=1,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=10.0,
                quantity=1.0,  # Only 1MW available at 10€
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
            OrderOnBook(
                chunk_id=2,
                original_id=2,
                target_time=target_time,
                duration_type=DurationType.HOUR,
                price=20.0,
                quantity=2.0,  # 2MW available at 20€
                order_type=OrderType.SELL,
                submission_time=current_time,
            ),
        ]

        # High-priced buy order to create arbitrage opportunity requiring 2.5MW purchase
        high_buy_order = OrderOnBook(
            chunk_id=3,
            original_id=3,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=90.0,
            quantity=3.0,
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=1.0,  # Very low SoC to force buying
            block_trading_info={},
            order_book={1: sell_orders[0], 2: sell_orders[1], 3: high_buy_order},
            order_book_buy={
                target_time: SortedList([high_buy_order], key=OrderOnBook.buy_order_key)
            },
            order_book_sell={target_time: SortedList(sell_orders, key=OrderOnBook.sell_order_key)},
            battery_property=BatteryProperty(
                rated_power=5.0,  # Limit to encourage exact scenario
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should perform complete arbitrage: buy all cheap energy, sell to high payer
        # Expected: buy 1MW@10€ + 2MW@20€, sell 3MW@90€ = 3 orders total
        assert len(result) == 3, (
            f"Should generate exactly 3 orders (2 buy, 1 sell), got {len(result)}"
        )

        buy_orders_result = [o for o in result if o.order_type == OrderType.BUY]
        sell_orders_result = [o for o in result if o.order_type == OrderType.SELL]

        assert len(buy_orders_result) == 2, (
            f"Should generate exactly 2 buy orders, got {len(buy_orders_result)}"
        )
        assert len(sell_orders_result) == 1, (
            f"Should generate exactly 1 sell order, got {len(sell_orders_result)}"
        )

        # Verify buy orders: should buy all available cheap energy
        buy_at_10 = [o for o in buy_orders_result if o.price == 10.0]
        buy_at_20 = [o for o in buy_orders_result if o.price == 20.0]

        assert len(buy_at_10) == 1, f"Should buy exactly once at 10€/MWh, got {len(buy_at_10)}"
        assert len(buy_at_20) == 1, f"Should buy exactly once at 20€/MWh, got {len(buy_at_20)}"

        assert buy_at_10[0].quantity == pytest.approx(1.0, abs=0.001), (
            f"Should buy ~1.0MW at 10€/MWh, got {buy_at_10[0].quantity}"
        )
        # Expected quantity 1.030MW: Physically accurate MILP with discharge-only mode
        # Starting SoC: 1.0 MWh, Target sale: 3.0 MW
        # Discharge-only mode: final_soc = starting_soc - discharge_energy / discharging_efficiency >= 0
        # SoC constraint: 1.0 - (3.0 - total_buy) / 0.97 >= 0 → total_buy >= 3.0 - 0.97 = 2.030 MW
        # Already bought 1.0MW@10€, additional needed at 20€: 2.030 - 1.0 = 1.030 MW
        assert buy_at_20[0].quantity == pytest.approx(1.030, abs=0.001), (
            f"Should buy ~1.030MW at 20€/MWh, got {buy_at_20[0].quantity}"
        )

        # Verify sell order: should sell optimized amount to high-paying buyer
        sell_at_90 = [o for o in sell_orders_result if o.price == 90.0]

        assert len(sell_at_90) == 1, f"Should sell exactly once at 90€/MWh, got {len(sell_at_90)}"
        assert sell_at_90[0].quantity == pytest.approx(3.0, abs=0.001), (
            f"Should sell ~3.0MW at 90€/MWh, got {sell_at_90[0].quantity}"
        )

        # Verify all orders have correct properties
        for order in result:
            assert order.target_time == target_time, (
                f"Should target correct time, got {order.target_time}"
            )
            assert order.execution_condition == ExecutionCondition.IOC, "Should use IOC execution"
            assert order.submission_time == current_time, "Should have correct submission time"

        # Verify power balance: net 3MW discharge from combined purchase and existing SoC
        total_buy = sum(o.quantity for o in buy_orders_result)
        total_sell = sum(o.quantity for o in sell_orders_result)
        # Expected total buy 2.030MW: Sum of individual purchases
        # 1.0MW@10€ + 1.030MW@20€ = 2.030MW total (physically accurate calculation)
        # This enables 3MW sale via discharge-only mode with SoC constraint satisfaction
        assert total_buy == pytest.approx(2.030, abs=0.001), (
            f"Total buy should be ~2.030MW, got {total_buy}"
        )
        assert total_sell == pytest.approx(3.0, abs=0.001), (
            f"Total sell should be ~3.0MW, got {total_sell}"
        )

    def test_soc_constraint_violation_at_end_time(self) -> None:
        """Test that SoC constraints work correctly with exclusive end_time."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30)
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        target_time = datetime.datetime(2023, 1, 1, 11, 0)

        # Create a high-price buy order
        buy_order = OrderOnBook(
            chunk_id=1,
            original_id=1,
            target_time=target_time,
            duration_type=DurationType.HOUR,
            price=100.0,
            quantity=5.0,
            order_type=OrderType.BUY,
            submission_time=current_time,
        )

        request = Request(
            time=current_time,
            block_time=block_time,
            block_soc=30.0,
            block_trading_info={},
            order_book={1: buy_order},
            order_book_buy={target_time: SortedList([buy_order], key=OrderOnBook.buy_order_key)},
            order_book_sell={},
            battery_property=BatteryProperty(
                rated_power=10.0,
                rated_capacity=40.0,
                charging_loss_rate=0.05,
                discharging_loss_rate=0.03,
            ),
            day_ahead_prices={},
        )

        optimizer = RollingIntrinsicOptimizer()
        result = optimizer.solve(request)

        # Should generate exactly 1 sell order (profitable discharge to high-paying buyer)
        assert len(result) == 1, f"Should generate exactly 1 order, got {len(result)}"

        # Separate orders by type
        buy_orders_result = [o for o in result if o.order_type == OrderType.BUY]
        sell_orders_result = [o for o in result if o.order_type == OrderType.SELL]

        assert len(buy_orders_result) == 0, (
            f"Should generate no buy orders, got {len(buy_orders_result)}"
        )
        assert len(sell_orders_result) == 1, (
            f"Should generate exactly 1 sell order, got {len(sell_orders_result)}"
        )

        # Verify the sell order details
        sell_order_result: OrderRecord = sell_orders_result[0]
        assert sell_order_result.target_time == target_time, (
            f"Should target 11:00, got {sell_order_result.target_time}"
        )
        assert sell_order_result.price == 100.0, (
            f"Should sell at 100€/MWh, got {sell_order_result.price}"
        )
        assert sell_order_result.quantity == 5.0, (
            f"Should sell exactly 5.0MW, got {sell_order_result.quantity}"
        )
        assert sell_order_result.execution_condition == ExecutionCondition.IOC, (
            "Should use IOC execution"
        )
        assert sell_order_result.submission_time == current_time, (
            "Should have correct submission time"
        )

        # Verify SoC constraint satisfaction
        # Energy needed for 5.0MW discharge: 5.0 / 0.97 = 5.1546 MWh
        # Available SoC: 30.0 MWh (more than sufficient)
        energy_needed = sell_order_result.quantity / (
            1 - request.battery_property.discharging_loss_rate
        )
        assert request.block_soc >= energy_needed, (
            f"SoC constraint should be satisfied: need {energy_needed:.2f}MWh, have {request.block_soc}MWh"
        )


class TestOrderGeneration:
    """Test cases for order generation from optimization results."""

    def test_generate_orders_with_solutions(self, sample_request: Request) -> None:
        """Test order generation when optimization finds solutions."""
        mock_buy_var = Mock()
        mock_sell_var = Mock()

        # Mock the solver with variable values
        mock_solver = Mock()

        def mock_value(var: Any) -> float:
            if var == mock_buy_var:
                return 3.0  # Significant volume
            elif var == mock_sell_var:
                return 2.5  # Significant volume
            return 0.0

        mock_solver.value = mock_value

        vars_dict: OptimizationVars = {
            "soc": {},
            "buy": {datetime.datetime(2023, 1, 1, 11, 0): {1: mock_buy_var}},
            "sell": {datetime.datetime(2023, 1, 1, 11, 0): {3: mock_sell_var}},
            "is_charging": {},
            "is_discharging": {},
            "imbalance": {},
            "net_energy": {},
            "charge_energy": {},
            "discharge_energy": {},
        }

        orders = _generate_orders(sample_request, vars_dict, mock_solver)

        # Should generate orders for significant volumes
        assert len(orders) == 2

        # Check order properties
        buy_orders = [o for o in orders if o.order_type == OrderType.BUY]
        sell_orders = [o for o in orders if o.order_type == OrderType.SELL]

        assert len(buy_orders) == 1
        assert len(sell_orders) == 1

        # All orders should be IOC
        for order in orders:
            assert order.execution_condition == ExecutionCondition.IOC
            assert order.submission_time == sample_request.time

    def test_generate_orders_no_significant_volumes(self, sample_request: Request) -> None:
        """Test order generation when no significant volumes are found."""
        mock_var = Mock()

        # Mock the solver with small variable values
        mock_solver = Mock()
        mock_solver.value.return_value = 1e-8  # Very small volume

        vars_dict: OptimizationVars = {
            "soc": {},
            "buy": {datetime.datetime(2023, 1, 1, 11, 0): {1: mock_var}},
            "sell": {datetime.datetime(2023, 1, 1, 11, 0): {3: mock_var}},
            "is_charging": {},
            "is_discharging": {},
            "imbalance": {},
            "net_energy": {},
            "charge_energy": {},
            "discharge_energy": {},
        }

        orders = _generate_orders(sample_request, vars_dict, mock_solver)

        # Should not generate orders for insignificant volumes
        assert len(orders) == 0
