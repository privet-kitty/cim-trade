import datetime
import json

import pytest
from sortedcontainers import SortedList

from cim.interface import (
    BatteryProperty,
    DurationType,
    OrderOnBook,
    OrderType,
    Request,
)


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
def sample_orders_on_book() -> list[OrderOnBook]:
    """Create sample orders on book for testing."""
    return [
        OrderOnBook(
            chunk_id=1,
            original_id=100,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            price=50.0,
            quantity=10.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 0),
        ),
        OrderOnBook(
            chunk_id=2,
            original_id=101,
            target_time=datetime.datetime(2023, 1, 1, 10, 0),
            duration_type=DurationType.HOUR,
            price=55.0,
            quantity=15.0,
            order_type=OrderType.BUY,
            submission_time=datetime.datetime(2023, 1, 1, 9, 5),
        ),
        OrderOnBook(
            chunk_id=3,
            original_id=102,
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            duration_type=DurationType.HOUR,
            price=45.0,
            quantity=20.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 10),
        ),
        OrderOnBook(
            chunk_id=4,
            original_id=103,
            target_time=datetime.datetime(2023, 1, 1, 11, 0),
            duration_type=DurationType.QUARTER_HOUR,
            price=40.0,
            quantity=25.0,
            order_type=OrderType.SELL,
            submission_time=datetime.datetime(2023, 1, 1, 9, 15),
        ),
    ]


@pytest.fixture
def sample_request(
    sample_battery_property: BatteryProperty,
    sample_orders_on_book: list[OrderOnBook],
) -> Request:
    """Create a sample Request for testing."""
    # Group orders by target_time and order_type
    order_book = {order.chunk_id: order for order in sample_orders_on_book}

    order_book_buy = {}
    order_book_sell = {}

    for order in sample_orders_on_book:
        if order.order_type == OrderType.BUY:
            if order.target_time not in order_book_buy:
                order_book_buy[order.target_time] = SortedList(key=OrderOnBook.buy_order_key)
            order_book_buy[order.target_time].add(order)
        elif order.order_type == OrderType.SELL:
            if order.target_time not in order_book_sell:
                order_book_sell[order.target_time] = SortedList(key=OrderOnBook.sell_order_key)
            order_book_sell[order.target_time].add(order)

    return Request(
        time=datetime.datetime(2023, 1, 1, 10, 30),
        block_time=datetime.datetime(2023, 1, 1, 10, 0),
        block_soc=0.75,
        block_trading_info={},
        order_book=order_book,
        order_book_buy=order_book_buy,
        order_book_sell=order_book_sell,
        battery_property=sample_battery_property,
        day_ahead_prices={},
    )


class TestRequestJSONSerialization:
    """Test cases for Request model JSON serialization and deserialization."""

    def test_request_json_roundtrip(self, sample_request: Request) -> None:
        """Test that Request can be serialized to JSON and deserialized without data loss."""
        # Serialize to JSON
        json_str = sample_request.model_dump_json()

        # Verify that the JSON is valid
        json_data = json.loads(json_str)
        assert isinstance(json_data, dict)

        # Deserialize back to Request
        restored_request = Request.model_validate_json(json_str)

        # Verify all fields are preserved
        assert restored_request.time == sample_request.time
        assert restored_request.block_time == sample_request.block_time
        assert restored_request.block_soc == sample_request.block_soc
        assert restored_request.block_trading_info == sample_request.block_trading_info
        assert restored_request.battery_property == sample_request.battery_property

        # Verify order_book is preserved
        assert len(restored_request.order_book) == len(sample_request.order_book)
        for chunk_id, original_order in sample_request.order_book.items():
            assert chunk_id in restored_request.order_book
            restored_order = restored_request.order_book[chunk_id]
            assert restored_order == original_order

    def test_order_book_buy_preserved(self, sample_request: Request) -> None:
        """Test that buy order book is preserved with correct sorting."""
        # Serialize and deserialize
        json_str = sample_request.model_dump_json()
        restored_request = Request.model_validate_json(json_str)

        # Verify order_book_buy structure is preserved
        assert len(restored_request.order_book_buy) == len(sample_request.order_book_buy)

        for target_time, original_orders in sample_request.order_book_buy.items():
            assert target_time in restored_request.order_book_buy
            restored_orders = restored_request.order_book_buy[target_time]

            # Verify that the orders are the same and in the same order
            assert len(restored_orders) == len(original_orders)
            for i, (original_order, restored_order) in enumerate(
                zip(original_orders, restored_orders)
            ):
                assert restored_order == original_order

            # Verify sorting is maintained (buy orders: descending price, ascending chunk_id)
            for i in range(len(restored_orders) - 1):
                current_order = restored_orders[i]
                next_order = restored_orders[i + 1]
                assert current_order.price > next_order.price or (
                    current_order.price == next_order.price
                    and current_order.chunk_id < next_order.chunk_id
                )

    def test_order_book_sell_preserved(self, sample_request: Request) -> None:
        """Test that sell order book is preserved with correct sorting."""
        # Serialize and deserialize
        json_str = sample_request.model_dump_json()
        restored_request = Request.model_validate_json(json_str)

        # Verify order_book_sell structure is preserved
        assert len(restored_request.order_book_sell) == len(sample_request.order_book_sell)

        for target_time, original_orders in sample_request.order_book_sell.items():
            assert target_time in restored_request.order_book_sell
            restored_orders = restored_request.order_book_sell[target_time]

            # Verify that the orders are the same and in the same order
            assert len(restored_orders) == len(original_orders)
            for i, (original_order, restored_order) in enumerate(
                zip(original_orders, restored_orders)
            ):
                assert restored_order == original_order

            # Verify sorting is maintained (sell orders: ascending price, ascending chunk_id)
            for i in range(len(restored_orders) - 1):
                current_order = restored_orders[i]
                next_order = restored_orders[i + 1]
                assert current_order.price < next_order.price or (
                    current_order.price == next_order.price
                    and current_order.chunk_id < next_order.chunk_id
                )

    def test_battery_property_preserved(self, sample_request: Request) -> None:
        """Test that battery property is fully preserved."""
        # Serialize and deserialize
        json_str = sample_request.model_dump_json()
        restored_request = Request.model_validate_json(json_str)

        # Verify all battery property fields
        original_battery = sample_request.battery_property
        restored_battery = restored_request.battery_property

        assert restored_battery.rated_power == original_battery.rated_power
        assert restored_battery.rated_capacity == original_battery.rated_capacity
        assert restored_battery.charging_loss_rate == original_battery.charging_loss_rate
        assert restored_battery.discharging_loss_rate == original_battery.discharging_loss_rate

    def test_datetime_precision_preserved(self, sample_request: Request) -> None:
        """Test that datetime precision is preserved in JSON serialization."""
        # Create a request with high precision datetime
        request_with_microseconds = Request(
            time=datetime.datetime(2023, 1, 1, 10, 30, 45, 123456),
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            block_soc=0.5,
            block_trading_info={},
            order_book={},
            order_book_buy={},
            order_book_sell={},
            battery_property=sample_request.battery_property,
            day_ahead_prices=sample_request.day_ahead_prices,
        )

        # Serialize and deserialize
        json_str = request_with_microseconds.model_dump_json()
        restored_request = Request.model_validate_json(json_str)

        # Verify microsecond precision is preserved
        assert restored_request.time == request_with_microseconds.time
        assert restored_request.time.microsecond == 123456

    def test_edge_case_empty_order_books(self, sample_battery_property: BatteryProperty) -> None:
        """Test serialization with empty order books."""
        empty_request = Request(
            time=datetime.datetime(2023, 1, 1, 10, 0),
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            block_soc=0.0,
            block_trading_info={},
            order_book={},
            order_book_buy={},
            order_book_sell={},
            battery_property=sample_battery_property,
            day_ahead_prices={},
        )

        # Serialize and deserialize
        json_str = empty_request.model_dump_json()
        restored_request = Request.model_validate_json(json_str)

        # Verify empty structures are preserved
        assert len(restored_request.order_book) == 0
        assert len(restored_request.order_book_buy) == 0
        assert len(restored_request.order_book_sell) == 0
        assert restored_request.block_soc == 0.0

    def test_edge_case_extreme_values(self, sample_battery_property: BatteryProperty) -> None:
        """Test serialization with extreme float values."""
        extreme_request = Request(
            time=datetime.datetime(2023, 1, 1, 10, 0),
            block_time=datetime.datetime(2023, 1, 1, 10, 0),
            block_soc=0.999999999,
            block_trading_info={},
            order_book={},
            order_book_buy={},
            order_book_sell={},
            battery_property=sample_battery_property,
            day_ahead_prices={},
        )

        # Serialize and deserialize
        json_str = extreme_request.model_dump_json()
        restored_request = Request.model_validate_json(json_str)

        # Verify precision is maintained for extreme values
        assert abs(restored_request.block_soc - extreme_request.block_soc) < 1e-10

    def test_model_validate_vs_model_validate_json(self, sample_request: Request) -> None:
        """Test that model_validate_json produces the same result as model_validate on parsed JSON."""
        # Serialize to JSON string
        json_str = sample_request.model_dump_json()

        # Parse JSON string to dict
        json_data = json.loads(json_str)

        # Create instances using both methods
        restored_from_json = Request.model_validate_json(json_str)
        restored_from_dict = Request.model_validate(json_data)

        # Both should be equal
        assert restored_from_json == restored_from_dict
        assert restored_from_json.model_dump() == restored_from_dict.model_dump()
