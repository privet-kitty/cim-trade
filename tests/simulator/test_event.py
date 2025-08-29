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
from cim.simulator.event import EventScheduler, EventType, SimulationEvent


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


class TestSimulationEvent:
    """Test cases for SimulationEvent."""

    def test_event_comparison_by_time(self) -> None:
        """Test that events are compared by time first."""
        event1 = SimulationEvent(
            time=datetime.datetime(2023, 1, 1, 9, 0),
            event_type=EventType.ORDER_ADDED,
        )
        event2 = SimulationEvent(
            time=datetime.datetime(2023, 1, 1, 10, 0),
            event_type=EventType.ORDER_ADDED,
        )

        assert event1 < event2
        assert not event2 < event1

    def test_event_comparison_by_priority(self) -> None:
        """Test that events with same time are compared by priority."""
        same_time = datetime.datetime(2023, 1, 1, 9, 0)

        order_added = SimulationEvent(time=same_time, event_type=EventType.ORDER_ADDED)
        order_expired = SimulationEvent(time=same_time, event_type=EventType.ORDER_EXPIRED)
        time_step = SimulationEvent(time=same_time, event_type=EventType.TIME_STEP)

        # ORDER_ADDED (0) < ORDER_EXPIRED (1) < TIME_STEP (2)
        assert order_added < order_expired
        assert order_expired < time_step
        assert order_added < time_step


class TestEventScheduler:
    """Test cases for EventScheduler."""

    def test_initialization(self) -> None:
        """Test EventScheduler initialization."""
        scheduler = EventScheduler(time_step_secs=3600)
        assert scheduler.time_step_secs == 3600
        assert len(scheduler.pending_events) == 0

    def test_earliest_event_time_empty(self) -> None:
        """Test earliest_event_time with no events."""
        scheduler = EventScheduler(time_step_secs=None)
        assert scheduler.earliest_event_time() is None

    def test_schedule_order_events(self, sample_orders: list[OrderRecord]) -> None:
        """Test scheduling order events."""
        scheduler = EventScheduler(time_step_secs=None)
        scheduler.schedule_order_events(sample_orders)

        assert len(scheduler.pending_events) == 6  # 3 orders * 2 events each (add + expire)

        # Check earliest event time
        earliest_time = scheduler.earliest_event_time()
        assert earliest_time == datetime.datetime(2023, 1, 1, 9, 0)

    def test_schedule_order_events_ioc_fok(self, sample_orders: list[OrderRecord]) -> None:
        """Test scheduling order events for IOC/FOK orders."""
        # Modify one order to be IOC
        ioc_order = sample_orders[2]
        assert ioc_order.execution_condition == ExecutionCondition.IOC

        scheduler = EventScheduler(time_step_secs=None)
        scheduler.schedule_order_events([ioc_order])

        # Should have 2 events (add and expire at same time)
        assert len(scheduler.pending_events) == 2

        events = scheduler.get_next_events(datetime.datetime(2023, 1, 1, 8, 0))
        assert len(events) == 2

        # Both events should be at submission time
        assert all(event.time == ioc_order.submission_time for event in events)

    def test_schedule_time_step_events(self) -> None:
        """Test scheduling time step events."""
        scheduler = EventScheduler(time_step_secs=3600)
        start_time = datetime.datetime(2023, 1, 1, 9, 0)
        end_time = datetime.datetime(2023, 1, 1, 12, 0)

        scheduler.schedule_time_step_events(start_time, end_time)

        # Should have events at 9:00, 10:00, 11:00 (3 events)
        assert len(scheduler.pending_events) == 3

        # Check that all events are TIME_STEP type
        for event in scheduler.pending_events:
            assert event.event_type == EventType.TIME_STEP

    def test_get_next_events(self, sample_orders: list[OrderRecord]) -> None:
        """Test getting next events."""
        scheduler = EventScheduler(time_step_secs=None)
        scheduler.schedule_order_events(sample_orders[:1])  # Only first order

        current_time = datetime.datetime(2023, 1, 1, 8, 0)
        events = scheduler.get_next_events(current_time)

        # Should get both ORDER_ADDED and ORDER_EXPIRED events at 9:00
        # (ORDER_EXPIRED is at target_time - 1 hour = 10:00 - 1 hour = 9:00)
        assert len(events) == 2
        assert events[0].event_type == EventType.ORDER_ADDED
        assert events[1].event_type == EventType.ORDER_EXPIRED
        assert events[0].time == datetime.datetime(2023, 1, 1, 9, 0)
        assert events[1].time == datetime.datetime(2023, 1, 1, 9, 0)

    def test_get_next_events_multiple_at_same_time(self) -> None:
        """Test getting multiple events at the same time."""
        scheduler = EventScheduler(time_step_secs=3600)
        same_time = datetime.datetime(2023, 1, 1, 9, 0)

        # Add multiple events at the same time
        event1 = SimulationEvent(time=same_time, event_type=EventType.ORDER_ADDED)
        event2 = SimulationEvent(time=same_time, event_type=EventType.ORDER_EXPIRED)
        event3 = SimulationEvent(time=same_time, event_type=EventType.TIME_STEP)

        scheduler.pending_events = [event1, event2, event3]

        events = scheduler.get_next_events(datetime.datetime(2023, 1, 1, 8, 0))

        # Should get all 3 events, ordered by priority
        assert len(events) == 3
        assert events[0].event_type == EventType.ORDER_ADDED
        assert events[1].event_type == EventType.ORDER_EXPIRED
        assert events[2].event_type == EventType.TIME_STEP

    def test_schedule_price_publication_event(self) -> None:
        """Test scheduling of price publication events."""
        scheduler = EventScheduler(time_step_secs=None)
        publication_time = datetime.datetime(2023, 1, 1, 14, 0)
        publication_date = datetime.date(2023, 1, 1)

        scheduler.schedule_price_publication_event(publication_time, publication_date)

        assert len(scheduler.pending_events) == 1
        event = scheduler.pending_events[0]
        assert event.time == publication_time
        assert event.event_type == EventType.PRICE_PUBLICATION
        assert event.publication_date == publication_date

    def test_price_publication_event_priority(self) -> None:
        """Test that price publication events have correct priority."""
        scheduler = EventScheduler(time_step_secs=None)
        same_time = datetime.datetime(2023, 1, 1, 14, 0)

        # Add multiple events at the same time including price publication
        event1 = SimulationEvent(time=same_time, event_type=EventType.ORDER_ADDED)
        event2 = SimulationEvent(
            time=same_time,
            event_type=EventType.PRICE_PUBLICATION,
            publication_date=datetime.date(2023, 1, 1),
        )
        event3 = SimulationEvent(time=same_time, event_type=EventType.TIME_STEP)

        scheduler.pending_events = [event1, event2, event3]

        events = scheduler.get_next_events(datetime.datetime(2023, 1, 1, 13, 0))

        # Should get all 3 events, ordered by priority
        assert len(events) == 3
        assert events[0].event_type == EventType.ORDER_ADDED
        assert events[1].event_type == EventType.PRICE_PUBLICATION
        assert events[2].event_type == EventType.TIME_STEP
