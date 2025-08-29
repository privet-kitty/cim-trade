import datetime
import heapq
from dataclasses import dataclass
from enum import Enum

from cim.interface import (
    ExecutionCondition,
    OrderRecord,
)


class EventType(Enum):
    """Event type enumeration for simulation events."""

    ORDER_ADDED = "order_added"
    ORDER_EXPIRED = "order_expired"
    TIME_STEP = "time_step"
    DELIVERY = "delivery"
    BLOCK_END = "block_end"
    SYSTEM_READY = "system_ready"
    PRICE_PUBLICATION = "price_publication"


@dataclass
class SimulationEvent:
    """Represents an event in the simulation."""

    time: datetime.datetime
    event_type: EventType
    order: OrderRecord | None = None
    block_time: datetime.datetime | None = None  # For BLOCK_END events
    publication_date: datetime.date | None = None  # For PRICE_PUBLICATION events

    def __lt__(self, other: "SimulationEvent") -> bool:
        """Compare events for heap ordering. First by time, then by event type priority."""
        if not isinstance(other, SimulationEvent):
            return NotImplemented

        # First compare by time
        if self.time != other.time:
            return self.time < other.time

        # If times are equal, compare by event type priority
        # Define priority order: ORDER_ADDED > ORDER_EXPIRED > TIME_STEP
        priority_order = {
            EventType.ORDER_ADDED: 0,
            EventType.ORDER_EXPIRED: 1,
            EventType.DELIVERY: 2,
            EventType.BLOCK_END: 3,
            EventType.SYSTEM_READY: 4,
            EventType.PRICE_PUBLICATION: 5,
            EventType.TIME_STEP: 6,
        }

        return priority_order[self.event_type] < priority_order[other.event_type]


class EventScheduler:
    """Schedules and manages simulation events."""

    def __init__(self, time_step_secs: int | None):
        self.time_step_secs = time_step_secs
        self.pending_events: list[SimulationEvent] = []

    def earliest_event_time(self) -> datetime.datetime | None:
        """Get the earliest event time from the pending events."""
        if not self.pending_events:
            return None
        return self.pending_events[0].time

    def schedule_order_events(
        self, orders: list[OrderRecord], override_submission_time: datetime.datetime | None = None
    ) -> None:
        """Schedule events for order addition and expiration."""
        for order in orders:
            submission_time = (
                override_submission_time
                if override_submission_time is not None
                else order.submission_time
            )
            add_event = SimulationEvent(
                time=submission_time, event_type=EventType.ORDER_ADDED, order=order
            )
            heapq.heappush(self.pending_events, add_event)

            if order.execution_condition in (ExecutionCondition.FOK, ExecutionCondition.IOC):
                expiry_time = submission_time
            else:
                expiry_time = order.target_time - datetime.timedelta(hours=1)
            expire_event = SimulationEvent(
                time=expiry_time, event_type=EventType.ORDER_EXPIRED, order=order
            )
            heapq.heappush(self.pending_events, expire_event)

    def schedule_time_step_events(
        self, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> None:
        """Schedule time step events if time_step_secs is specified."""
        if self.time_step_secs is None:
            return

        current_time = start_time
        while current_time < end_time:
            time_step_event = SimulationEvent(time=current_time, event_type=EventType.TIME_STEP)
            heapq.heappush(self.pending_events, time_step_event)
            current_time += datetime.timedelta(seconds=self.time_step_secs)

    def get_next_events(self, current_time: datetime.datetime) -> list[SimulationEvent]:
        """Get all events at the next time point."""
        if not self.pending_events:
            return []
        next_time = self.pending_events[0].time

        assert next_time >= current_time, (
            f"Next event time {next_time} is before current time {current_time}"
        )
        # Get all events at that time
        events_at_time = []
        while self.pending_events and self.pending_events[0].time == next_time:
            event = heapq.heappop(self.pending_events)
            events_at_time.append(event)

        return events_at_time

    def schedule_delivery_event(self, delivery_time: datetime.datetime) -> None:
        """Schedule a delivery event at the specified time."""
        delivery_event = SimulationEvent(
            time=delivery_time,
            event_type=EventType.DELIVERY,
        )
        heapq.heappush(self.pending_events, delivery_event)

    def schedule_block_end_event(
        self, block_end_time: datetime.datetime, block_time: datetime.datetime
    ) -> None:
        """Schedule a block end event at the specified time."""
        block_end_event = SimulationEvent(
            time=block_end_time,
            event_type=EventType.BLOCK_END,
            block_time=block_time,
        )
        heapq.heappush(self.pending_events, block_end_event)

    def schedule_system_ready_event(self, ready_time: datetime.datetime) -> None:
        """Schedule a system ready event at the specified time."""
        system_ready_event = SimulationEvent(
            time=ready_time,
            event_type=EventType.SYSTEM_READY,
        )
        heapq.heappush(self.pending_events, system_ready_event)

    def schedule_price_publication_event(
        self, publication_time: datetime.datetime, publication_date: datetime.date
    ) -> None:
        """Schedule a day-ahead price publication event at the specified time."""
        price_publication_event = SimulationEvent(
            time=publication_time,
            event_type=EventType.PRICE_PUBLICATION,
            publication_date=publication_date,
        )
        heapq.heappush(self.pending_events, price_publication_event)
