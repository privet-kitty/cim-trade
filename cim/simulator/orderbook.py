"""
Order book management for the CIM simulator.

This module handles order book operations, iceberg order state management,
order lifecycle management, and single-order clearing logic.
"""

import datetime
from collections import defaultdict
from dataclasses import dataclass

from sortedcontainers import SortedList

from cim.interface import (
    ExecutionCondition,
    MarketParticipant,
    OrderOnBook,
    OrderRecord,
    OrderType,
)
from cim.logger import get_logger
from cim.market_util import split_iceberg_order

logger = get_logger(__name__)


@dataclass
class Trade:
    """Represents a completed trade between two orders."""

    buy_order: OrderOnBook
    sell_order: OrderOnBook
    price: float
    quantity: float
    trade_time: datetime.datetime
    buyer: MarketParticipant
    seller: MarketParticipant


@dataclass
class _IcebergState:
    """Manages state for iceberg orders during simulation.

    Attributes:
        iceberg_published_quantities: Track published quantities for iceberg orders (original_id -> published_quantity)
        iceberg_orders: Track original iceberg orders (original_id -> OrderRecord)
    """

    iceberg_published_quantities: dict[int, float]
    iceberg_orders: dict[int, OrderRecord]

    def __init__(self) -> None:
        self.iceberg_published_quantities = defaultdict(float)
        self.iceberg_orders = {}

    def register_iceberg_order(self, order: OrderRecord) -> None:
        """Register an iceberg order for tracking."""
        if order.execution_condition == ExecutionCondition.ICEBERG:
            self.iceberg_orders[order.id] = order

    def unregister_iceberg_order(self, order_id: int) -> None:
        """Unregister an iceberg order when it's fully completed or cancelled."""
        if order_id in self.iceberg_orders:
            del self.iceberg_orders[order_id]
            # Also clean up published quantities
            if order_id in self.iceberg_published_quantities:
                del self.iceberg_published_quantities[order_id]

    def set_published_quantity(self, order_id: int, quantity: float) -> None:
        """Set the published quantity for an iceberg order (used in operator mode)."""
        self.iceberg_published_quantities[order_id] = quantity

    def get_published_quantity(self, order_id: int) -> float:
        """Get the published quantity for an iceberg order."""
        return self.iceberg_published_quantities.get(order_id, 0.0)

    def is_fully_published(self, order_id: int) -> bool:
        """Check if an iceberg order is fully published (operator mode)."""
        original_order = self.iceberg_orders.get(order_id)
        if not original_order:
            return False
        published_quantity = self.get_published_quantity(order_id)
        return published_quantity >= original_order.quantity

    def get_iceberg_order(self, order_id: int) -> OrderRecord | None:
        """Get the original iceberg order record."""
        return self.iceberg_orders.get(order_id)


def _can_match_orders(chunk1: OrderOnBook, chunk2: OrderOnBook) -> bool:
    """Check if two order chunks can match based on price compatibility.

    In electricity markets, buy orders match with sell orders when:
    - Buy price >= Sell price (buyer willing to pay at least what seller asks)

    Args:
        chunk1: First order chunk
        chunk2: Second order chunk

    Returns:
        True if the chunks can match (trade can occur), False otherwise

    Side effects:
        None - pure function with no side effects
    """
    if chunk1.order_type == OrderType.BUY:
        return chunk1.price >= chunk2.price
    else:
        return chunk1.price <= chunk2.price


def _create_trade_between_chunks(
    chunk1: OrderOnBook,
    chunk2: OrderOnBook,
    quantity: float,
    trade_time: datetime.datetime,
    buyer: MarketParticipant,
    seller: MarketParticipant,
    current_chunk_is_new: bool = False,
) -> Trade:
    """Create a trade between two order chunks.

    In continuous trading, the resting order's price is used for the trade.
    This follows market convention where the first order in the book sets the price.

    Args:
        chunk1: First order chunk (often the new incoming order)
        chunk2: Second order chunk (often the resting order)
        quantity: Quantity to trade
        trade_time: When the trade occurs
        current_chunk_is_new: True if chunk1 is the new incoming order

    Returns:
        Trade object with correct buy/sell order assignment and resting order pricing

    Side effects:
        None - pure function that creates a new Trade object
    """
    # Determine which chunk is resting (for pricing)
    resting_chunk = chunk2 if current_chunk_is_new else chunk1

    if chunk1.order_type == OrderType.BUY:
        return Trade(
            buy_order=chunk1,
            sell_order=chunk2,
            price=resting_chunk.price,  # Use resting order price
            quantity=quantity,
            trade_time=trade_time,
            buyer=buyer,
            seller=seller,
        )
    else:
        return Trade(
            buy_order=chunk2,
            sell_order=chunk1,
            price=resting_chunk.price,  # Use resting order price
            quantity=quantity,
            trade_time=trade_time,
            buyer=buyer,
            seller=seller,
        )


def _get_opposing_orders(
    chunk: OrderOnBook,
    order_book_buy: dict[datetime.datetime, SortedList[OrderOnBook]],
    order_book_sell: dict[datetime.datetime, SortedList[OrderOnBook]],
) -> SortedList[OrderOnBook]:
    """Get the opposing order book for a chunk.

    For buy orders, returns sell orders at the same target time.
    For sell orders, returns buy orders at the same target time.

    Args:
        chunk: Order chunk to find opposing orders for
        order_book_buy: Buy order book by target time
        order_book_sell: Sell order book by target time

    Returns:
        Sorted list of opposing orders with appropriate price ordering

    Side effects:
        None - reads from order books but does not modify them
    """
    target_time = chunk.target_time
    if chunk.order_type == OrderType.BUY:
        return order_book_sell.get(target_time, SortedList(key=OrderOnBook.sell_order_key))
    else:
        return order_book_buy.get(target_time, SortedList(key=OrderOnBook.buy_order_key))


def _get_own_orders(
    chunk: OrderOnBook,
    order_book_buy: dict[datetime.datetime, SortedList[OrderOnBook]],
    order_book_sell: dict[datetime.datetime, SortedList[OrderOnBook]],
) -> SortedList[OrderOnBook]:
    """Get the own order book for a chunk.

    For buy orders, returns other buy orders at the same target time.
    For sell orders, returns other sell orders at the same target time.

    Args:
        chunk: Order chunk to find same-side orders for
        order_book_buy: Buy order book by target time
        order_book_sell: Sell order book by target time

    Returns:
        Sorted list of same-side orders with appropriate price ordering

    Side effects:
        None - reads from order books but does not modify them
    """
    target_time = chunk.target_time
    if chunk.order_type == OrderType.BUY:
        return order_book_buy.get(target_time, SortedList(key=OrderOnBook.buy_order_key))
    else:
        return order_book_sell.get(target_time, SortedList(key=OrderOnBook.sell_order_key))


def _can_fill_completely_in_book(
    order: OrderOnBook, opposing_orders: SortedList[OrderOnBook], iceberg_state: _IcebergState
) -> bool:
    """Check if an order can be filled completely against the given order book side.

    This function considers both visible chunks and potential iceberg order capacity.
    For iceberg orders, it calculates the total available quantity including
    unpublished portions (unless in operator mode where all chunks are already visible).

    Args:
        order: Order that needs to be filled
        opposing_orders: Sorted list of opposing orders
        iceberg_state: Iceberg state manager for checking order types and quantities

    Returns:
        True if the order can be filled completely, False otherwise

    Side effects:
        None - reads from iceberg_state but does not modify it
    """
    required_quantity = order.quantity
    available_quantity = 0.0

    # Track which iceberg orders we've already counted to avoid double-counting
    counted_iceberg_orders: set[int] = set()

    is_buy_order = order.order_type == OrderType.BUY

    for opposing_order in opposing_orders:
        # Check price compatibility
        if is_buy_order:
            if opposing_order.price > order.price:
                break  # Price too high for buyer
        else:
            if opposing_order.price < order.price:
                break  # Price too low for seller

        # Process the opposing order
        available_quantity += _process_opposing_order_for_fill_check(
            opposing_order, order, counted_iceberg_orders, is_buy_order, iceberg_state
        )

        if available_quantity >= required_quantity:
            return True

    return False


def _process_opposing_order_for_fill_check(
    opposing_order: OrderOnBook,
    requesting_order: OrderOnBook,
    counted_iceberg_orders: set[int],
    is_buy_order: bool,
    iceberg_state: _IcebergState,
) -> float:
    """Process a single opposing order for fill completeness check.

    Returns the quantity that this opposing order can contribute.

    Args:
        opposing_order: Order to check availability for
        requesting_order: Order that is requesting fill
        counted_iceberg_orders: Set of already counted iceberg order IDs
        is_buy_order: True if requesting order is a buy order
        iceberg_state: Iceberg state manager

    Returns:
        Quantity that this opposing order can contribute

    Side effects:
        Modifies counted_iceberg_orders set to avoid double-counting
    """
    # Check if this is an iceberg order
    if opposing_order.original_id in iceberg_state.iceberg_orders:
        if opposing_order.original_id not in counted_iceberg_orders:
            counted_iceberg_orders.add(opposing_order.original_id)

            # Get the original iceberg order
            iceberg_order = iceberg_state.iceberg_orders.get(opposing_order.original_id)
            if iceberg_order:
                # In operator mode, all chunks are already visible
                if iceberg_state.is_fully_published(opposing_order.original_id):
                    # All chunks already visible, just count normally
                    return opposing_order.quantity
                else:
                    # Standard mode: calculate total available quantity
                    # = visible chunk + remaining unpublished chunks that can be used

                    # First, count the visible chunk
                    visible_quantity = opposing_order.quantity

                    # Then, calculate how much additional unpublished quantity can be used
                    unpublished_usable_quantity = _calculate_iceberg_usable_quantity(
                        iceberg_order, requesting_order.price, is_buy_order, iceberg_state
                    )

                    # Total available = visible + unpublished usable
                    return visible_quantity + unpublished_usable_quantity
            else:
                # No iceberg order found, count visible chunk only
                return opposing_order.quantity
        else:
            # Already counted this iceberg order, skip this chunk
            return 0.0
    else:
        # Regular order
        return opposing_order.quantity


def _calculate_iceberg_usable_quantity(
    iceberg_order: OrderRecord, price_limit: float, is_buy_order: bool, iceberg_state: _IcebergState
) -> float:
    """Calculate how much quantity of an iceberg order can be used within price limit.

    This considers:
    1. peak_price_delta where each chunk has price changes (+ for sell orders, - for buy orders)
    2. Already published quantity (which may have been partially traded)

    Args:
        iceberg_order: The original iceberg order record
        price_limit: For sell orders this is max_price (buyer's limit), for buy orders this is min_price (seller's limit)
        is_buy_order: True if evaluating against a buy order's limit, False for sell order's limit
        iceberg_state: Iceberg state manager for published quantity tracking

    Returns:
        Quantity that can be used within the price limit

    Side effects:
        None - reads from iceberg_state but does not modify it
    """
    if not iceberg_order.reduced_quantity or iceberg_order.reduced_quantity <= 0:
        return 0.0

    # Get how much has already been published/revealed
    published_quantity = iceberg_state.get_published_quantity(iceberg_order.id)

    # Calculate remaining unpublished quantity
    unpublished_quantity = iceberg_order.quantity - published_quantity
    if unpublished_quantity <= 0:
        return 0.0  # Nothing left to publish

    # Start from the next chunk that would be published
    chunk_size = iceberg_order.reduced_quantity
    current_chunk_number = int(published_quantity / chunk_size) + 1

    usable_quantity = 0.0
    remaining_quantity = unpublished_quantity

    while remaining_quantity > 0:
        # Calculate price for this chunk
        # peak_price_delta is positive for sell orders (price increases), negative for buy orders (price decreases)
        price_delta = (iceberg_order.peak_price_delta or 0.0) * current_chunk_number
        chunk_price = iceberg_order.price + price_delta

        # Check price compatibility based on whether we're evaluating against buy or sell order
        if is_buy_order:
            # Evaluating sell iceberg against buy order's price limit
            if chunk_price > price_limit:
                break  # This chunk and subsequent ones are too expensive for buyer
        else:
            # Evaluating buy iceberg against sell order's price limit
            if chunk_price < price_limit:
                break  # This chunk and subsequent ones offer too low price for seller

        # This chunk is compatible
        chunk_quantity = min(chunk_size, remaining_quantity)
        usable_quantity += chunk_quantity
        remaining_quantity -= chunk_quantity
        current_chunk_number += 1

    return usable_quantity


def _generate_iceberg_chunks(
    completed_order: OrderOnBook, clearing_time: datetime.datetime, iceberg_state: _IcebergState
) -> list[OrderOnBook]:
    """Generate new iceberg chunks when an iceberg order is partially/fully filled.

    Args:
        completed_order: Order chunk that was just filled
        clearing_time: Time when clearing occurs (used as submission time for new chunks)
        iceberg_state: Iceberg state manager for order tracking

    Returns:
        List of new iceberg chunks to add to the order book

    Side effects:
        None - reads from iceberg_state but does not modify it
    """
    original_id = completed_order.original_id

    # Check if this is an iceberg order
    original_iceberg = iceberg_state.iceberg_orders.get(original_id)
    assert original_iceberg is not None, (
        f"CRITICAL BUG: Iceberg order {original_id} not found in iceberg state. "
        "This indicates a bug in iceberg order management."
    )

    # In operator mode, if all chunks are already published, don't generate new ones
    if iceberg_state.is_fully_published(original_id):
        return []

    # For standard mode (non-operator mode), generate chunks based on reduced_quantity
    # Generate new chunks based on reduced_quantity
    if original_iceberg.reduced_quantity is None or original_iceberg.reduced_quantity <= 0:
        return []

    # Generate one new chunk at a time
    new_chunks = []

    # For simplicity, generate one new chunk with reduced_quantity
    chunk_quantity = min(original_iceberg.reduced_quantity, original_iceberg.quantity)

    # Calculate price for this chunk (with peak price delta)
    # Use a simple chunk numbering system based on current published quantity
    published_quantity = iceberg_state.get_published_quantity(original_id)
    chunk_number = int(published_quantity // original_iceberg.reduced_quantity) + 1
    price_delta = (original_iceberg.peak_price_delta or 0.0) * chunk_number
    chunk_price = original_iceberg.price + price_delta

    # Create new chunk
    new_chunk = OrderOnBook(
        original_id=original_id,
        target_time=original_iceberg.target_time,
        duration_type=original_iceberg.duration_type,
        price=chunk_price,
        quantity=chunk_quantity,
        order_type=original_iceberg.order_type,
        submission_time=clearing_time,  # Use clearing time as new submission time
    )
    new_chunks.append(new_chunk)

    return new_chunks


class OrderBookManager:
    """Manages the order book and order lifecycle with iceberg state management."""

    def __init__(self, is_operator_mode: bool):
        self.is_operator_mode = is_operator_mode
        self.active_orders: dict[int, OrderRecord] = {}  # original_id -> OrderRecord
        self.order_book: dict[int, OrderOnBook] = {}  # chunk_id -> OrderOnBook
        self.order_id_to_chunk_ids: defaultdict[int, list[int]] = defaultdict(
            list
        )  # original_id -> list[chunk_id]

        # New order books by target time and order type with sorted price priority
        # For buy orders: descending price (highest first), ascending chunk_id
        # For sell orders: ascending price (lowest first), ascending chunk_id
        self.order_book_buy: dict[datetime.datetime, SortedList[OrderOnBook]] = {}
        self.order_book_sell: dict[datetime.datetime, SortedList[OrderOnBook]] = {}

        # Iceberg state management
        self.iceberg_state = _IcebergState()

    def remove_order(self, order_id: int) -> None:
        """Remove an order completely from the order book."""
        if order_id not in self.active_orders:
            # Order was already completely removed during clearing - this is normal
            # But we must verify that order_id_to_chunk_ids is also cleaned up
            if order_id in self.order_id_to_chunk_ids:
                raise ValueError(
                    f"CRITICAL BUG: Order {order_id} not found in active_orders but order_id_to_chunk_ids still exists: {self.order_id_to_chunk_ids[order_id]}. "
                    f"This indicates incomplete cleanup in _remove_chunk_from_all_structures."
                )
            return

        # Remove all chunks for this order from order book BEFORE removing from active_orders
        # to maintain consistency if any operation fails
        if order_id in self.order_id_to_chunk_ids:
            chunk_ids = list(
                self.order_id_to_chunk_ids[order_id]
            )  # Copy to avoid modification during iteration
            for chunk_id in chunk_ids:
                chunk = self.order_book.pop(chunk_id, None)
                # Remove from sorted order book
                if chunk:
                    self._remove_from_sorted_order_book(chunk)

            # Clean up the mapping
            del self.order_id_to_chunk_ids[order_id]

        # Remove from active orders AFTER chunk cleanup to maintain consistency
        self.active_orders.pop(order_id)

        # Unregister from iceberg state if it was an iceberg/special order
        self.iceberg_state.unregister_iceberg_order(order_id)

    def _add_to_sorted_order_book(self, order: OrderOnBook) -> None:
        """Add order to the appropriate sorted order book."""
        target_time = order.target_time

        if order.order_type == OrderType.BUY:
            if target_time not in self.order_book_buy:
                self.order_book_buy[target_time] = SortedList(key=OrderOnBook.buy_order_key)
            self.order_book_buy[target_time].add(order)
        elif order.order_type == OrderType.SELL:
            if target_time not in self.order_book_sell:
                self.order_book_sell[target_time] = SortedList(key=OrderOnBook.sell_order_key)
            self.order_book_sell[target_time].add(order)

    def _remove_from_sorted_order_book(self, order: OrderOnBook) -> None:
        """Remove order from the appropriate sorted order book."""
        target_time = order.target_time

        if order.order_type == OrderType.BUY and target_time in self.order_book_buy:
            self.order_book_buy[target_time].discard(order)
            # Remove empty entries
            if not self.order_book_buy[target_time]:
                del self.order_book_buy[target_time]
        elif order.order_type == OrderType.SELL and target_time in self.order_book_sell:
            self.order_book_sell[target_time].discard(order)
            # Remove empty entries
            if not self.order_book_sell[target_time]:
                del self.order_book_sell[target_time]

    def validate_order_book_integrity(self) -> None:
        """
        Validate that order book maintains proper price ordering: max_buy_price < min_sell_price.

        In electricity markets, negative prices are possible:
        - Buy at -1.04: willing to pay -1.04 (receive 1.04)
        - Sell at -5.69: willing to sell at -5.69 (pay 5.69)

        For matching: buy_price >= sell_price means trade should occur.
        For non-matching: buy_price < sell_price means no trade.
        """
        n_orders = len(self.order_book)
        n_buy_orders = sum(len(orders) for orders in self.order_book_buy.values())
        n_sell_orders = sum(len(orders) for orders in self.order_book_sell.values())
        # Check for order count consistency
        assert n_orders == n_buy_orders + n_sell_orders, (
            f"Order count mismatch: {n_orders} total vs {n_buy_orders} buy + {n_sell_orders} sell = {n_buy_orders + n_sell_orders}. "
        )

        for target_time in set(self.order_book_buy.keys()) | set(self.order_book_sell.keys()):
            buy_orders = self.order_book_buy.get(target_time, [])
            sell_orders = self.order_book_sell.get(target_time, [])

            if buy_orders and sell_orders:
                # Get highest buy price (first in buy order book due to sorting)
                max_buy_price = buy_orders[0].price
                # Get lowest sell price (first in sell order book due to sorting)
                min_sell_price = sell_orders[0].price

                # If buy price >= sell price, these orders can match and should have been cleared
                if max_buy_price >= min_sell_price:
                    raise ValueError(
                        f"Order book integrity violation at {target_time}: "
                        f"max_buy_price ({max_buy_price}) >= min_sell_price ({min_sell_price}). "
                        f"These orders should have been cleared."
                    )

    def process_new_order(
        self, order: OrderRecord, clearing_time: datetime.datetime
    ) -> list[Trade]:
        """
        Process a new order with immediate clearing against existing orders.

        This method implements single-order clearing where each new order is immediately
        matched against existing orders in the book. The algorithm ensures consistency
        by maintaining all state changes in a single transaction-like operation.

        Args:
            order: The new order to process
            clearing_time: Time when clearing occurs

        Returns:
            List of trades executed
        """
        # Register the order for tracking
        self.iceberg_state.register_iceberg_order(order)
        self.active_orders[order.id] = order

        # Create initial chunks based on order type and mode
        if order.execution_condition == ExecutionCondition.ICEBERG and self.is_operator_mode:
            # In operator mode, split iceberg into all chunks immediately
            chunks = split_iceberg_order(order)
            # Set as fully published in operator mode
            self.iceberg_state.set_published_quantity(order.id, order.quantity)
        else:
            # Create single chunk for regular orders or iceberg in standard mode
            chunk = OrderOnBook(
                original_id=order.id,
                target_time=order.target_time,
                duration_type=order.duration_type,
                price=order.price,
                quantity=order.quantity,
                order_type=order.order_type,
                submission_time=order.submission_time,
            )
            chunks = [chunk]

        # Process each chunk sequentially with consistent state management
        all_trades = []
        for chunk in chunks:
            trades = self._process_single_chunk(chunk, clearing_time)
            all_trades.extend(trades)

        return all_trades

    def _process_single_chunk(
        self, new_chunk: OrderOnBook, clearing_time: datetime.datetime
    ) -> list[Trade]:
        """
        Process a single chunk with consistent state management.

        This method ensures that order_book and sorted order books remain consistent
        throughout the entire processing by managing all state changes atomically.

        Side effects:
        - Adds new_chunk to order_book and sorted books
        - May remove/modify existing chunks during matching
        - May generate new iceberg chunks
        - Updates all tracking structures consistently
        """
        original_order = self.active_orders[new_chunk.original_id]
        trades = []

        # First add the chunk to all tracking structures
        self._add_chunk_to_all_structures(new_chunk)

        # Check FOK condition before any matching
        if original_order.execution_condition == ExecutionCondition.FOK:
            opposing_orders = _get_opposing_orders(
                new_chunk, self.order_book_buy, self.order_book_sell
            )
            if not _can_fill_completely_in_book(new_chunk, opposing_orders, self.iceberg_state):
                # FOK cannot be filled - remove and return no trades
                self._remove_chunk_from_all_structures(new_chunk)
                return []

        # Perform matching with proper state management
        current_chunk: OrderOnBook | None = new_chunk
        while current_chunk is not None:
            opposing_orders = _get_opposing_orders(
                current_chunk, self.order_book_buy, self.order_book_sell
            )
            if not opposing_orders:
                break  # No opposing orders to match

            best_opposing = opposing_orders[0]

            # Check price compatibility
            if not _can_match_orders(current_chunk, best_opposing):
                break  # No more matches possible

            assert self.active_orders[best_opposing.original_id].execution_condition not in (
                ExecutionCondition.FOK,
                ExecutionCondition.IOC,
            )

            # Execute the trade
            trade_quantity = min(current_chunk.quantity, best_opposing.quantity)

            # Get buyer and seller participants from active orders
            current_participant = self.active_orders[current_chunk.original_id].participant
            opposing_participant = self.active_orders[best_opposing.original_id].participant

            if current_chunk.order_type == OrderType.BUY:
                buyer = current_participant
                seller = opposing_participant
            else:
                buyer = opposing_participant
                seller = current_participant

            trade = _create_trade_between_chunks(
                current_chunk,
                best_opposing,
                trade_quantity,
                clearing_time,
                buyer,
                seller,
                current_chunk_is_new=True,
            )
            trades.append(trade)

            # Update quantities after trade
            new_current_quantity = current_chunk.quantity - trade_quantity
            new_opposing_quantity = best_opposing.quantity - trade_quantity

            # Remove both orders from all structures before updating
            self._remove_chunk_from_all_structures(current_chunk)
            self._remove_chunk_from_all_structures(best_opposing)

            # Handle remainders and create new chunks if needed
            current_chunk = self._handle_chunk_remainder_with_condition(
                current_chunk,
                new_current_quantity,
                clearing_time,
                is_incoming_order=True,
                is_ioc=original_order.execution_condition == ExecutionCondition.IOC,
            )
            # Note: opposing order remainder doesn't return a chunk for continued matching
            self._handle_chunk_remainder_with_condition(
                best_opposing,
                new_opposing_quantity,
                clearing_time,
                is_incoming_order=False,
                is_ioc=False,
            )

        if original_order.execution_condition in (
            ExecutionCondition.FOK,
            ExecutionCondition.IOC,
        ):
            self.remove_order(new_chunk.original_id)
        return trades

    def _add_chunk_to_all_structures(self, chunk: OrderOnBook) -> None:
        """Add chunk to all tracking structures consistently.

        Side effects:
        - Adds chunk to order_book dict
        - Adds chunk to appropriate sorted order book
        - Updates order_id_to_chunk_ids mapping
        """
        # Add to main order book
        self.order_book[chunk.chunk_id] = chunk

        # Add to chunk ID mapping
        self.order_id_to_chunk_ids[chunk.original_id].append(chunk.chunk_id)

        # Add to sorted order book
        self._add_to_sorted_order_book(chunk)

    def _remove_chunk_from_all_structures(self, chunk: OrderOnBook) -> None:
        """Remove chunk from all tracking structures consistently.

        IMPORTANT: This method ONLY manages chunk-level structures and should NEVER
        directly modify active_orders. Order removal from active_orders should only
        be done through remove_order() to maintain proper cleanup order.

        Side effects:
        - Removes chunk from order_book dict
        - Removes chunk from sorted order books
        - Updates order_id_to_chunk_ids mapping
        - May clean up empty order_id_to_chunk_ids entries
        """
        # Remove from main order book first
        if chunk.chunk_id in self.order_book:
            del self.order_book[chunk.chunk_id]

        # Remove from sorted order book
        self._remove_from_sorted_order_book(chunk)

        # Update chunk ID mapping
        original_id = chunk.original_id

        # Always remove the chunk_id from the mapping if it exists
        if original_id in self.order_id_to_chunk_ids:
            if chunk.chunk_id in self.order_id_to_chunk_ids[original_id]:
                self.order_id_to_chunk_ids[original_id].remove(chunk.chunk_id)

            # If no more chunks exist for this order, clean up the mapping entry
            # but DO NOT touch active_orders - that's remove_order()'s responsibility
            if not self.order_id_to_chunk_ids[original_id]:
                del self.order_id_to_chunk_ids[original_id]
                # Also clean up iceberg state since no chunks remain
                self.iceberg_state.unregister_iceberg_order(original_id)

    def _handle_chunk_remainder_with_condition(
        self,
        original_chunk: OrderOnBook,
        remaining_quantity: float,
        clearing_time: datetime.datetime,
        is_incoming_order: bool = False,
        is_ioc: bool = False,
    ) -> OrderOnBook | None:
        """Handle chunk remainder after partial fill with pre-determined execution condition.

        Args:
            original_chunk: The original chunk that was partially filled
            remaining_quantity: Quantity left after the trade
            clearing_time: Time when clearing occurs
            is_incoming_order: True if this is the incoming order (new order being processed)
            is_ioc: True if this is an IOC order

        Returns:
            New chunk if remainder exists and should continue matching, None otherwise

        Side effects:
        - May add new chunks to all structures
        - May generate iceberg chunks
        - May remove orders from active_orders (for IOC)
        """
        if remaining_quantity <= 0:
            # Fully consumed - handle IOC completion first
            if is_ioc:
                # Remove IOC order from active_orders as it's fully consumed
                if original_chunk.original_id in self.active_orders:
                    del self.active_orders[original_chunk.original_id]

            # Generate iceberg chunks if needed
            if original_chunk.original_id in self.iceberg_state.iceberg_orders:
                new_iceberg_chunks = _generate_iceberg_chunks(
                    original_chunk, clearing_time, self.iceberg_state
                )
                for iceberg_chunk in new_iceberg_chunks:
                    self._add_chunk_to_all_structures(iceberg_chunk)
            return None

        # Handle IOC remainder - cancel it (no remainder kept)
        if is_ioc:
            # Remove IOC order from active_orders as remainder is cancelled
            if original_chunk.original_id in self.active_orders:
                del self.active_orders[original_chunk.original_id]
            return None

        # Create new chunk for remainder
        new_chunk = OrderOnBook(
            quantity=remaining_quantity,
            **(original_chunk.model_dump(exclude={"chunk_id", "quantity"})),
        )

        # Add new chunk to all structures
        self._add_chunk_to_all_structures(new_chunk)

        # Generate iceberg chunks if needed
        if original_chunk.original_id in self.iceberg_state.iceberg_orders:
            new_iceberg_chunks = _generate_iceberg_chunks(
                original_chunk, clearing_time, self.iceberg_state
            )
            for iceberg_chunk in new_iceberg_chunks:
                self._add_chunk_to_all_structures(iceberg_chunk)

        # Return new chunk for continued matching only if it's the incoming order
        return new_chunk if is_incoming_order else None
