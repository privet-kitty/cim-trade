from cim.interface import ExecutionCondition, OrderOnBook, OrderRecord


def split_iceberg_order(order: OrderRecord) -> list[OrderOnBook]:
    """
    Split an iceberg order into multiple OrderOnBook entries.

    Args:
        order: The original iceberg order to split

    Returns:
        List of OrderOnBook entries representing the iceberg order chunks
    """
    if order.execution_condition != ExecutionCondition.ICEBERG:
        raise ValueError("Order must be an ICEBERG order")

    if order.reduced_quantity is None or order.reduced_quantity <= 0:
        raise ValueError("ICEBERG order must have valid reduced_quantity")

    chunks = []

    # In operator mode, create multiple chunks based on reduced_quantity
    remaining_quantity = order.quantity
    chunk_number = 0

    while remaining_quantity > 0:
        # Calculate quantity for this chunk
        chunk_quantity = min(order.reduced_quantity, remaining_quantity)

        # Calculate price for this chunk
        price_delta = (order.peak_price_delta or 0.0) * chunk_number
        chunk_price = order.price + price_delta

        # Create OrderOnBook for this chunk
        chunk = OrderOnBook(
            original_id=order.id,
            target_time=order.target_time,
            duration_type=order.duration_type,
            price=chunk_price,
            quantity=chunk_quantity,
            order_type=order.order_type,
            submission_time=order.submission_time,
        )
        chunks.append(chunk)

        remaining_quantity -= chunk_quantity
        chunk_number += 1

    return chunks
