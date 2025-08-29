import threading
from typing import Any


def flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """
    Flatten a nested dictionary.

    Converts nested dictionaries into a flat dictionary with dot-separated keys.
    For example: {"a": {"b": 1}} becomes {"a.b": 1}

    Args:
        d: Dictionary to flatten
        parent_key: Parent key prefix for recursion
        sep: Separator to use between key levels

    Returns:
        Flattened dictionary with dot-separated keys

    Examples:
        >>> flatten_dict({"a": {"b": 1, "c": 2}, "d": 3})
        {"a.b": 1, "a.c": 2, "d": 3}

        >>> flatten_dict({"counterparty": {"zone": "ES", "agent": "TRADER", "unit": "U1"}})
        {"counterparty.zone": "ES", "counterparty.agent": "TRADER", "counterparty.unit": "U1"}
    """
    items: list[tuple[str, Any]] = []

    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k

        if isinstance(v, dict):
            # Recursively flatten nested dictionaries
            items.extend(flatten_dict(v, new_key, sep).items())
        else:
            # Add non-dictionary values directly
            items.append((new_key, v))

    return dict(items)


def unflatten_dict(d: dict[str, Any], sep: str = ".") -> dict[str, Any]:
    """
    Unflatten a flat dictionary with dot-separated keys back to nested structure.

    This is the inverse operation of flatten_dict.
    For example: {"a.b": 1} becomes {"a": {"b": 1}}

    Args:
        d: Flat dictionary to unflatten
        sep: Separator used in the keys

    Returns:
        Nested dictionary

    Examples:
        >>> unflatten_dict({"a.b": 1, "a.c": 2, "d": 3})
        {"a": {"b": 1, "c": 2}, "d": 3}

        >>> unflatten_dict({"counterparty.zone": "ES", "counterparty.agent": "TRADER", "price": 50.0})
        {"counterparty": {"zone": "ES", "agent": "TRADER"}, "price": 50.0}
    """
    result: dict[str, Any] = {}

    for key, value in d.items():
        # Split the key by separator
        parts = key.split(sep)

        # Navigate/create nested dictionary structure
        current = result
        for part in parts[:-1]:  # All parts except the last
            if part not in current:
                current[part] = {}
            current = current[part]

        # Set the final value
        current[parts[-1]] = value

    return result


class UniqueIDGenerator:
    """A class to generate unique IDs for order records."""

    def __init__(self) -> None:
        self._counter: int = 0
        self._lock = threading.Lock()

    def get(self) -> int:
        """Get a unique ID for the order record."""
        with self._lock:
            self._counter += 1
            return self._counter
