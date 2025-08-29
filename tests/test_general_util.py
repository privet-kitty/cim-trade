"""
Tests for general utility functions.
"""

from cim.general_util import flatten_dict, unflatten_dict


class TestFlattenDict:
    """Test the flatten_dict function."""

    def test_empty_dict(self) -> None:
        """Test flattening an empty dictionary."""
        assert flatten_dict({}) == {}

    def test_flat_dict(self) -> None:
        """Test flattening a dictionary that's already flat."""
        input_dict = {"a": 1, "b": "hello", "c": 3.14}
        expected = {"a": 1, "b": "hello", "c": 3.14}
        assert flatten_dict(input_dict) == expected

    def test_single_level_nesting(self) -> None:
        """Test flattening a dictionary with one level of nesting."""
        input_dict = {"a": {"b": 1, "c": 2}, "d": 3}
        expected = {"a.b": 1, "a.c": 2, "d": 3}
        assert flatten_dict(input_dict) == expected

    def test_multiple_level_nesting(self) -> None:
        """Test flattening a dictionary with multiple levels of nesting."""
        input_dict = {"a": {"b": {"c": 1, "d": 2}, "e": 3}, "f": 4}
        expected = {"a.b.c": 1, "a.b.d": 2, "a.e": 3, "f": 4}
        assert flatten_dict(input_dict) == expected

    def test_counterparty_example(self) -> None:
        """Test flattening with counterparty structure like in our use case."""
        input_dict = {
            "trade_time": "2023-01-01T10:00:00",
            "target_time": "2023-01-01T11:00:00",
            "price": 50.0,
            "quantity": 2.5,
            "counterparty": {"zone": "ES", "agent": "TRADER", "unit": "U1"},
        }
        expected = {
            "trade_time": "2023-01-01T10:00:00",
            "target_time": "2023-01-01T11:00:00",
            "price": 50.0,
            "quantity": 2.5,
            "counterparty.zone": "ES",
            "counterparty.agent": "TRADER",
            "counterparty.unit": "U1",
        }
        assert flatten_dict(input_dict) == expected

    def test_custom_separator(self) -> None:
        """Test flattening with custom separator."""
        input_dict = {"a": {"b": 1, "c": 2}, "d": 3}
        expected = {"a_b": 1, "a_c": 2, "d": 3}
        assert flatten_dict(input_dict, sep="_") == expected

    def test_mixed_types(self) -> None:
        """Test flattening with mixed value types."""
        input_dict = {
            "str_val": "hello",
            "int_val": 42,
            "float_val": 3.14,
            "bool_val": True,
            "none_val": None,
            "list_val": [1, 2, 3],
            "nested": {"inner_str": "world", "inner_int": 100},
        }
        expected = {
            "str_val": "hello",
            "int_val": 42,
            "float_val": 3.14,
            "bool_val": True,
            "none_val": None,
            "list_val": [1, 2, 3],
            "nested.inner_str": "world",
            "nested.inner_int": 100,
        }
        assert flatten_dict(input_dict) == expected

    def test_empty_nested_dict(self) -> None:
        """Test flattening with empty nested dictionaries."""
        input_dict = {"a": {}, "b": {"c": {}}, "d": 1}
        expected = {"d": 1}
        assert flatten_dict(input_dict) == expected


class TestUnflattenDict:
    """Test the unflatten_dict function."""

    def test_empty_dict(self) -> None:
        """Test unflattening an empty dictionary."""
        assert unflatten_dict({}) == {}

    def test_flat_dict(self) -> None:
        """Test unflattening a dictionary that's already flat."""
        input_dict = {"a": 1, "b": "hello", "c": 3.14}
        expected = {"a": 1, "b": "hello", "c": 3.14}
        assert unflatten_dict(input_dict) == expected

    def test_single_level_nesting(self) -> None:
        """Test unflattening a dictionary with one level of nesting."""
        input_dict = {"a.b": 1, "a.c": 2, "d": 3}
        expected = {"a": {"b": 1, "c": 2}, "d": 3}
        assert unflatten_dict(input_dict) == expected

    def test_multiple_level_nesting(self) -> None:
        """Test unflattening a dictionary with multiple levels of nesting."""
        input_dict = {"a.b.c": 1, "a.b.d": 2, "a.e": 3, "f": 4}
        expected = {"a": {"b": {"c": 1, "d": 2}, "e": 3}, "f": 4}
        assert unflatten_dict(input_dict) == expected

    def test_counterparty_example(self) -> None:
        """Test unflattening with counterparty structure like in our use case."""
        input_dict = {
            "trade_time": "2023-01-01T10:00:00",
            "target_time": "2023-01-01T11:00:00",
            "price": 50.0,
            "quantity": 2.5,
            "counterparty.zone": "ES",
            "counterparty.agent": "TRADER",
            "counterparty.unit": "U1",
        }
        expected = {
            "trade_time": "2023-01-01T10:00:00",
            "target_time": "2023-01-01T11:00:00",
            "price": 50.0,
            "quantity": 2.5,
            "counterparty": {"zone": "ES", "agent": "TRADER", "unit": "U1"},
        }
        assert unflatten_dict(input_dict) == expected

    def test_custom_separator(self) -> None:
        """Test unflattening with custom separator."""
        input_dict = {"a_b": 1, "a_c": 2, "d": 3}
        expected = {"a": {"b": 1, "c": 2}, "d": 3}
        assert unflatten_dict(input_dict, sep="_") == expected

    def test_mixed_types(self) -> None:
        """Test unflattening with mixed value types."""
        input_dict = {
            "str_val": "hello",
            "int_val": 42,
            "float_val": 3.14,
            "bool_val": True,
            "none_val": None,
            "list_val": [1, 2, 3],
            "nested.inner_str": "world",
            "nested.inner_int": 100,
        }
        expected = {
            "str_val": "hello",
            "int_val": 42,
            "float_val": 3.14,
            "bool_val": True,
            "none_val": None,
            "list_val": [1, 2, 3],
            "nested": {"inner_str": "world", "inner_int": 100},
        }
        assert unflatten_dict(input_dict) == expected

    def test_roundtrip_consistency(self) -> None:
        """Test that flatten and unflatten are inverse operations."""
        original = {"a": {"b": 1, "c": 2}, "d": 3, "e": {"f": {"g": 4}}, "h": "hello"}

        # Flatten then unflatten should return original
        flattened = flatten_dict(original)
        unflattened = unflatten_dict(flattened)
        assert unflattened == original

        # Test the other direction
        flat_dict = {"x.y": 1, "x.z": 2, "w": 3}
        nested = unflatten_dict(flat_dict)
        re_flattened = flatten_dict(nested)
        assert re_flattened == flat_dict
