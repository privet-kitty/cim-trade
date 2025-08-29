"""
Tests for daylight saving time handling in reader.py
"""

import datetime
import pytest

from cim.interface import DurationType
from cim.reader import _parse_datetime_with_dst, _parse_target_time_and_duration


class TestDaylightSavingTimeHandling:
    """Test DST A/B time parsing functionality."""

    def test_parse_datetime_with_dst_no_suffix(self) -> None:
        """Test parsing regular datetime without DST suffix."""
        datetime_str = "20231029 01:00"
        result = _parse_datetime_with_dst(datetime_str)
        expected = datetime.datetime(2023, 10, 29, 1, 0)
        assert result == expected

    def test_parse_datetime_with_dst_suffix_a(self) -> None:
        """Test parsing datetime with DST suffix A."""
        datetime_str = "20231029 02:00A"
        result = _parse_datetime_with_dst(datetime_str)
        expected = datetime.datetime(2023, 10, 29, 2, 0)
        assert result == expected

    def test_parse_datetime_with_dst_suffix_b(self) -> None:
        """Test parsing datetime with DST suffix B."""
        datetime_str = "20231029 02:00B"
        result = _parse_datetime_with_dst(datetime_str)
        expected = datetime.datetime(2023, 10, 29, 2, 0)
        assert result == expected

    def test_parse_datetime_with_dst_whitespace(self) -> None:
        """Test parsing datetime with DST suffix and whitespace."""
        datetime_str = "  20231029 02:00A  "
        result = _parse_datetime_with_dst(datetime_str)
        expected = datetime.datetime(2023, 10, 29, 2, 0)
        assert result == expected

    def test_parse_target_time_and_duration_regular_hour(self) -> None:
        """Test parsing regular 1-hour contract."""
        contract_str = "20231029 01:00-20231029 02:00"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 1, 0)
        assert duration_type == DurationType.HOUR

    def test_parse_target_time_and_duration_regular_quarter_hour(self) -> None:
        """Test parsing regular 15-minute contract."""
        contract_str = "20231029 01:00-20231029 01:15"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 1, 0)
        assert duration_type == DurationType.QUARTER_HOUR

    def test_parse_target_time_and_duration_dst_before_transition(self) -> None:
        """Test parsing contract before DST transition (1:00-2:00A)."""
        contract_str = "20231029 01:00-20231029 02:00A"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 1, 0)
        assert duration_type == DurationType.HOUR

    def test_parse_target_time_and_duration_dst_after_transition(self) -> None:
        """Test parsing contract after DST transition (2:00B-3:00)."""
        contract_str = "20231029 02:00B-20231029 03:00"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 2, 0)
        assert duration_type == DurationType.HOUR

    def test_parse_target_time_and_duration_dst_ignored_contract(self) -> None:
        """Test that DST A-B contracts for the same time are ignored."""
        contract_str = "20231029 02:00A-20231029 02:00B"
        result = _parse_target_time_and_duration(contract_str)

        assert result is None

    def test_parse_target_time_and_duration_dst_different_times(self) -> None:
        """Test DST A-B contracts for different times (should not be ignored)."""
        contract_str = "20231029 01:00A-20231029 02:00B"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 1, 0)
        assert duration_type == DurationType.HOUR

    def test_parse_target_time_and_duration_dst_mixed_cases(self) -> None:
        """Test various DST cases to ensure robustness."""
        test_cases = [
            (
                "20231029 00:00-20231029 01:00",
                (datetime.datetime(2023, 10, 29, 0, 0), DurationType.HOUR),
            ),
            (
                "20231029 01:00A-20231029 02:00A",
                (datetime.datetime(2023, 10, 29, 1, 0), DurationType.HOUR),
            ),
            (
                "20231029 02:00A-20231029 03:00A",
                (datetime.datetime(2023, 10, 29, 2, 0), DurationType.HOUR),
            ),
            (
                "20231029 02:00B-20231029 03:00B",
                (datetime.datetime(2023, 10, 29, 2, 0), DurationType.HOUR),
            ),
            (
                "20231029 03:00A-20231029 04:00A",
                (datetime.datetime(2023, 10, 29, 3, 0), DurationType.HOUR),
            ),
            (
                "20231029 03:00B-20231029 04:00B",
                (datetime.datetime(2023, 10, 29, 3, 0), DurationType.HOUR),
            ),
        ]

        for contract_str, expected in test_cases:
            result = _parse_target_time_and_duration(contract_str)
            assert result is not None
            assert result == expected

    def test_parse_target_time_and_duration_dst_ignored_cases(self) -> None:
        """Test cases that should be ignored."""
        ignored_cases = [
            "20231029 02:00A-20231029 02:00B",  # Same time A-B
            "20231029 01:00A-20231029 01:00B",  # Same time A-B (different hour)
            "20231029 03:00A-20231029 03:00B",  # Same time A-B (different hour)
        ]

        for contract_str in ignored_cases:
            result = _parse_target_time_and_duration(contract_str)
            assert result is None

    def test_parse_target_time_and_duration_quarter_hour_with_dst(self) -> None:
        """Test parsing quarter-hour contracts with DST suffixes."""
        contract_str = "20231029 02:00A-20231029 02:15A"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 2, 0)
        assert duration_type == DurationType.QUARTER_HOUR

    def test_parse_target_time_and_duration_two_hour_with_dst(self) -> None:
        """Test parsing 2-hour contracts with DST (should be converted to 1-hour)."""
        contract_str = "20231029 00:00-20231029 02:00A"
        result = _parse_target_time_and_duration(contract_str)

        assert result is not None
        target_time, duration_type = result
        assert target_time == datetime.datetime(2023, 10, 29, 0, 0)
        assert duration_type == DurationType.HOUR  # 2-hour contracts are converted to 1-hour

    def test_parse_target_time_and_duration_invalid_duration(self) -> None:
        """Test that invalid durations raise ValueError."""
        contract_str = "20231029 01:00-20231029 04:00"  # 3 hours

        with pytest.raises(ValueError, match="Unsupported contract duration"):
            _parse_target_time_and_duration(contract_str)
