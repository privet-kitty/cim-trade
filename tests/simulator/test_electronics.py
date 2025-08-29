"""
Tests for the electronics simulation module.

This module tests battery operations, SoC calculations, block management,
and imbalance calculations.
"""

import datetime

import pytest

from cim.interface import BatteryProperty
from cim.simulator.electronics import (
    IMBALANCE_PRICE,
    BlockRecord,
    calculate_block_time,
    calculate_imbalance,
    calculate_soc_change_with_losses,
    create_empty_block_record,
    process_block_delivery,
    update_soc_from_delivery,
    validate_battery_constraints,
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
def sample_battery_soc() -> float:
    """Create a sample battery SoC for testing."""
    return 20.0  # 20 MWh (50% of 40 MWh capacity)


class TestBlockRecord:
    """Test cases for BlockRecord dataclass."""

    def test_block_record_initialization(self) -> None:
        """Test BlockRecord initialization with all fields."""
        block_time = datetime.datetime(2023, 1, 1, 10, 0)
        record = BlockRecord(
            block_time=block_time,
            initial_soc=20.0,
            end_soc=22.0,
            sell_volume=5.0,
            sell_income=250.0,
            buy_volume=3.0,
            buy_cost=150.0,
            trading_volume=2.0,
            trading_income=100.0,
            imbalance_volume=0.5,
            imbalance_cost=50.0,
        )

        assert record.block_time == block_time
        assert record.initial_soc == 20.0
        assert record.end_soc == 22.0
        assert record.sell_volume == 5.0
        assert record.sell_income == 250.0
        assert record.buy_volume == 3.0
        assert record.buy_cost == 150.0
        assert record.trading_volume == 2.0
        assert record.trading_income == 100.0
        assert record.imbalance_volume == 0.5
        assert record.imbalance_cost == 50.0
        # Note: required_discharge is now redundant with trading_volume


class TestCalculateBlockTime:
    """Test cases for calculate_block_time function."""

    def test_calculate_block_time_at_hour_start(self) -> None:
        """Test block time calculation when time is exactly at hour start."""
        current_time = datetime.datetime(2023, 1, 1, 10, 0, 0)
        block_time = calculate_block_time(current_time)

        assert block_time == datetime.datetime(2023, 1, 1, 10, 0, 0)

    def test_calculate_block_time_within_hour(self) -> None:
        """Test block time calculation when time is within the hour."""
        current_time = datetime.datetime(2023, 1, 1, 10, 30, 45, 123456)
        block_time = calculate_block_time(current_time)

        assert block_time == datetime.datetime(2023, 1, 1, 10, 0, 0)

    def test_calculate_block_time_near_hour_end(self) -> None:
        """Test block time calculation when time is near hour end."""
        current_time = datetime.datetime(2023, 1, 1, 10, 59, 59, 999999)
        block_time = calculate_block_time(current_time)

        assert block_time == datetime.datetime(2023, 1, 1, 10, 0, 0)

    def test_calculate_block_time_preserves_date_and_hour(self) -> None:
        """Test that block time preserves date and hour information."""
        current_time = datetime.datetime(2023, 12, 31, 23, 45, 30)
        block_time = calculate_block_time(current_time)

        assert block_time.year == 2023
        assert block_time.month == 12
        assert block_time.day == 31
        assert block_time.hour == 23
        assert block_time.minute == 0
        assert block_time.second == 0
        assert block_time.microsecond == 0


class TestCalculateSocChangeWithLosses:
    """Test cases for calculate_soc_change_with_losses function."""

    def test_charging_only(self, sample_battery_property: BatteryProperty) -> None:
        """Test SoC change calculation for charging only."""
        charge_energy = 10.0  # 10 MWh charging
        discharge_energy = 0.0  # No discharging

        soc_change = calculate_soc_change_with_losses(
            charge_energy, discharge_energy, sample_battery_property
        )

        # Expected: 10.0 * (1 - 0.05) = 9.5 MWh increase
        expected_change = 10.0 * (1 - 0.05)
        assert abs(soc_change - expected_change) < 1e-10

    def test_discharging_only(self, sample_battery_property: BatteryProperty) -> None:
        """Test SoC change calculation for discharging only."""
        charge_energy = 0.0  # No charging
        discharge_energy = 8.0  # 8 MWh discharging

        soc_change = calculate_soc_change_with_losses(
            charge_energy, discharge_energy, sample_battery_property
        )

        # Expected: -8.0 / (1 - 0.03) = -8.247 MWh decrease
        expected_change = -8.0 / (1 - 0.03)
        assert abs(soc_change - expected_change) < 1e-10

    def test_simultaneous_charging_and_discharging(
        self, sample_battery_property: BatteryProperty
    ) -> None:
        """Test SoC change calculation with simultaneous charging and discharging."""
        charge_energy = 5.0  # 5 MWh charging
        discharge_energy = 3.0  # 3 MWh discharging

        soc_change = calculate_soc_change_with_losses(
            charge_energy, discharge_energy, sample_battery_property
        )

        # Expected: 5.0 * (1 - 0.05) - 3.0 / (1 - 0.03)
        expected_increase = 5.0 * (1 - 0.05)
        expected_decrease = 3.0 / (1 - 0.03)
        expected_net = expected_increase - expected_decrease

        assert abs(soc_change - expected_net) < 1e-10

    def test_zero_energy(self, sample_battery_property: BatteryProperty) -> None:
        """Test SoC change calculation with zero energy."""
        soc_change = calculate_soc_change_with_losses(0.0, 0.0, sample_battery_property)
        assert soc_change == 0.0

    def test_small_operations(self, sample_battery_property: BatteryProperty) -> None:
        """Test SoC change calculation for small operations."""
        charge_energy = 0.1  # 0.1 MWh charging
        discharge_energy = 0.05  # 0.05 MWh discharging

        soc_change = calculate_soc_change_with_losses(
            charge_energy, discharge_energy, sample_battery_property
        )

        expected_increase = 0.1 * (1 - 0.05)
        expected_decrease = 0.05 / (1 - 0.03)
        expected_net = expected_increase - expected_decrease

        assert abs(soc_change - expected_net) < 1e-10


class TestCalculateImbalance:
    """Test cases for calculate_imbalance function."""

    def test_excess_discharge_positive_imbalance(self) -> None:
        """Test imbalance calculation for excess discharge."""
        actual_discharge = 10.0
        required_discharge = 8.0

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == 2.0  # Excess discharge
        assert imbalance_cost == 2.0 * IMBALANCE_PRICE

    def test_insufficient_discharge_negative_imbalance(self) -> None:
        """Test imbalance calculation for insufficient discharge."""
        actual_discharge = 5.0
        required_discharge = 8.0

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == -3.0  # Insufficient discharge
        assert imbalance_cost == 3.0 * IMBALANCE_PRICE  # Cost is always positive

    def test_exact_discharge_no_imbalance(self) -> None:
        """Test imbalance calculation when discharge matches requirement."""
        actual_discharge = 8.0
        required_discharge = 8.0

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == 0.0
        assert imbalance_cost == 0.0

    def test_zero_discharge_zero_requirement(self) -> None:
        """Test imbalance calculation with zero values."""
        actual_discharge = 0.0
        required_discharge = 0.0

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == 0.0
        assert imbalance_cost == 0.0

    def test_negative_discharge_charging(self) -> None:
        """Test imbalance calculation with negative discharge (charging)."""
        actual_discharge = -2.0  # Charging instead of discharging
        required_discharge = 5.0

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == -7.0  # Large deficit
        assert imbalance_cost == 7.0 * IMBALANCE_PRICE

    def test_small_imbalance_ignored(self) -> None:
        """Test that very small imbalances (< 1e-6 MWh) are treated as zero."""
        # Test positive small imbalance
        actual_discharge = 5.0000005  # 5.0000005 MWh
        required_discharge = 5.0  # 5.0 MWh
        # Difference = 5e-7 MWh < 1e-6 MWh threshold

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == 0.0  # Should be treated as zero
        assert imbalance_cost == 0.0

        # Test negative small imbalance
        actual_discharge = 4.9999995  # 4.9999995 MWh
        required_discharge = 5.0  # 5.0 MWh
        # Difference = -5e-7 MWh, abs = 5e-7 < 1e-6 MWh threshold

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert imbalance_volume == 0.0  # Should be treated as zero
        assert imbalance_cost == 0.0

    def test_threshold_boundary_imbalance(self) -> None:
        """Test imbalance exactly at the 1e-6 MWh threshold."""
        # Test exactly at threshold (should not be ignored)
        actual_discharge = 5.000001  # 5.000001 MWh
        required_discharge = 5.0  # 5.0 MWh
        # Difference = 1e-6 MWh = exactly at threshold

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert (
            abs(imbalance_volume - 1e-6) < 1e-10
        )  # Should not be ignored (allowing for floating point precision)
        assert abs(imbalance_cost - 1e-6 * IMBALANCE_PRICE) < 1e-6

        # Test slightly above threshold
        actual_discharge = 5.000002  # 5.000002 MWh
        required_discharge = 5.0  # 5.0 MWh
        # Difference = 2e-6 MWh > 1e-6 MWh threshold

        imbalance_volume, imbalance_cost = calculate_imbalance(actual_discharge, required_discharge)

        assert abs(imbalance_volume - 2e-6) < 1e-10  # Should not be ignored
        assert abs(imbalance_cost - 2e-6 * IMBALANCE_PRICE) < 1e-6


class TestUpdateSocFromDelivery:
    """Test cases for update_soc_from_delivery function."""

    def test_discharge_delivery(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test battery SoC update for discharge delivery (positive net_delivery)."""
        initial_soc = sample_battery_soc
        net_delivery = 5.0  # 5 MWh discharge

        new_soc = update_soc_from_delivery(
            sample_battery_soc,
            net_delivery,
            sample_battery_property,
        )

        # SoC decrease = 5 / (1 - 0.03) = 5.15 MWh
        expected_soc = initial_soc - 5.0 / (1 - 0.03)

        assert abs(new_soc - expected_soc) < 1e-10
        # Original SoC should be unchanged (immutable)
        assert sample_battery_soc == initial_soc

    def test_charge_delivery(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test battery SoC update for charge delivery (negative net_delivery)."""
        initial_soc = sample_battery_soc
        net_delivery = -3.0  # 3 MWh charge

        new_soc = update_soc_from_delivery(
            sample_battery_soc,
            net_delivery,
            sample_battery_property,
        )

        # SoC increase = 3.0 * (1 - 0.05) = 2.85 MWh
        expected_soc = initial_soc + 3.0 * (1 - 0.05)

        assert abs(new_soc - expected_soc) < 1e-10
        # Original SoC should be unchanged (immutable)
        assert sample_battery_soc == initial_soc

    def test_soc_bounds_upper_limit(self, sample_battery_property: BatteryProperty) -> None:
        """Test that SoC is clamped to upper limit."""
        current_soc = 39.0  # Near capacity
        net_delivery = -10.0  # Large charge

        new_soc = update_soc_from_delivery(current_soc, net_delivery, sample_battery_property)

        # Should be clamped to rated capacity
        assert new_soc == sample_battery_property.rated_capacity

    def test_soc_bounds_lower_limit(self, sample_battery_property: BatteryProperty) -> None:
        """Test that SoC is clamped to lower limit."""
        current_soc = 1.0  # Near empty
        net_delivery = 10.0  # Large discharge

        new_soc = update_soc_from_delivery(current_soc, net_delivery, sample_battery_property)

        # Should be clamped to 0
        assert new_soc == 0.0

    def test_zero_delivery_no_change(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test that zero delivery results in no SoC change."""
        initial_soc = sample_battery_soc
        net_delivery = 0.0

        new_soc = update_soc_from_delivery(
            sample_battery_soc,
            net_delivery,
            sample_battery_property,
        )

        # SoC should remain unchanged
        assert abs(new_soc - initial_soc) < 1e-10


class TestCreateEmptyBlockRecord:
    """Test cases for create_empty_block_record function."""

    def test_create_empty_block_record(self) -> None:
        """Test creation of empty block record."""
        block_time = datetime.datetime(2023, 1, 1, 15, 0)
        initial_soc = 25.5
        end_soc = 25.5  # No change for empty block

        record = create_empty_block_record(block_time, initial_soc, end_soc)

        assert record.block_time == block_time
        assert record.initial_soc == initial_soc
        assert record.end_soc == end_soc
        assert record.sell_volume == 0.0
        assert record.sell_income == 0.0
        assert record.buy_volume == 0.0
        assert record.buy_cost == 0.0
        assert record.trading_volume == 0.0
        assert record.trading_income == 0.0
        assert record.imbalance_volume == 0.0
        assert record.imbalance_cost == 0.0
        # Note: required_discharge field removed as redundant with trading_volume

    def test_create_empty_block_record_different_values(self) -> None:
        """Test creation of empty block record with different initial values."""
        block_time = datetime.datetime(2023, 6, 15, 3, 0)
        initial_soc = 0.0  # Empty battery
        end_soc = 0.0  # Still empty for empty block

        record = create_empty_block_record(block_time, initial_soc, end_soc)

        assert record.block_time == block_time
        assert record.initial_soc == 0.0
        # All other fields should still be zero
        assert record.sell_volume == 0.0
        # Note: required_discharge field removed as redundant with trading_volume


class TestValidateBatteryConstraints:
    """Test cases for validate_battery_constraints function."""

    def test_valid_discharge_within_limits(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation for valid discharge within energy and SoC limits."""
        charge_energy = 0.0
        discharge_energy = 5.0  # Within 10 MW limit

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is True

    def test_valid_charge_within_limits(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation for valid charge within energy and SoC limits."""
        charge_energy = 8.0  # Within 10 MW limit
        discharge_energy = 0.0

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is True

    def test_invalid_discharge_exceeds_power_limit(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation fails for discharge exceeding power limit."""
        charge_energy = 0.0
        discharge_energy = 15.0  # Exceeds 10 MW limit

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is False

    def test_invalid_charge_exceeds_power_limit(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation fails for charge exceeding power limit."""
        charge_energy = 12.0  # Exceeds 10 MW limit
        discharge_energy = 0.0

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is False

    def test_invalid_discharge_would_exceed_soc_lower_limit(
        self, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation fails for discharge that would make SoC negative."""
        current_soc = 2.0  # Low SoC
        charge_energy = 0.0
        discharge_energy = 5.0  # Would cause SoC to go below 0

        is_valid = validate_battery_constraints(
            current_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is False

    def test_invalid_charge_would_exceed_soc_upper_limit(
        self, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation fails for charge that would exceed SoC capacity."""
        current_soc = 38.0  # High SoC (38/40 MWh)
        charge_energy = 5.0  # Large charge would exceed capacity
        discharge_energy = 0.0

        is_valid = validate_battery_constraints(
            current_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is False

    def test_valid_zero_energy(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation for zero energy operation."""
        charge_energy = 0.0
        discharge_energy = 0.0

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is True

    def test_edge_case_exactly_at_power_limit(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation at exactly the power limit."""
        charge_energy = 0.0
        discharge_energy = 10.0  # Exactly at 10 MW limit

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is True

    def test_edge_case_exactly_at_charge_power_limit(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation at exactly the charge power limit."""
        charge_energy = 10.0  # Exactly at 10 MW limit
        discharge_energy = 0.0

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is True

    def test_simultaneous_charge_discharge_valid(
        self, sample_battery_soc: float, sample_battery_property: BatteryProperty
    ) -> None:
        """Test validation for simultaneous charge and discharge within limits."""
        charge_energy = 3.0
        discharge_energy = 2.0

        is_valid = validate_battery_constraints(
            sample_battery_soc, charge_energy, discharge_energy, sample_battery_property
        )

        assert is_valid is True


class TestProcessBlockDelivery:
    """Test cases for process_block_delivery function."""

    def test_no_delivery_required(self) -> None:
        """Test process_block_delivery with zero delivery."""
        current_soc = 1.0
        battery_property = BatteryProperty(
            rated_power=1.0, rated_capacity=2.0, charging_loss_rate=0.05, discharging_loss_rate=0.05
        )

        new_soc, actual_delivery, imbalance_volume, imbalance_cost = process_block_delivery(
            current_soc, 0.0, battery_property
        )

        assert new_soc == 1.0  # No change
        assert actual_delivery == 0.0
        assert imbalance_volume == 0.0
        assert imbalance_cost == 0.0

    def test_charging_delivery_no_constraints(self) -> None:
        """Test process_block_delivery with charging (negative delivery) within constraints."""
        current_soc = 1.0
        battery_property = BatteryProperty(
            rated_power=1.0, rated_capacity=2.0, charging_loss_rate=0.05, discharging_loss_rate=0.05
        )
        required_delivery = -0.5  # Charge 0.5 MWh

        new_soc, actual_delivery, imbalance_volume, imbalance_cost = process_block_delivery(
            current_soc, required_delivery, battery_property
        )

        # SoC should increase by 0.5 * (1 - 0.05) = 0.475
        expected_soc = 1.0 + 0.5 * (1 - 0.05)
        assert abs(new_soc - expected_soc) < 1e-6

        # Actual delivery should equal required delivery (no constraints)
        assert abs(actual_delivery - required_delivery) < 1e-6

        # No imbalance expected
        assert abs(imbalance_volume) < 1e-6
        assert abs(imbalance_cost) < 1e-6

    def test_discharging_delivery_no_constraints(self) -> None:
        """Test process_block_delivery with discharging (positive delivery) within constraints."""
        current_soc = 1.5
        battery_property = BatteryProperty(
            rated_power=1.0, rated_capacity=2.0, charging_loss_rate=0.05, discharging_loss_rate=0.05
        )
        required_delivery = 0.5  # Discharge 0.5 MWh

        new_soc, actual_delivery, imbalance_volume, imbalance_cost = process_block_delivery(
            current_soc, required_delivery, battery_property
        )

        # SoC should decrease by 0.5 / (1 - 0.05) = 0.526...
        expected_soc = 1.5 - 0.5 / (1 - 0.05)
        assert abs(new_soc - expected_soc) < 1e-6

        # Actual delivery should equal required delivery (no constraints)
        assert abs(actual_delivery - required_delivery) < 1e-6

        # No imbalance expected
        assert abs(imbalance_volume) < 1e-6
        assert abs(imbalance_cost) < 1e-6

    def test_charging_delivery_with_upper_limit_constraint(self) -> None:
        """Test process_block_delivery with charging constrained by upper SoC limit."""
        current_soc = 1.9
        battery_property = BatteryProperty(
            rated_power=1.0, rated_capacity=2.0, charging_loss_rate=0.05, discharging_loss_rate=0.05
        )
        required_delivery = -0.5  # Try to charge 0.5 MWh, but will be constrained

        new_soc, actual_delivery, imbalance_volume, imbalance_cost = process_block_delivery(
            current_soc, required_delivery, battery_property
        )

        # SoC should be clamped to rated_capacity (2.0)
        assert new_soc == 2.0

        # Actual delivery should be less than required due to constraint
        assert actual_delivery > required_delivery  # Less negative (smaller magnitude)

        # Should have positive imbalance (under-charged)
        assert imbalance_volume > 0
        assert imbalance_cost > 0

    def test_discharging_delivery_with_lower_limit_constraint(self) -> None:
        """Test process_block_delivery with discharging constrained by lower SoC limit."""
        current_soc = 0.1
        battery_property = BatteryProperty(
            rated_power=1.0, rated_capacity=2.0, charging_loss_rate=0.05, discharging_loss_rate=0.05
        )
        required_delivery = 0.5  # Try to discharge 0.5 MWh, but will be constrained

        new_soc, actual_delivery, imbalance_volume, imbalance_cost = process_block_delivery(
            current_soc, required_delivery, battery_property
        )

        # SoC should be clamped to 0.0
        assert new_soc == 0.0

        # Actual delivery should be less than required due to constraint
        assert actual_delivery < required_delivery

        # Should have negative imbalance (under-discharged)
        assert imbalance_volume < 0
        assert imbalance_cost > 0
