"""
Electronics simulation module for battery charge/discharge operations.

This module handles the simulation of battery operations, including:
- State of Charge (SoC) calculations with losses
- Imbalance calculations
- Block time management
"""

import datetime

from pydantic import BaseModel

from cim.interface import BatteryProperty

# Constants
IMBALANCE_PRICE = 1000.0  # EUR/MWh


class BlockRecord(BaseModel):
    """Record of battery operations and market activities for a single time block."""

    block_time: datetime.datetime  # Start time of the 1-hour block
    initial_soc: float  # SoC at block start (MWh)
    end_soc: float  # SoC at block end (MWh)

    # Net trading (sell - buy)
    trading_volume: float  # MWh (positive = net selling/discharge)
    trading_income: float  # EUR (positive = net income)

    # Trading volumes and values (updated at trade execution time)
    sell_volume: float  # MWh (positive for selling)
    sell_income: float  # EUR (positive income from selling)
    buy_volume: float  # MWh (positive for buying)
    buy_cost: float  # EUR (positive cost for buying)

    # Imbalance (calculated at block boundary)
    imbalance_volume: float  # MWh (positive = excess imbalance)
    imbalance_cost: float  # EUR (always positive cost)


def calculate_block_time(current_time: datetime.datetime) -> datetime.datetime:
    """
    Calculate the block time (1-hour block start) for a given time.

    Args:
        current_time: Current simulation time

    Returns:
        Block start time (hour component set to start of hour)

    Example:
        If current_time is 21:04, returns 21:00
    """
    return current_time.replace(minute=0, second=0, microsecond=0)


def calculate_soc_change_with_losses(
    charge_energy_mwh: float, discharge_energy_mwh: float, battery_property: BatteryProperty
) -> float:
    """
    Calculate SoC change considering charging/discharging losses.

    Args:
        charge_energy_mwh: Charging energy in MWh (positive = charging)
        discharge_energy_mwh: Discharging energy in MWh (positive = discharging)
        battery_property: Battery specifications including loss rates

    Returns:
        SoC change in MWh. Positive = SoC increase, Negative = SoC decrease

    Logic:
        - Charging: SoC increases by charge_energy * (1 - charging_loss_rate)
        - Discharging: SoC decreases by discharge_energy / (1 - discharging_loss_rate)
    """
    soc_increase = charge_energy_mwh * (1 - battery_property.charging_loss_rate)
    soc_decrease = discharge_energy_mwh / (1 - battery_property.discharging_loss_rate)
    return soc_increase - soc_decrease


def calculate_imbalance(actual_discharge: float, required_discharge: float) -> tuple[float, float]:
    """
    Calculate imbalance volume and cost.

    Args:
        actual_discharge: Actual discharge amount in MWh
        required_discharge: Required discharge amount in MWh

    Returns:
        Tuple of (imbalance_volume, imbalance_cost)
        - imbalance_volume: MWh (positive = excess discharge)
        - imbalance_cost: EUR (always positive)

    Logic:
        - Excess discharge (positive imbalance): actual > required
        - Insufficient discharge (negative imbalance): actual < required
        - Cost is always positive: |imbalance| * IMBALANCE_PRICE
        - Imbalances < 1e-6 MWh (1 Wh) are treated as zero
    """
    imbalance_volume = actual_discharge - required_discharge

    # Ignore very small imbalances (< 1e-6 MWh = 1 Wh)
    if abs(imbalance_volume) < 1e-6:
        imbalance_volume = 0.0
        imbalance_cost = 0.0
    else:
        imbalance_cost = abs(imbalance_volume) * IMBALANCE_PRICE

    return imbalance_volume, imbalance_cost


def create_empty_block_record(
    block_time: datetime.datetime, initial_soc: float, end_soc: float
) -> BlockRecord:
    """
    Create an empty block record with initial values.

    Args:
        block_time: Start time of the block
        initial_soc: SoC at block start
        end_soc: SoC at block end

    Returns:
        BlockRecord with zero values for all trading and imbalance fields
    """
    return BlockRecord(
        block_time=block_time,
        initial_soc=initial_soc,
        end_soc=end_soc,
        sell_volume=0.0,
        sell_income=0.0,
        buy_volume=0.0,
        buy_cost=0.0,
        trading_volume=0.0,
        trading_income=0.0,
        imbalance_volume=0.0,
        imbalance_cost=0.0,
    )


def validate_battery_constraints(
    current_soc: float,
    charge_energy_mwh: float,
    discharge_energy_mwh: float,
    battery_property: BatteryProperty,
) -> bool:
    """
    Validate that the requested energy operation is within battery constraints.

    Args:
        current_soc: Current battery SoC in MWh
        charge_energy_mwh: Charging energy in MWh (positive = charging)
        discharge_energy_mwh: Discharging energy in MWh (positive = discharging)
        battery_property: Battery specifications

    Returns:
        True if operation is valid, False otherwise

    Constraints:
        - Energy within rated power limits (assuming 1-hour operation)
        - SoC would remain within capacity limits after operation
    """
    # Check energy limits (assuming 1-hour operation, so MWh = MW numerically)
    if charge_energy_mwh > battery_property.rated_power:
        return False
    if discharge_energy_mwh > battery_property.rated_power:
        return False

    # Check SoC limits after operation
    soc_change = calculate_soc_change_with_losses(
        charge_energy_mwh, discharge_energy_mwh, battery_property
    )
    new_soc = current_soc + soc_change

    if new_soc < 0.0 or new_soc > battery_property.rated_capacity:
        return False

    return True


def update_soc_from_delivery(
    current_soc: float,
    net_delivery: float,
    battery_property: BatteryProperty,
) -> float:
    """
    Calculate new battery SoC based on net delivery obligation.

    Args:
        current_soc: Current battery SoC in MWh
        net_delivery: Net delivery obligation in MWh (positive = discharge, negative = charge)
        battery_property: Battery specifications

    Returns:
        New SoC in MWh
    """
    if net_delivery > 0:
        # Positive = discharge (we're selling energy)
        charge_energy = 0.0
        discharge_energy = net_delivery
    else:
        # Negative = charge (we're buying energy)
        charge_energy = -net_delivery
        discharge_energy = 0.0

    # Calculate SoC change with losses
    soc_change = calculate_soc_change_with_losses(charge_energy, discharge_energy, battery_property)

    # Calculate new SoC
    new_soc = current_soc + soc_change

    # Ensure SoC stays within bounds
    new_soc = max(0.0, min(new_soc, battery_property.rated_capacity))

    return new_soc


def process_block_delivery(
    current_soc: float, required_delivery: float, battery_property: BatteryProperty
) -> tuple[float, float, float, float]:
    """
    Process block delivery, calculating actual delivery and imbalance.

    Args:
        current_soc: Current battery SoC in MWh
        required_delivery: Required delivery amount from trades (positive = discharge, negative = charge)
        battery_property: Battery specifications
        current_time: Current time

    Returns:
        Tuple of (new_soc, actual_delivery, imbalance_volume, imbalance_cost)
    """
    if abs(required_delivery) < 1e-6:
        # No delivery required
        return current_soc, 0.0, 0.0, 0.0

    # Store initial SoC for calculation
    initial_soc = current_soc

    # Update SoC based on required delivery
    new_soc = update_soc_from_delivery(
        current_soc,
        required_delivery,
        battery_property=battery_property,
    )

    # Calculate actual delivery from SoC change
    soc_change = new_soc - initial_soc

    if required_delivery < 0:  # Charging
        # For charging: soc_change = charge_energy * (1 - charging_loss_rate)
        # where charge_energy = -required_delivery (positive)
        # So: charge_energy = soc_change / (1 - charging_loss_rate)
        # And: actual_delivery = -charge_energy
        charge_energy = soc_change / (1 - battery_property.charging_loss_rate)
        actual_delivery = -charge_energy
    else:  # Discharging
        # For discharging: soc_change = -discharge_energy / (1 - discharging_loss_rate)
        # where discharge_energy = required_delivery (positive)
        # So: discharge_energy = -soc_change * (1 - discharging_loss_rate)
        # And: actual_delivery = discharge_energy
        discharge_energy = -soc_change * (1 - battery_property.discharging_loss_rate)
        actual_delivery = discharge_energy

    # Calculate imbalance (actual - required)
    imbalance_volume, imbalance_cost = calculate_imbalance(actual_delivery, required_delivery)

    return new_soc, actual_delivery, imbalance_volume, imbalance_cost
