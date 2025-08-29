"""
Rolling intrinsic arbitrage strategy using OR-Tools linear solver.

This module implements a MILP-based arbitrage strategy that optimizes
battery charging/discharging decisions based on the current order book.
"""

import datetime
import itertools
import math
from itertools import pairwise
from typing import Iterator, Literal, TypedDict

from ortools.linear_solver.python import model_builder

from cim.interface import (
    OUR_PARTICIPANT,
    BlockTradingInfo,
    ExecutionCondition,
    OrderOnBook,
    OrderRecord,
    OrderType,
    Request,
    ValidityCondition,
)
from cim.logger import get_logger
from cim.simulator.electronics import IMBALANCE_PRICE

logger = get_logger(__name__)


def _filter_orders(
    request: Request,
) -> dict[datetime.datetime, dict[Literal["buy", "sell"], list[OrderOnBook]]]:
    """
    Filter orders to reduce MILP problem size based on battery constraints.

    Args:
        request: Current market state

    Returns:
        Dictionary of filtered orders by time block and type
    """
    filtered_orders: dict[datetime.datetime, dict[Literal["buy", "sell"], list[OrderOnBook]]] = {}
    rated_power = request.battery_property.rated_power

    # Process buy orders: keep highest price orders (best for us to sell to)
    # order_book_buy is sorted by descending price, so iterate in order (highest first)
    for target_time, orders in request.order_book_buy.items():
        if target_time not in filtered_orders:
            filtered_orders[target_time] = {"buy": [], "sell": []}

        cumulative_capacity = 0.0
        for order in orders:
            filtered_orders[target_time]["buy"].append(order)
            cumulative_capacity += order.quantity
            # Include the first order that would exceed capacity for partial execution
            if cumulative_capacity >= rated_power:
                break

    # Process sell orders: keep lowest price orders (best for us to buy from)
    # order_book_sell is sorted by ascending price, so iterate in order (lowest first)
    for target_time, orders in request.order_book_sell.items():
        if target_time not in filtered_orders:
            filtered_orders[target_time] = {"buy": [], "sell": []}

        cumulative_capacity = 0.0
        for order in orders:
            filtered_orders[target_time]["sell"].append(order)
            cumulative_capacity += order.quantity
            # Include the first order that would exceed capacity for partial execution
            if cumulative_capacity >= rated_power:
                break

    # Log filtering results
    total_buy: int = sum(len(orders["buy"]) for orders in filtered_orders.values())
    total_sell: int = sum(len(orders["sell"]) for orders in filtered_orders.values())
    logger.debug(f"Filtered to {total_buy} buy orders and {total_sell} sell orders")

    return filtered_orders


class OptimizationVars(TypedDict):
    """Type definition for optimization variables dictionary."""

    soc: dict[datetime.datetime, model_builder.Variable]
    buy: dict[datetime.datetime, dict[int, model_builder.Variable]]
    sell: dict[datetime.datetime, dict[int, model_builder.Variable]]
    is_charging: dict[datetime.datetime, model_builder.Variable]
    is_discharging: dict[datetime.datetime, model_builder.Variable]
    imbalance: dict[datetime.datetime, model_builder.Variable]
    net_energy: dict[datetime.datetime, model_builder.Variable]
    charge_energy: dict[datetime.datetime, model_builder.Variable]
    discharge_energy: dict[datetime.datetime, model_builder.Variable]


def _generate_time_points(
    start_time: datetime.datetime, end_time: datetime.datetime, interval_hours: int = 1
) -> Iterator[datetime.datetime]:
    """
    Generate time points from start_time to end_time (inclusive) at regular intervals.

    Args:
        start_time: Starting time point (inclusive) - must have minute=0
        end_time: Ending time point (inclusive) - must have minute=0
        interval_hours: Interval between time points in hours (default: 1)

    Yields:
        datetime.datetime: Time points from start_time to end_time

    Example:
        >>> list(_generate_time_points(
        ...     datetime.datetime(2023, 1, 1, 10, 0),
        ...     datetime.datetime(2023, 1, 1, 12, 0),
        ...     1
        ... ))
        [datetime.datetime(2023, 1, 1, 10, 0),
         datetime.datetime(2023, 1, 1, 11, 0),
         datetime.datetime(2023, 1, 1, 12, 0)]
    """
    current_time = start_time
    interval = datetime.timedelta(hours=interval_hours)

    while current_time <= end_time:
        yield current_time
        current_time += interval


def _get_optimization_end_time(request: Request) -> datetime.datetime:
    """
    Get the exclusive end time for the optimization period.

    Args:
        request: Current market state

    Returns:
        Exclusive end time of optimization period (latest target_time + 1 hour)
        This ensures SoC simulation covers the delivery period for all orders.
    """
    return max(
        itertools.chain(
            [request.block_time], request.order_book_buy.keys(), request.order_book_sell.keys()
        )
    ) + datetime.timedelta(hours=1)


def _build_optimization_model(
    request: Request,
    filtered_orders: dict[datetime.datetime, dict[Literal["buy", "sell"], list[OrderOnBook]]],
) -> tuple[model_builder.Model, OptimizationVars]:
    """
    Build the MILP optimization model.

    Args:
        request: Current market state
        filtered_orders: Filtered orders for optimization

    Returns:
        Tuple of (model, variables dictionary)
    """
    model = model_builder.Model()  # type: ignore[no-untyped-call]
    battery = request.battery_property
    end_time = _get_optimization_end_time(request)

    # Variables
    vars_dict: OptimizationVars

    # SoC variables: for all times from block_time to end_time (hourly)
    soc_vars: dict[datetime.datetime, model_builder.Variable] = {}

    # Create SoC variables for all time points
    for i, time_point in enumerate(
        _generate_time_points(request.block_time, end_time, interval_hours=1)
    ):
        if time_point == request.block_time:
            # Initial SoC is fixed
            soc_vars[time_point] = model.new_num_var(
                request.block_soc, request.block_soc, "soc_initial"
            )
        else:
            # Variable SoC
            var_name = f"soc_{time_point.hour}_{time_point.minute}"
            soc_vars[time_point] = model.new_num_var(0.0, battery.rated_capacity, var_name)

    # Order execution variables (continuous, 0 to order.quantity)
    buy_vars: dict[datetime.datetime, dict[int, model_builder.Variable]] = {}
    sell_vars: dict[datetime.datetime, dict[int, model_builder.Variable]] = {}

    # Create variables for all orders in filtered_orders without enumerating times
    for target_time, orders_by_type in filtered_orders.items():
        buy_vars[target_time] = {}
        sell_vars[target_time] = {}

        for order in orders_by_type["buy"]:
            var_name = f"buy_{order.chunk_id}"
            buy_vars[target_time][order.chunk_id] = model.new_num_var(0.0, order.quantity, var_name)

        for order in orders_by_type["sell"]:
            var_name = f"sell_{order.chunk_id}"
            sell_vars[target_time][order.chunk_id] = model.new_num_var(
                0.0, order.quantity, var_name
            )

    # Binary variables for charging/discharging state for each time period
    is_charging_vars: dict[datetime.datetime, model_builder.Variable] = {}
    is_discharging_vars: dict[datetime.datetime, model_builder.Variable] = {}

    # Create charging/discharging variables for each time period (except the last one)
    # We use pairwise to get consecutive time periods for charging/discharging variables
    for time_from, _ in pairwise(
        _generate_time_points(request.block_time, end_time, interval_hours=1)
    ):
        var_name_charging = f"charging_{time_from.hour}_{time_from.minute}"
        var_name_discharging = f"discharging_{time_from.hour}_{time_from.minute}"
        is_charging_vars[time_from] = model.new_bool_var(var_name_charging)
        is_discharging_vars[time_from] = model.new_bool_var(var_name_discharging)

    # Imbalance variables for each time period (except the last one)
    imbalance_vars: dict[datetime.datetime, model_builder.Variable] = {}
    for time_from, _ in pairwise(
        _generate_time_points(request.block_time, end_time, interval_hours=1)
    ):
        imbalance_vars[time_from] = model.new_num_var(
            -math.inf, math.inf, f"imbalance_{time_from.hour}_{time_from.minute}"
        )

    # Energy variables for each time period (except the last one)
    net_energy_vars: dict[datetime.datetime, model_builder.Variable] = {}
    charge_energy_vars: dict[datetime.datetime, model_builder.Variable] = {}
    discharge_energy_vars: dict[datetime.datetime, model_builder.Variable] = {}

    for time_from, _ in pairwise(
        _generate_time_points(request.block_time, end_time, interval_hours=1)
    ):
        var_name_net_energy = f"net_energy_{time_from.hour}_{time_from.minute}"
        var_name_charge_energy = f"charge_energy_{time_from.hour}_{time_from.minute}"
        var_name_discharge_energy = f"discharge_energy_{time_from.hour}_{time_from.minute}"

        net_energy_vars[time_from] = model.new_num_var(
            -battery.rated_power, battery.rated_power, var_name_net_energy
        )
        charge_energy_vars[time_from] = model.new_num_var(
            0.0, battery.rated_power, var_name_charge_energy
        )
        discharge_energy_vars[time_from] = model.new_num_var(
            0.0, battery.rated_power, var_name_discharge_energy
        )

    vars_dict = OptimizationVars(
        soc=soc_vars,
        buy=buy_vars,
        sell=sell_vars,
        is_charging=is_charging_vars,
        is_discharging=is_discharging_vars,
        imbalance=imbalance_vars,
        net_energy=net_energy_vars,
        charge_energy=charge_energy_vars,
        discharge_energy=discharge_energy_vars,
    )

    # Constraints
    _add_constraints(model, request, end_time, filtered_orders, vars_dict)

    # Objective function
    _add_objective(model, filtered_orders, vars_dict)

    return model, vars_dict


def _add_constraints(
    model: model_builder.Model,
    request: Request,
    end_time: datetime.datetime,
    filtered_orders: dict[datetime.datetime, dict[Literal["buy", "sell"], list[OrderOnBook]]],
    vars_dict: OptimizationVars,
) -> None:
    """Add constraints to the optimization model."""
    battery = request.battery_property
    soc_vars = vars_dict["soc"]
    buy_vars = vars_dict["buy"]
    sell_vars = vars_dict["sell"]
    is_charging_vars = vars_dict["is_charging"]
    is_discharging_vars = vars_dict["is_discharging"]
    imbalance_vars = vars_dict["imbalance"]
    net_energy_vars = vars_dict["net_energy"]
    charge_energy_vars = vars_dict["charge_energy"]
    discharge_energy_vars = vars_dict["discharge_energy"]

    # Constraints for each time period
    for time_from, time_to in pairwise(
        _generate_time_points(request.block_time, end_time, interval_hours=1)
    ):
        # 1. No simultaneous charging and discharging for this period
        model.add(is_charging_vars[time_from] + is_discharging_vars[time_from] <= 1)

        # 2. Calculate trading energy for this time period
        our_sell_energy_terms: list[model_builder.LinearExpr] = []  # Our selling transactions
        our_buy_energy_terms: list[model_builder.LinearExpr] = []  # Our buying transactions

        # Add order variables that execute during this time period (time_from to time_to)
        # Orders with target_time = time_from deliver energy during time_from to time_to period
        if time_from in filtered_orders:
            orders_by_type = filtered_orders[time_from]

            # Add their sell orders (we buy from their sellers)
            for order in orders_by_type["sell"]:
                var = sell_vars[time_from][order.chunk_id]
                our_buy_energy_terms.append(var)

            # Add their buy orders (we sell to their buyers)
            for order in orders_by_type["buy"]:
                var = buy_vars[time_from][order.chunk_id]
                our_sell_energy_terms.append(var)

        # Calculate our net trading energy (positive = net selling, negative = net buying)
        our_sell_energy = sum(our_sell_energy_terms)  # Our selling quantity
        our_buy_energy = sum(our_buy_energy_terms)  # Our buying quantity

        # Add block_trading_info (confirmed transactions) for this time
        confirmed_energy = request.block_trading_info.get(
            time_from, BlockTradingInfo()
        ).trading_volume

        # Energy balance with imbalance:
        # discharge - charge + imbalance = our_sell - our_buy + confirmed_transactions
        charge_energy = charge_energy_vars[time_from]
        discharge_energy = discharge_energy_vars[time_from]
        net_energy = net_energy_vars[time_from]
        imbalance_energy = imbalance_vars[time_from]

        model.add(net_energy == discharge_energy - charge_energy)
        model.add(
            net_energy + imbalance_energy == our_sell_energy - our_buy_energy + confirmed_energy
        )

        # 3. Charging/discharging state constraints
        M = battery.rated_power  # Big M constant

        # Charge energy only when charging
        model.add(charge_energy <= M * is_charging_vars[time_from])

        # Discharge energy only when discharging
        model.add(discharge_energy <= M * is_discharging_vars[time_from])

        # 4. SoC continuity constraint for this time step (physically accurate)
        soc_from = soc_vars[time_from]
        soc_to = soc_vars[time_to]

        # Physically accurate SoC update:
        # - Charging: charge_energy * (1 - charging_loss_rate) increases SoC
        # - Discharging: discharge_energy / (1 - discharging_loss_rate) decreases SoC
        soc_increase = charge_energy * (1 - battery.charging_loss_rate)
        soc_decrease = discharge_energy / (1 - battery.discharging_loss_rate)

        # SoC update: soc_to = soc_from + soc_increase - soc_decrease
        model.add(soc_to == soc_from + soc_increase - soc_decrease)


def _add_objective(
    model: model_builder.Model,
    filtered_orders: dict[datetime.datetime, dict[Literal["buy", "sell"], list[OrderOnBook]]],
    vars_dict: OptimizationVars,
) -> None:
    """Add objective function to maximize profit."""
    buy_vars = vars_dict["buy"]
    sell_vars = vars_dict["sell"]
    imbalance_vars = vars_dict["imbalance"]

    objective_terms = []

    # Revenue from selling and cost of buying
    for target_time, orders_by_type in filtered_orders.items():
        # Cost of sell orders (we buy from them)
        sell_orders = orders_by_type["sell"]
        for order in sell_orders:
            var = sell_vars[target_time].get(order.chunk_id)
            if var is not None:
                objective_terms.append(var * (-order.price))

        # Revenue from buy orders (we sell to them)
        buy_orders = orders_by_type["buy"]
        for order in buy_orders:
            var = buy_vars[target_time].get(order.chunk_id)
            if var is not None:
                objective_terms.append(var * order.price)

    # Imbalance penalty (penalize absolute value using auxiliary variables)
    for time_period, imbalance_var in imbalance_vars.items():
        abs_var = model.new_num_var(
            0, math.inf, f"abs_imbalance_{time_period.hour}_{time_period.minute}"
        )

        # |imbalance| >= imbalance
        model.add(abs_var >= imbalance_var)
        # |imbalance| >= -imbalance
        model.add(abs_var >= -imbalance_var)

        # Penalty term
        objective_terms.append(abs_var * (-IMBALANCE_PRICE))

    # Maximize total profit
    if objective_terms:
        model.maximize(sum(objective_terms))


def _generate_orders(
    request: Request,
    vars_dict: OptimizationVars,
    solver: model_builder.ModelSolver,
) -> list[OrderRecord]:
    """
    Generate orders based on optimization results.

    Args:
        request: Current market state
        vars_dict: Optimization variables with solutions
        filtered_orders: Orders used in optimization
        solver: Model solver with solution

    Returns:
        List of IOC orders to submit
    """
    orders = []
    buy_vars = vars_dict["buy"]
    sell_vars = vars_dict["sell"]

    # Generate buy orders
    for _, order_vars in buy_vars.items():
        for chunk_id, var in order_vars.items():
            if solver.value(var) > 1e-6:  # Only if significant volume
                # Find the original order
                original_order = request.order_book[chunk_id]
                order_record = OrderRecord(
                    target_time=original_order.target_time,
                    duration_type=original_order.duration_type,
                    participant=OUR_PARTICIPANT,
                    price=original_order.price,
                    quantity=float(solver.value(var)),
                    order_type=OrderType.SELL,  # We sell to the buyer
                    execution_condition=ExecutionCondition.IOC,
                    validity_condition=ValidityCondition.GTD,
                    reduced_quantity=None,
                    peak_price_delta=None,
                    submission_time=request.time,
                )
                orders.append(order_record)

    # Generate sell orders
    for _, order_vars in sell_vars.items():
        for chunk_id, var in order_vars.items():
            if solver.value(var) > 1e-6:  # Only if significant volume
                # Find the original order
                original_order = request.order_book[chunk_id]
                order_record = OrderRecord(
                    target_time=original_order.target_time,
                    duration_type=original_order.duration_type,
                    participant=OUR_PARTICIPANT,
                    price=original_order.price,
                    quantity=float(solver.value(var)),
                    order_type=OrderType.BUY,  # We buy from the seller
                    execution_condition=ExecutionCondition.IOC,
                    validity_condition=ValidityCondition.GTD,
                    reduced_quantity=None,
                    peak_price_delta=None,
                    submission_time=request.time,
                )
                orders.append(order_record)
    return orders


class RollingIntrinsicOptimizer:
    """
    Rolling intrinsic arbitrage optimizer using MILP.

    This optimizer considers the current order book and battery constraints
    to find optimal buy/sell decisions for arbitrage opportunities.
    """

    def __init__(self, solver_time_limit_ms: int = 10000):
        """
        Initialize the optimizer.

        Args:
            solver_time_limit_ms: Time limit for MILP solver in milliseconds
        """
        self.solver_time_limit_ms = solver_time_limit_ms

    def solve(self, request: Request) -> list[OrderRecord]:
        """
        Solve the optimization problem and return optimal orders.

        Args:
            request: Current market state and battery information

        Returns:
            List of orders to submit (all IOC orders)
        """
        # Filter orders to reduce problem size
        filtered_orders = _filter_orders(request)
        if not filtered_orders:
            logger.debug("No orders after filtering")
            return []

        # Build and solve MILP model
        model, model_vars = _build_optimization_model(request, filtered_orders)
        # write to mps file
        model.write_to_mps_file("rolling_intrinsic_model.mps")

        # Create solver and solve
        solver = model_builder.ModelSolver("scip")
        assert solver.solver_is_supported()

        # Set time limit
        solver.set_time_limit_in_seconds(self.solver_time_limit_ms / 1000.0)

        # Solve the optimization problem
        status = solver.solve(model)

        if status in [model_builder.SolveStatus.OPTIMAL, model_builder.SolveStatus.FEASIBLE]:
            if status == model_builder.SolveStatus.FEASIBLE:
                logger.warning("Found feasible solution, but not optimal")
            return _generate_orders(request, model_vars, solver)
        else:
            logger.warning(f"Optimization failed with status: {status}")
            return []
