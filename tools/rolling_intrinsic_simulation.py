#!/usr/bin/env python3
"""
Rolling intrinsic arbitrage simulation script.

This script runs a full simulation using the rolling intrinsic optimizer
over a specified time period with realistic battery parameters.
"""

import argparse
import datetime
import time
from pathlib import Path

from cim.interface import BatteryProperty
from cim.logger import get_logger
from cim.optimizer.rolling_intrinsic import RollingIntrinsicOptimizer
from cim.simulator import SimulationRunner
from cim.simulator.result import export_simulator_result

logger = get_logger(__name__)

# Default battery specifications (3MWh capacity, 1MW power, 5% losses)
DEFAULT_BATTERY = BatteryProperty(
    rated_power=1.0,  # 1 MW
    rated_capacity=3.0,  # 3 MWh
    charging_loss_rate=0.05,  # 5% loss
    discharging_loss_rate=0.05,  # 5% loss
)

# Default simulation period (full year 2023)
DEFAULT_START_DATE = datetime.date(2023, 1, 1)
DEFAULT_END_DATE = datetime.date(2024, 1, 1)  # Exclusive
DEFAULT_TIME_STEP_SECS = None  # Event-driven simulation


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run rolling intrinsic arbitrage simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--start-date",
        type=lambda s: datetime.datetime.strptime(s, "%Y-%m-%d").date(),
        default=DEFAULT_START_DATE,
        help="Simulation start date (inclusive, format: YYYY-MM-DD)",
    )

    parser.add_argument(
        "--end-date",
        type=lambda s: datetime.datetime.strptime(s, "%Y-%m-%d").date(),
        default=DEFAULT_END_DATE,
        help="Simulation end date (exclusive, format: YYYY-MM-DD)",
    )

    parser.add_argument(
        "--time-step-secs",
        type=int,
        default=DEFAULT_TIME_STEP_SECS,
        help="Time step in seconds (None for event-driven simulation)",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/omie"),
        help="Directory containing market data (orders/ and trades/ subdirectories)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for results (default: auto-generated timestamp)",
    )

    parser.add_argument(
        "--solver-time-limit-ms",
        type=int,
        default=10000,
        help="MILP solver time limit in milliseconds",
    )

    parser.add_argument(
        "--operator-mode",
        action="store_true",
        help="Run in operator mode (show all iceberg order chunks)",
    )

    parser.add_argument(
        "--rated-power",
        type=float,
        default=DEFAULT_BATTERY.rated_power,
        help="Battery rated power in MW",
    )

    parser.add_argument(
        "--rated-capacity",
        type=float,
        default=DEFAULT_BATTERY.rated_capacity,
        help="Battery rated capacity in MWh",
    )

    return parser.parse_args()


def main() -> None:
    """Main simulation function."""
    args = parse_arguments()

    # Validate arguments
    if args.start_date >= args.end_date:
        raise ValueError(f"Start date {args.start_date} must be before end date {args.end_date}")

    # Set up paths
    order_directory = args.data_dir / "orders"
    trade_directory = args.data_dir / "trades"

    if not order_directory.exists():
        raise FileNotFoundError(f"Order directory not found: {order_directory}")
    if not trade_directory.exists():
        raise FileNotFoundError(f"Trade directory not found: {trade_directory}")

    # Create output directory
    if args.output_dir is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"simulation_results/rolling_intrinsic_{timestamp}")
    else:
        output_dir = args.output_dir

    # Create battery property from arguments
    battery_property = BatteryProperty(
        rated_power=args.rated_power,
        rated_capacity=args.rated_capacity,
        charging_loss_rate=DEFAULT_BATTERY.charging_loss_rate,
        discharging_loss_rate=DEFAULT_BATTERY.discharging_loss_rate,
    )

    # Log simulation parameters
    logger.info("Rolling Intrinsic Arbitrage Simulation")
    logger.info(f"Simulation period: {args.start_date} to {args.end_date}")
    logger.info(
        f"Time step: {args.time_step_secs} seconds" if args.time_step_secs else "Event-driven"
    )
    logger.info(f"Battery: {battery_property.rated_power}MW / {battery_property.rated_capacity}MWh")
    logger.info(f"Charging loss: {battery_property.charging_loss_rate:.1%}")
    logger.info(f"Discharging loss: {battery_property.discharging_loss_rate:.1%}")
    logger.info(f"Solver time limit: {args.solver_time_limit_ms}ms")
    logger.info(f"Operator mode: {args.operator_mode}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {output_dir}")

    # Initialize optimizer
    optimizer = RollingIntrinsicOptimizer(solver_time_limit_ms=args.solver_time_limit_ms)

    # Initialize simulation runner
    runner = SimulationRunner(
        battery_property=battery_property,
        init_date=args.start_date,
        end_date=args.end_date,
        time_step_secs=args.time_step_secs,
        order_directory=order_directory,
        trade_directory=trade_directory,
        marginal_price_directory=Path("data/omie/marginalpdbc"),
        is_operator_mode=args.operator_mode,
        system_delay_seconds=1,
    )

    # Run simulation
    start_time = time.time()
    logger.info("Starting simulation...")

    try:
        runner.run_simulation(optimizer.solve)
        simulation_time = time.time() - start_time

        # Get results
        result = runner.simulation_result

        # Export results
        logger.info("Exporting simulation results...")
        output_dir.mkdir(parents=True, exist_ok=True)
        export_simulator_result(result, output_dir, battery_property.rated_capacity)

        # Summary statistics
        n_trades = len(result.our_trades)
        total_blocks = len(result.block_records)

        logger.info("Simulation completed successfully!")
        logger.info(f"Simulation time: {simulation_time:.2f} seconds")
        logger.info(f"Total trades executed: {n_trades:,}")
        logger.info(f"Total blocks processed: {total_blocks:,}")

        # Calculate performance metrics
        if result.block_records:
            total_trading_income = sum(
                block.trading_income for block in result.block_records.values()
            )
            total_imbalance_cost = sum(
                block.imbalance_cost for block in result.block_records.values()
            )
            total_profit = total_trading_income - total_imbalance_cost

            logger.info(f"Total trading income: {total_trading_income:,.2f} EUR")
            logger.info(f"Total imbalance cost: {total_imbalance_cost:,.2f} EUR")
            logger.info(f"Total profit: {total_profit:,.2f} EUR")

            # Daily averages
            days = (args.end_date - args.start_date).days
            if days > 0:
                logger.info(f"Average daily profit: {total_profit / days:,.2f} EUR/day")

        logger.info(f"Results exported to: {output_dir}")

    except KeyboardInterrupt:
        logger.info("Simulation interrupted by user")
        raise
    except Exception as e:
        logger.error(f"Simulation failed: {e}")
        raise


if __name__ == "__main__":
    main()
