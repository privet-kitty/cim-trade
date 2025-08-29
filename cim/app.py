"""
CIM Simulator Streamlit App

This module provides a web interface for the CIM (Continuous Intraday Market) simulator
using Streamlit. It allows users to configure simulation parameters and visualize
the order book in real-time.
"""

import datetime
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from cim.interface import BatteryProperty, Request
from cim.logger import get_logger
from cim.simulator import SimulationRunner
from cim.simulator.electronics import calculate_block_time

logger = get_logger(__name__)


def initialize_session_state() -> None:
    """Initialize session state variables."""
    if "simulator" not in st.session_state:
        st.session_state.simulator = None
    if "is_initialized" not in st.session_state:
        st.session_state.is_initialized = False
    if "is_running" not in st.session_state:
        st.session_state.is_running = False
    if "is_completed" not in st.session_state:
        st.session_state.is_completed = False
    if "current_request" not in st.session_state:
        st.session_state.current_request = None
    if "progress" not in st.session_state:
        st.session_state.progress = 0.0
    if "last_step_time" not in st.session_state:
        st.session_state.last_step_time = None


def create_supply_demand_plot(
    target_time: datetime.datetime,
    buy_orders: list[Any],
    sell_orders: list[Any],
    current_time: datetime.datetime,
    y_axis_min: float,
    y_axis_max: float,
) -> Figure:
    """Create supply and demand curve plot for a specific target time."""
    fig, ax = plt.subplots(figsize=(8, 6))
    buy_prices = []
    sell_prices = []

    # Plot buy orders (demand curve) - red, price descending
    if buy_orders:
        buy_prices = [order.price for order in buy_orders]
        buy_quantities = [order.quantity for order in buy_orders]

        # Create cumulative quantities for step plot
        buy_cumulative = np.cumsum([0] + buy_quantities)
        buy_prices_step = [buy_prices[0]] + buy_prices  # Add first price for step

        ax.step(
            buy_cumulative,
            buy_prices_step,
            where="post",
            color="red",
            linewidth=2,
            label=f"Buy Orders ({len(buy_orders)})",
        )
        ax.fill_between(buy_cumulative, 0, buy_prices_step, step="post", alpha=0.3, color="red")

    # Plot sell orders (supply curve) - blue, price ascending
    if sell_orders:
        sell_prices = [order.price for order in sell_orders]
        sell_quantities = [order.quantity for order in sell_orders]

        # Create cumulative quantities for step plot
        sell_cumulative = np.cumsum([0] + sell_quantities)
        sell_prices_step = [sell_prices[0]] + sell_prices  # Add first price for step

        ax.step(
            sell_cumulative,
            sell_prices_step,
            where="post",
            color="blue",
            linewidth=2,
            label=f"Sell Orders ({len(sell_orders)})",
        )
        ax.fill_between(sell_cumulative, 0, sell_prices_step, step="post", alpha=0.3, color="blue")

    max_price = max(max(buy_prices, default=0), max(sell_prices, default=0))
    min_price = min(min(buy_prices, default=0), min(sell_prices, default=0))
    ax.set_ylim(min(0, max(min_price, y_axis_min)), max(1, min(max_price, y_axis_max)))
    ax.set_xlabel("Cumulative Quantity (MWh)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title(f"Supply/Demand Curve {target_time:%Y-%m-%d %H:%M}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Highlight if this is the current time
    if target_time.replace(minute=0, second=0, microsecond=0) == current_time.replace(
        minute=0, second=0, microsecond=0
    ):
        ax.set_facecolor("#ffffcc")  # Light yellow background

    return fig


def initialize_simulator(
    rated_power: float,
    rated_capacity: float,
    charging_loss: float,
    discharging_loss: float,
    init_date: datetime.date,
    end_date: datetime.date,
    is_operator_mode: bool,
    time_step_secs: int | None,
    order_dir: str,
    trade_dir: str,
) -> bool:
    """Initialize simulator and return success status."""
    try:
        # Validate inputs
        if init_date >= end_date:
            st.error("End date must be after start date!")
            return False

        if not Path(order_dir).exists():
            st.error(f"Order directory does not exist: {order_dir}")
            return False

        if not Path(trade_dir).exists():
            st.error(f"Trade directory does not exist: {trade_dir}")
            return False

        # Create battery property
        battery_property = BatteryProperty(
            rated_power=rated_power,
            rated_capacity=rated_capacity,
            charging_loss_rate=charging_loss,
            discharging_loss_rate=discharging_loss,
        )

        # Create simulator
        simulator = SimulationRunner(
            battery_property=battery_property,
            init_date=init_date,
            end_date=end_date,
            time_step_secs=time_step_secs,
            order_directory=Path(order_dir),
            trade_directory=Path(trade_dir),
            marginal_price_directory=Path("data/omie/marginalpdbc"),
            is_operator_mode=is_operator_mode,
        )

        # Initialize simulator
        simulator.initialize()

        # Store in session state
        st.session_state.simulator = simulator
        st.session_state.is_initialized = True
        st.session_state.is_running = False
        st.session_state.is_completed = False
        st.session_state.current_request = None
        st.session_state.progress = 0.0

        st.success("Simulator initialized successfully!")
        return True

    except Exception as e:
        st.error(f"Failed to initialize simulator: {str(e)}")
        logger.exception("Simulator initialization error")
        return False


def step_simulation() -> bool:
    """Execute one simulation step and return whether simulation should continue."""
    simulator: SimulationRunner = st.session_state.simulator
    assert simulator is not None, "Simulator must be initialized before stepping"

    try:
        # Execute one simulation step using step_time()
        should_solve = simulator.step_time()

        if not should_solve:
            st.session_state.is_completed = True
            return False

        # Create request for visualization
        request = Request(
            time=simulator.current_time,
            block_time=calculate_block_time(simulator.current_time),
            block_soc=simulator.block_soc,
            block_trading_info=simulator.block_trading_info,
            order_book=simulator.order_book_manager.order_book,
            order_book_buy=simulator.order_book_manager.order_book_buy,
            order_book_sell=simulator.order_book_manager.order_book_sell,
            battery_property=simulator.battery_property,
            day_ahead_prices=simulator.day_ahead_prices,
        )

        # Store current state
        st.session_state.current_request = request

        # Update progress
        total_duration = (simulator.end_time - simulator.init_time).total_seconds()
        elapsed = (simulator.current_time - simulator.init_time).total_seconds()
        st.session_state.progress = min(elapsed / total_duration, 1.0)

        # Call solve with empty implementation (just for visualization)
        simulator.call_solve(lambda _: [])

        return True

    except Exception as e:
        st.error(f"Simulation step failed: {str(e)}")
        logger.exception("Simulation step error")
        st.session_state.is_running = False
        return False


def main() -> None:
    """Main Streamlit application."""
    st.set_page_config(
        page_title="CIM Simulator", page_icon="⚡", layout="wide", initial_sidebar_state="expanded"
    )

    # Initialize session state
    initialize_session_state()

    # Sidebar for configuration
    with st.sidebar:
        st.header("Simulation Configuration")

        # Battery properties
        st.subheader("Battery Properties")
        rated_power = st.number_input("Rated Power (MW)", value=1.0, min_value=0.1, step=0.1)
        rated_capacity = st.number_input("Rated Capacity (MWh)", value=1.0, min_value=0.1, step=0.1)
        charging_loss = st.number_input(
            "Charging Loss Rate", value=0.05, min_value=0.0, max_value=1.0, step=0.01
        )
        discharging_loss = st.number_input(
            "Discharging Loss Rate", value=0.05, min_value=0.0, max_value=1.0, step=0.01
        )

        # Simulation period
        st.subheader("Simulation Period")
        init_date = st.date_input("Start Date", value=datetime.date(2023, 1, 1))
        end_date = st.date_input("End Date", value=datetime.date(2023, 1, 3))

        # Other settings
        st.subheader("Settings")
        is_operator_mode = st.checkbox("Operator Mode", value=False)
        time_step_secs = st.selectbox(
            "Time Step",
            options=[None, 3600, 1800, 900],
            format_func=lambda x: "Event-based" if x is None else f"{x} seconds",
        )
        delay_seconds = st.slider("Visualization Delay (seconds)", 0.1, 5.0, 1.0, 0.1)

        # Plot settings
        st.subheader("Plot Settings")
        y_axis_min = st.number_input("Y-axis Min (EUR/MWh)", value=-50.0, step=10.0)
        y_axis_max = st.number_input("Y-axis Max (EUR/MWh)", value=100.0, step=10.0)

        # Data directories
        st.subheader("Data Directories")
        order_dir = st.text_input("Order Directory", value="data/omie/orders")
        trade_dir = st.text_input("Trade Directory", value="data/omie/trades")

        st.divider()

        # Control buttons
        st.subheader("Simulation Control")

        # Initialize button
        if st.button("🔧 Initialize", type="primary", disabled=False):
            success = initialize_simulator(
                rated_power,
                rated_capacity,
                charging_loss,
                discharging_loss,
                init_date,
                end_date,
                is_operator_mode,
                time_step_secs,
                order_dir,
                trade_dir,
            )
            if success:
                st.rerun()

        # Run/Stop button
        if st.session_state.is_initialized and not st.session_state.is_completed:
            if st.session_state.is_running:
                if st.button("⏸️ Stop", type="secondary"):
                    st.session_state.is_running = False
                    st.rerun()
            else:
                if st.button("▶️ Run", type="secondary"):
                    st.session_state.is_running = True
                    st.session_state.last_step_time = time.time()
                    st.rerun()
        else:
            st.button("▶️ Run", type="secondary", disabled=True)

        # Step button
        step_disabled = (
            not st.session_state.is_initialized
            or st.session_state.is_running
            or st.session_state.is_completed
        )
        if st.button("⏭️ Step", disabled=step_disabled):
            if step_simulation():
                st.rerun()

        # Status information
        st.divider()
        st.subheader("Status")
        if st.session_state.is_initialized:
            st.success("✅ Initialized")
        else:
            st.info("⏳ Not Initialized")

        if st.session_state.is_running:
            st.success("🟢 Running")
        elif st.session_state.is_completed:
            st.info("🏁 Completed")
        elif st.session_state.is_initialized:
            st.info("⏸️ Stopped")

    # Main content area
    if st.session_state.is_initialized:
        # Status indicators
        col1, col2, col3 = st.columns(3)

        if st.session_state.current_request:
            request = st.session_state.current_request
            current_time = request.time

            with col1:
                st.metric("Current Time", current_time.strftime("%Y-%m-%d %H:%M"))
            with col2:
                st.metric("Total Orders", len(request.order_book))
            with col3:
                st.metric("SOC", f"{request.block_soc:.2f} MWh")

            # Progress bar
            st.progress(st.session_state.progress)

            # Plots visualization
            render_plots(request, current_time, y_axis_min, y_axis_max)

        else:
            with col1:
                st.metric("Current Time", "N/A")
            with col2:
                st.metric("Total Orders", "N/A")
            with col3:
                st.metric("SOC", "N/A")

            st.progress(0.0)
            st.info("Ready to start simulation. Click Run or Step to begin.")

    else:
        st.markdown("""
        # ⚡ CIM (Continuous Intraday Market) Simulator
        Real-time visualization of order book supply and demand curves
        
        👈 Configure simulation parameters in the sidebar and click 'Initialize' to prepare the simulation.
                    
        ## Features
        
        - **Real-time Visualization**: Watch order book changes as the simulation progresses
        - **Supply/Demand Curves**: Visual representation of buy (red) and sell (blue) orders
        - **Time-based Organization**: Plots organized by target time for easy tracking
        - **Current Time Highlighting**: Current time period is highlighted with yellow background
        - **Configurable Parameters**: Adjust battery properties, simulation period, and visualization speed
        
        ## Order Book Visualization
        
        - **Buy Orders (Red)**: Sorted by price descending (highest prices first)
        - **Sell Orders (Blue)**: Sorted by price ascending (lowest prices first)
        - **Cumulative Quantities**: X-axis shows cumulative quantity in MWh
        - **Price Levels**: Y-axis shows price in EUR/MWh
        
        ## Control Instructions
        
        1. **Initialize**: Set up the simulation with current parameters
        2. **Run**: Start automatic simulation with real-time updates
        3. **Stop**: Pause the automatic simulation
        4. **Step**: Manually advance to the next simulation step
        """)

    # Auto-advance for running simulation
    if st.session_state.is_running and st.session_state.is_initialized:
        # Check if enough time has passed for the next step
        current_real_time = time.time()
        if (
            st.session_state.last_step_time is None
            or current_real_time - st.session_state.last_step_time >= delay_seconds
        ):
            # Execute next step
            should_continue = step_simulation()
            st.session_state.last_step_time = current_real_time

            if not should_continue:
                st.session_state.is_running = False
                st.session_state.is_completed = True
                st.success("🏁 Simulation completed!")

            # Rerun to update display
            st.rerun()


def render_plots(
    request: Request, current_time: datetime.datetime, y_axis_min: float, y_axis_max: float
) -> None:
    """Render the order book plots for current and next day."""
    # Generate all time slots for current date and next day
    current_date = current_time.date()
    next_date = current_date + datetime.timedelta(days=1)

    # Check if each date has any data
    def has_data_for_date(date: datetime.date) -> bool:
        """Check if there are any orders for the given date."""
        for hour in range(24):
            target_time = datetime.datetime.combine(date, datetime.time(hour, 0))
            if (target_time in request.order_book_buy and request.order_book_buy[target_time]) or (
                target_time in request.order_book_sell and request.order_book_sell[target_time]
            ):
                return True
        return False

    current_day_has_data = has_data_for_date(current_date)
    next_day_has_data = has_data_for_date(next_date)

    # Show current day plots only if it has data
    if current_day_has_data:
        st.subheader(f"Current: {current_time:%Y-%m-%d %H:%M:%S} | Target: {current_date:%Y-%m-%d}")

        # Current day plots (24 plots in 4 columns)
        for row in range(6):  # 6 rows × 4 columns = 24 plots
            cols = st.columns(4)
            for col_idx in range(4):
                plot_idx = row * 4 + col_idx
                if plot_idx < 24:
                    target_time = datetime.datetime.combine(
                        current_date, datetime.time(plot_idx, 0)
                    )
                    with cols[col_idx]:
                        # Get orders for this target time
                        buy_orders = request.order_book_buy.get(target_time, [])
                        sell_orders = request.order_book_sell.get(target_time, [])

                        # Create and display plot
                        fig = create_supply_demand_plot(
                            target_time,
                            buy_orders,
                            sell_orders,
                            current_time,
                            y_axis_min,
                            y_axis_max,
                        )
                        st.pyplot(fig)
                        plt.close(fig)  # Free memory

    # Show next day plots only if it has data
    if next_day_has_data:
        st.subheader(f"Current: {current_time:%Y-%m-%d %H:%M:%S} | Target: {next_date:%Y-%m-%d}")

        # Next day plots (24 plots in 4 columns)
        for row in range(6):  # 6 rows × 4 columns = 24 plots
            cols = st.columns(4)
            for col_idx in range(4):
                plot_idx = row * 4 + col_idx
                if plot_idx < 24:
                    target_time = datetime.datetime.combine(next_date, datetime.time(plot_idx, 0))
                    with cols[col_idx]:
                        # Get orders for this target time
                        buy_orders = request.order_book_buy.get(target_time, [])
                        sell_orders = request.order_book_sell.get(target_time, [])

                        # Create and display plot
                        fig = create_supply_demand_plot(
                            target_time,
                            buy_orders,
                            sell_orders,
                            current_time,
                            y_axis_min,
                            y_axis_max,
                        )
                        st.pyplot(fig)
                        plt.close(fig)  # Free memory

    # Show message if no data for either day
    if not current_day_has_data and not next_day_has_data:
        st.info("No order data available for current or next day.")


if __name__ == "__main__":
    main()
