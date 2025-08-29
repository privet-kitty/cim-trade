"""
Streamlit app for visualizing CIM simulation results.

This app provides interactive visualization of OUR_PARTICIPANT's trading results
including SoC changes, trading volumes, and profit analysis.
"""

import datetime
import sys
from pathlib import Path

import streamlit as st

from cim.simulator.electronics import BlockRecord
from cim.simulator.result import OurTradeRecord, OverallStatistics
from cim.visualizer.charts import (
    create_daily_profit_chart,
    create_enhanced_trading_volume_chart_with_totals,
    create_soc_chart,
)
from cim.visualizer.data_loader import (
    calculate_daily_profits,
    filter_data_by_date,
    get_date_range,
    load_simulation_data,
)


def get_result_directory() -> str | None:
    """Get result directory from command line arguments or user input."""
    # Check for command line arguments
    if len(sys.argv) > 1:
        return sys.argv[1]

    # Check query parameters (for streamlit sharing)
    query_params = st.experimental_get_query_params()
    if "dir" in query_params:
        return query_params["dir"][0]

    return None


# Load data with caching
@st.cache_data
def cached_load_simulation_data(
    result_dir_path: str,
) -> tuple[list[OurTradeRecord], dict[datetime.datetime, BlockRecord], OverallStatistics | None]:
    """Cached wrapper for load_simulation_data."""
    return load_simulation_data(Path(result_dir_path))


def main() -> None:
    """Main Streamlit app function."""
    st.set_page_config(
        page_title="CIM Trading Results Visualizer",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    result_dir_from_args = get_result_directory()

    if result_dir_from_args:
        # Use directory from command line
        result_dir_input = result_dir_from_args
        st.sidebar.success(f"📁 Using directory: `{result_dir_input}`")
        st.sidebar.markdown("*Directory specified via command line argument*")
    else:
        # Show input field if no command line argument
        st.sidebar.header("📁 Data Input")
        result_dir_input = st.sidebar.text_input(
            "Result Directory Path",
            value="",
            help="Path to the directory containing our_trades.csv and block_records.csv",
            placeholder="Enter path to result directory...",
        )

        if not result_dir_input:
            st.info(
                "👈 Please enter the result directory path in the sidebar, or restart with directory as argument."
            )
            st.markdown("""
            ### Usage Options
            
            **Option 1: Command Line Argument**
            ```bash
            uv run streamlit run cim/visualizer/app.py /path/to/result/directory
            ```
            
            **Option 2: Manual Input**
            Enter the directory path in the sidebar input field.
            
            ### Expected File Structure
            The result directory should contain:
            - `our_trades.csv` - Individual trade records
            - `block_records.csv` - Block-by-block battery operations
            """)
            return

    result_dir = Path(result_dir_input)

    if not result_dir.exists():
        st.error(f"❌ Directory does not exist: {result_dir}")
        return

    try:
        with st.spinner("Loading simulation data..."):
            our_trades, block_records, overall_statistics = cached_load_simulation_data(
                str(result_dir)
            )

    except FileNotFoundError as e:
        st.error(f"❌ {e}")
        return
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        return

    if not block_records:
        st.warning("⚠️ No block records found. Cannot display visualizations.")
        return

    # Get date range
    try:
        start_date, end_date = get_date_range(block_records)
        st.sidebar.success(f"📅 Data range: {start_date} to {end_date}")
    except ValueError as e:
        st.error(f"❌ {e}")
        return

    # Date selection
    st.sidebar.header("📊 Visualization Options")

    selected_date = st.sidebar.date_input(
        "Select Date for Daily View", value=start_date, min_value=start_date, max_value=end_date
    )

    # Main content area
    tab1, tab2 = st.tabs(["📈 Daily View", "📊 Overview"])

    with tab1:
        st.header(f"{selected_date}")

        # Filter data for selected date
        daily_trades, daily_blocks = filter_data_by_date(our_trades, block_records, selected_date)

        if not daily_blocks:
            st.warning(f"⚠️ No data available for {selected_date}")
        else:
            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("🔋 State of Charge (SoC)")
                soc_chart = create_soc_chart(daily_blocks)
                st.plotly_chart(soc_chart, use_container_width=True)

                # SoC statistics
                soc_values = [record.end_soc for record in daily_blocks.values()]
                if soc_values:
                    st.metric("SoC Range", f"{min(soc_values):.2f} - {max(soc_values):.2f} MWh")

            with col2:
                st.subheader("📊 Trading Volume")
                trading_chart = create_enhanced_trading_volume_chart_with_totals(
                    daily_trades, daily_blocks
                )
                st.plotly_chart(trading_chart, use_container_width=True)

                # Trading statistics
                if daily_trades:
                    n_trades = len(daily_trades)
                    sell_trades = len([t for t in daily_trades if t.quantity > 0])
                    buy_trades = len([t for t in daily_trades if t.quantity < 0])

                    col2a, col2b, col2c = st.columns(3)
                    with col2a:
                        st.metric("Total Trades", n_trades)
                    with col2b:
                        st.metric("Sell Trades", sell_trades)
                    with col2c:
                        st.metric("Buy Trades", buy_trades)
                else:
                    st.info("No trades on this date")

            # Detailed trade information
            if daily_trades:
                st.subheader("📋 Trade Details")

                # Create trade details table
                trade_data = []
                for trade in sorted(daily_trades, key=lambda x: x.target_time):
                    trade_data.append(
                        {
                            "Target Time": trade.target_time.strftime("%H:%M"),
                            "Type": "Sell" if trade.quantity > 0 else "Buy",
                            "Quantity (MWh)": f"{abs(trade.quantity):.2f}",
                            "Price (EUR/MWh)": f"{trade.price:.2f}",
                            "Value (EUR)": f"{abs(trade.quantity * trade.price):.2f}",
                            "Counterparty": f"{trade.counterparty.agent}-{trade.counterparty.unit}",
                        }
                    )

                st.dataframe(trade_data, use_container_width=True)

            # Block details
            st.subheader("🔋 Block Records")
            block_data = []
            for block_time, record in sorted(daily_blocks.items()):
                block_data.append(
                    {
                        "Block Time": block_time.strftime("%H:%M"),
                        "Initial SoC (MWh)": f"{record.initial_soc:.2f}",
                        "End SoC (MWh)": f"{record.end_soc:.2f}",
                        "Trade Volume (MWh)": f"{record.trading_volume:.2f}",
                        "Trade Income (EUR)": f"{record.trading_income:.2f}",
                        "Imbalance Volume (MWh)": f"{record.imbalance_volume:.2f}",
                        "Imbalance Cost (EUR)": f"{record.imbalance_cost:.2f}",
                    }
                )

            st.dataframe(block_data, use_container_width=True)

    with tab2:
        # Calculate daily profits
        daily_profits = calculate_daily_profits(block_records)

        if not daily_profits.empty:
            st.subheader("💰 Daily Profit Chart")
            # Daily profit chart
            profit_chart = create_daily_profit_chart(daily_profits)
            st.plotly_chart(profit_chart, use_container_width=True)

            # Detailed profit breakdown
            st.subheader("📊 Daily Profit Breakdown")

            # Format dataframe for display
            display_df = daily_profits.copy()
            display_df["date"] = display_df["date"].astype(str)
            display_df = display_df.rename(
                columns={
                    "date": "Date",
                    "trading_income": "Trading Income (EUR)",
                    "imbalance_cost": "Imbalance Cost (EUR)",
                    "total_profit": "Total Profit (EUR)",
                }
            )

            # Format numbers
            for col in ["Trading Income (EUR)", "Imbalance Cost (EUR)", "Total Profit (EUR)"]:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}")

            st.dataframe(display_df, use_container_width=True, hide_index=True)

        else:
            st.warning("⚠️ No profit data available")

        # Show overall statistics if available
        if overall_statistics:
            st.subheader("📈 Overall Statistics")

            # Get all field information from the model class
            fields = overall_statistics.__class__.model_fields
            field_names = list(fields.keys())

            # Display fields in groups of 4
            for i in range(0, len(field_names), 4):
                cols = st.columns(4)
                for j, field_name in enumerate(field_names[i : i + 4]):
                    if j < len(cols):
                        field_info = fields[field_name]
                        field_value = getattr(overall_statistics, field_name)

                        # Format field name for display
                        display_name = field_name.replace("_", " ").title()

                        # Format value based on type and name
                        if isinstance(field_value, datetime.datetime):
                            formatted_value = field_value.strftime("%Y-%m-%d %H:%M")
                        elif isinstance(field_value, float):
                            if "rate" in field_name or "utilization" in field_name:
                                formatted_value = f"{field_value:.1%}"
                            else:
                                formatted_value = f"{field_value:.2f}"
                        else:
                            formatted_value = str(field_value)

                        # Get description from field info
                        description = field_info.description if field_info.description else ""

                        with cols[j]:
                            st.metric(label=display_name, value=formatted_value, help=description)


if __name__ == "__main__":
    main()
