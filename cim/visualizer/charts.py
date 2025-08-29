"""
Chart generation utilities for visualization.

This module provides functions to create interactive charts using Plotly
for visualizing trading results and battery operations.
"""

import datetime

import pandas as pd
import plotly.graph_objects as go

from cim.simulator.electronics import BlockRecord
from cim.simulator.result import OurTradeRecord


def create_soc_chart(block_records: dict[datetime.datetime, BlockRecord]) -> go.Figure:
    """
    Create SoC (State of Charge) line chart showing continuous SoC changes.

    Args:
        block_records: Dictionary of block records for the day

    Returns:
        Plotly figure
    """
    if not block_records:
        fig = go.Figure()
        fig.add_annotation(text="No data available", x=0.5, y=0.5, showarrow=False)
        return fig

    # Sort by time for proper line chart
    sorted_records = sorted(block_records.items())

    # Create continuous SoC line (initial_soc -> end_soc for each hour)
    times = []
    soc_values = []

    for block_time, record in sorted_records:
        # Add initial SoC at block start
        times.append(block_time)
        soc_values.append(record.initial_soc)

        # Add end SoC at block end (1 hour later)
        end_time = block_time + datetime.timedelta(hours=1)
        times.append(end_time)
        soc_values.append(record.end_soc)

    fig = go.Figure()

    # Add single SoC line
    fig.add_trace(
        go.Scatter(
            x=times,
            y=soc_values,
            mode="lines+markers",
            name="SoC",
            line=dict(color="blue", width=2),
            marker=dict(size=4),
            hovertemplate="<b>SoC</b><br>Time: %{x}<br>SoC: %{y:.2f} MWh<extra></extra>",
        )
    )

    fig.update_layout(
        title="State of Charge (SoC) Changes",
        xaxis_title="Time",
        yaxis_title="SoC (MWh)",
        hovermode="x unified",
    )

    return fig


def create_trading_volume_chart(our_trades: list[OurTradeRecord]) -> go.Figure:
    """
    Create stacked bar chart for trading volumes.

    Args:
        our_trades: List of trades for the day

    Returns:
        Plotly figure
    """
    if not our_trades:
        fig = go.Figure()
        fig.add_annotation(text="No trades available", x=0.5, y=0.5, showarrow=False)
        return fig

    # Group trades by target time and separate sell/buy
    trades_data: dict[datetime.datetime, dict[str, list[OurTradeRecord]]] = {}

    for trade in our_trades:
        target_time = trade.target_time
        if target_time not in trades_data:
            trades_data[target_time] = {"sells": [], "buys": []}

        if trade.quantity > 0:  # Selling
            trades_data[target_time]["sells"].append(trade)
        else:  # Buying
            trades_data[target_time]["buys"].append(trade)

    # Sort by time
    sorted_times = sorted(trades_data.keys())

    fig = go.Figure()

    # Add sell trades (positive direction)
    show_legend = True
    for i, time in enumerate(sorted_times):
        sells = trades_data[time]["sells"]
        cumulative_sell = 0.0

        for j, trade in enumerate(sells):
            fig.add_trace(
                go.Bar(
                    x=[time],
                    y=[trade.quantity],
                    base=[cumulative_sell],
                    name=f"Sell {j + 1}" if len(sells) > 1 else "Sell",
                    marker_color="green",
                    marker_line=dict(color="darkgreen", width=2),  # Add border line
                    opacity=0.7,
                    width=1800000,  # Width in milliseconds (30 minutes)
                    hovertemplate=(
                        f"<b>Sell Trade</b><br>"
                        f"Time: {time}<br>"
                        f"Quantity: {trade.quantity:.2f} MWh<br>"
                        f"Price: {trade.price:.2f} EUR/MWh<br>"
                        f"Value: {trade.quantity * trade.price:.2f} EUR<br>"
                        f"Counterparty: {trade.counterparty.agent}<extra></extra>"
                    ),
                    showlegend=show_legend,
                )
            )
            cumulative_sell += trade.quantity
            show_legend = False  # Only show legend for first sell trade

    # Add buy trades (negative direction)
    show_legend = True
    for i, time in enumerate(sorted_times):
        buys = trades_data[time]["buys"]
        cumulative_buy = 0.0

        for j, trade in enumerate(buys):
            fig.add_trace(
                go.Bar(
                    x=[time],
                    y=[trade.quantity],  # Already negative
                    base=[cumulative_buy],
                    name=f"Buy {j + 1}" if len(buys) > 1 else "Buy",
                    marker_color="red",
                    marker_line=dict(color="darkred", width=2),  # Add border line
                    opacity=0.7,
                    width=1800000,  # Width in milliseconds (30 minutes)
                    hovertemplate=(
                        f"<b>Buy Trade</b><br>"
                        f"Time: {time}<br>"
                        f"Quantity: {abs(trade.quantity):.2f} MWh<br>"
                        f"Price: {trade.price:.2f} EUR/MWh<br>"
                        f"Value: {abs(trade.quantity) * trade.price:.2f} EUR<br>"
                        f"Counterparty: {trade.counterparty.agent}<extra></extra>"
                    ),
                    showlegend=show_legend,
                )
            )
            cumulative_buy += trade.quantity
            show_legend = False  # Only show legend for first buy trade

    # Calculate totals for title
    trading_volume = sum(trade.quantity for trade in our_trades)  # Net volume
    total_revenue = sum(trade.quantity * trade.price for trade in our_trades)

    fig.update_layout(
        title=f"Trading Volume - Total Net: {trading_volume:.2f} MWh, Revenue: {total_revenue:.2f} EUR",
        xaxis_title="Target Time",
        yaxis_title="Volume (MWh)",
        barmode="stack",
        hovermode="closest",
        bargap=0.1,  # Reduce gap between bars to make them wider
        bargroupgap=0.05,  # Reduce gap between bar groups
    )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    return fig


def create_daily_profit_chart(daily_profits: pd.DataFrame) -> go.Figure:
    """
    Create daily profit bar chart.

    Args:
        daily_profits: DataFrame with daily profit data

    Returns:
        Plotly figure
    """
    if daily_profits.empty:
        fig = go.Figure()
        fig.add_annotation(text="No profit data available", x=0.5, y=0.5, showarrow=False)
        return fig

    fig = go.Figure()

    # Add total profit bars
    fig.add_trace(
        go.Bar(
            x=daily_profits["date"],
            y=daily_profits["total_profit"],
            name="Total Profit",
            marker_color=["green" if x >= 0 else "red" for x in daily_profits["total_profit"]],
            hovertemplate=(
                "<b>Daily Profit</b><br>Date: %{x}<br>Total Profit: %{y:.2f} EUR<br><extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Daily Profit (Including Imbalance Penalties)",
        xaxis_title="Date",
        yaxis_title="Profit (EUR)",
        hovermode="x unified",
    )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    return fig


def create_enhanced_trading_volume_chart_with_totals(
    our_trades: list[OurTradeRecord], block_records: dict[datetime.datetime, BlockRecord]
) -> go.Figure:
    """
    Create enhanced trading volume chart with imbalance costs included in title.

    Args:
        our_trades: List of trades for the day
        block_records: Block records for the day (for imbalance costs)

    Returns:
        Plotly figure with enhanced title
    """
    fig = create_trading_volume_chart(our_trades)

    if not our_trades and not block_records:
        return fig

    # Calculate totals
    total_trading_volume = sum(trade.quantity for trade in our_trades)
    total_trading_revenue = sum(trade.quantity * trade.price for trade in our_trades)
    total_imbalance_cost = sum(record.imbalance_cost for record in block_records.values())
    total_revenue_with_imbalance = total_trading_revenue + total_imbalance_cost

    # Update title with imbalance penalty included
    fig.update_layout(
        title=(
            f"Net: {total_trading_volume:.2f} MWh, {total_revenue_with_imbalance:.2f} EUR "
            f"(Trading: {total_trading_revenue:.2f}, Imbalance: {total_imbalance_cost:.2f})"
        )
    )

    return fig
