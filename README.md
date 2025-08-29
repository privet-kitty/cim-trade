# Arbitrage Experiment on Continuous Intraday Market

This repository contains an experimental implementation of an arbitrage strategy on the continuous intraday market.

## Usage

### Setup

You need to have [uv](https://github.com/astral-sh/uv) installed.

1. Create a virtual environment and install the dependencies with `uv sync --frozen`.
2. Download the OMIE data to `data/omie`. You may want to use the `tools/download_omie.py` script to download the data.

### Running the Simulation

You can run the simulation with rolling intrinsic strategy by executing `tools/rolling_intrinsic_simulation.py`:

```bash
uv run python tools/rolling_intrinsic_simulation.py
```
