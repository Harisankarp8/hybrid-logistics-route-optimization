# Hybrid Logistics Route Optimization

A logistics waypoint recommendation prototype that compares MLP, LSTM, 1D CNN, and CNN?BiLSTM regressors within a genetic search and nearest-neighbor workflow.

**GitHub topics:** `logistics`, `genetic-algorithm`, `tensorflow`, `bilstm`, `nearest-neighbors`, `optimization`

## Methodology

- Inputs are fuel consumption rate, traffic congestion, warehouse inventory, loading/unloading time, and disruption likelihood. The code predicts delay risk and shipping cost with separate regressors. The experiments construct proxy labels from weighted combinations of those inputs and scale them into risk and cost ranges.
- The hybrid model applies a 1D convolution across a reshaped feature vector, followed by bidirectional LSTM and dense layers. Its positions represent features from one record, with no time-series sequence.
- The genetic algorithm searches continuous feature combinations within observed per-feature ranges. It selects the best-scoring parents and uses crossover and mutation. Fitness gives equal weight to predicted delay risk and normalized predicted cost. The hybrid clips normalized predicted cost to the interval from zero to one.
- Five nearest neighbors in standardized feature space link the selected combination back to historical observations. The code reports their recorded coordinates and predicted risk and cost. Travel order, road-network distances, vehicle capacity, and time windows are outside the implemented constraints.

## Installation

From this repository folder, create a virtual environment and install the dependencies. The commands below use Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements list direct imports and Jupyter tooling. Package versions and runtime compatibility have yet to be tested.

## Data and execution

Place an authorized copy of `dynamic_supply_chain_logistics_dataset.csv` at `data/dynamic_supply_chain_logistics_dataset.csv`. The original CSV's publisher and redistribution terms remain unverified. Use a header row with the five feature columns above in their source-code spelling, plus `vehicle_gps_latitude`, `vehicle_gps_longitude`, `delay_probability`, and `shipping_costs`. The MLP section checks the target columns before creating proxy labels and reads the CSV before the later sections with synthetic fallbacks.

Open the canonical experiment notebook with:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook Project_final.ipynb
```

Run one experiment block at a time, or run all four and generate local dashboards with `.\.venv\Scripts\python.exe project_final.py`. Both entry points use the relative data path above in place of the original absolute paths. The script's original notebook-export source link was removed from staging.

## Results and limitations

The experiments compute held-out MAE, RMSE, and R? for the regression targets and plot optimization fitness. The original notebook's saved output reports the following R² values for the generated proxy targets. These historical outputs were transcribed from the source notebook and have yet to be reproduced.

| Experiment | Delay-risk R² | Shipping-cost R² |
|---|---:|---:|
| MLP | 0.9671 | 0.9904 |
| LSTM | 0.9689 | 0.9902 |
| 1D CNN | 0.9673 | 0.9901 |
| CNN–BiLSTM | 0.9967 | 0.9962 |

The saved CNN–BiLSTM output also reports risk MAE 0.0128 and RMSE 0.0159, and cost MAE 5.10, RMSE 6.32, and MAPE 4.45%.

Proxy-label prediction alone cannot establish improvement in actual shipping costs or delay rates. Scaling is fit before the train/test split in the current implementation, and nearest-neighbor matching uses the full cleaned dataset.

## Follow-up work

Fit preprocessing on training data only, evaluate on observed targets, and compare against simple baselines. To evaluate routing itself, define travel costs and operational constraints and compare feasible routes on a common benchmark.
