# Hybrid Logistics Route Optimization

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat)

A logistics decision-support prototype that estimates delay-risk and shipping-cost proxies, searches for a lower-scoring operating profile, and matches it to recorded waypoints.

[Recommended quickstart](#prepare-data-without-training) · [Historical workflow](#architecture-and-workflow) · [Historical results](#historical-results)

## Reproducible proxy experiment

**Start here:** use the `logistics_experiment` CLI for data preparation and lightweight tests. Neural training remains unverified. The original script and notebook remain available as historical entry points. The saved values below came from those historical experiments.

| Method | Historical experiments | Revised experiment |
|---|---|---|
| Input | Different cleaning rules and fallbacks per model | One schema check and missing-feature policy. Synthetic rows require an explicit option. |
| Targets | Source fields overwritten and hybrid noise reduced | Original fields retained. One set of `risk_proxy` and `cost_proxy` values and noise settings is shared by all models. |
| Split and scaling | Full-dataset transformations before a random split | Disjoint train, validation, and test partitions. All three transformations are fitted on training rows. |
| Evaluation | Four neural model variants with different target noise and protocols | Median and ridge baselines plus MLP, LSTM, CNN, and CNN?BiLSTM. All receive the same split, features, targets, and metrics. |
| Search and matching | Mutation could exceed bounds. Lookup included test records. | Bounded, seeded, batched search with an eligible-record baseline. Waypoint matching uses only valid training records. |

### Prepare data without training

Run these commands from the repository root in the Python environment you intend to use.

```powershell
python -m logistics_experiment --synthetic 25 --config config/smoke.json
python -m logistics_experiment --data "data/dynamic_supply_chain_logistics_dataset.csv"
python -m unittest discover -s tests -v
```

The first command uses independent synthetic rows with artificial points for testing. The second command reads an authorized local CSV at the path you supply. Neither command trains models without `--train`. A missing or unreadable CSV produces an error. No CSV is copied into this repository.

The loader requires the five features, two source target columns, and two coordinate columns listed below. It rejects nonnumeric or nonfinite feature and source-target values. Missing features exclude a row from modeling. Missing source targets remain untouched and do not exclude a row. Missing, malformed, or out-of-range coordinates exclude a row from the waypoint pool. The CLI prints aggregate diagnostics without printing coordinates.

### Configure splits, models, and search

Start with [the smoke configuration](config/smoke.json). JSON settings override [the defaults](logistics_experiment/config.py). The default split is seeded random with 60% training, 20% validation and 20% test, subject to integer rounding. Use `"chronological": true` only after confirming that `timestamp` represents prediction-time ordering. The loader expects ISO 8601 timestamps in this mode, treats naive timestamps as UTC, sorts them, and rejects boundaries that split a tied timestamp. Synthetic rows carry no timestamps or inferred shipment histories.

Proxy formulas use training-fitted ranges and the same noise settings for every model. Risk is clipped to zero through one. Cost is expressed on the proxy's scale, with a nominal train-fitted 50?500 range before noise. A second training-only scaler normalizes both targets for model fitting and the search objective. A separate validation set drives neural early stopping and learning-rate reduction. Final test MAE, RMSE, and R? are calculated in the original proxy scale, with R? omitted when undefined. The code supplies no observed-outcome or temporal forecast evaluation. The LSTM has one timestep containing the five features. The CNN and CNN?BiLSTM operate over the feature positions within a single row.

The GA evaluates candidate batches with a weighted mean of the two normalized predictions. The weights, population size, generations, and mutation rate are configurable. Candidates stay within training-derived per-feature bounds. Predictions can extrapolate beyond the training target range, so the objective is a relative score. Independent feature bounds do not prove that combinations are operationally feasible. A baseline scores eligible training records with the same objective. The nearest-neighbor lookup also uses those records. It returns standardized Euclidean feature distances and caps the number of neighbors at the available pool size. Those distances are not geographic distances, and the returned records are candidate waypoints without a stop sequence or road route.

### Dependencies and future training

Preparation and tests use NumPy, pandas, and scikit-learn. The local checks used Python 3.9.6 and the versions in [requirements-lightweight.txt](requirements-lightweight.txt). TensorFlow is imported only when model fitting is requested. The original [requirements.txt](requirements.txt) remains the broader dependency list for the historical notebook and script.

After approving a compatible TensorFlow environment, start with this synthetic smoke run:

```powershell
python -m logistics_experiment --synthetic 80 --config config/smoke.json --train
```

This targets one epoch per neural fit, a short MLP fit, and a small GA. Verify finite metrics and output shapes before attempting a timed run on authorized data. Model settings and seeds are shared through the JSON configuration. TensorFlow's seeded, deterministic execution is enabled by default where the backend supports it. Results can still differ across framework versions, operating systems, and hardware.

Neural training remains unverified. The revised comparison has no training results yet. Keep the historical metrics separate. The source cost, delay probability, timestamp semantics, and dataset redistribution rights remain unverified. Further validation requires a fair rerun, evidence of predictor availability at decision time, and an independently supported interpretation of any source outcomes.

## Problem

Logistics teams face competing delay and cost pressures. This study asks whether predictive models can guide a search over operational features and identify historical observations that resemble the resulting profile.

## Objectives

- Compare MLP, LSTM, 1D CNN, and CNN–BiLSTM regressors on the same type of logistics input.
- Minimize a combined risk and cost score through genetic search.
- Translate the selected feature profile into geographically located historical observations.

## Key features

- Separate risk and cost predictors using five operational inputs.
- Genetic search over observed feature ranges, followed by five-nearest-neighbor matching.
- Regression diagnostics, fitness histories, and local dashboards generated by the experiment code.

## Technology stack

TensorFlow/Keras for neural regressors, scikit-learn for preprocessing, regression metrics and nearest neighbors, pandas and NumPy for data handling, and Matplotlib and seaborn for plots.

## Methodology

1. Clean records and construct proxy labels from weighted inputs. Risk uses congestion, disruption likelihood, loading/unloading time, and inventory. Cost uses fuel consumption, congestion, and disruption likelihood.
2. Train separate regressors for delay risk and shipping cost. In the hybrid variant, a 1D convolution processes the reshaped feature vector and a bidirectional LSTM summarizes the feature positions before dense prediction. The positions are features from one record.
3. Initialize candidate feature vectors within observed per-feature bounds. Rank candidates by fitness, retain higher-ranked parents, and apply crossover and mutation. The objective is **0.5 × predicted risk + 0.5 × normalized predicted cost**. The hybrid clips normalized predicted cost to the zero-to-one interval.
4. Query five neighbors in standardized feature space using a Ball Tree. Report their recorded latitude and longitude with model predictions. The output is a list of waypoint candidates.

## Architecture and workflow

```mermaid
flowchart TD
    A["Cleaned logistics records"] --> B["Operational features and proxy targets"]
    B --> C["Train separate risk and cost regressors"]
    C --> D["CNN and bidirectional LSTM hybrid"]
    E["Candidate profiles within observed feature bounds"] --> F["Score predicted risk and normalized cost"]
    D --> F
    F --> G["Genetic selection, crossover, and mutation"]
    G --> F
    G --> H["Best-scoring feature profile"]
    H --> I["Five nearest records in standardized feature space"]
    B --> I
    I --> J["Recorded coordinates and predicted values"]
```

## Repository structure

| File | Purpose |
|---|---|
| [`Project_final.ipynb`](Project_final.ipynb) | Canonical experiments and visualizations. |
| [`project_final.py`](project_final.py) | Script entry point for the four experiment blocks. |
| [`logistics_experiment/`](logistics_experiment/) | Revised CLI, preprocessing, models, search, and matching. |
| [`config/smoke.json`](config/smoke.json) | Settings for a future short synthetic training run. |
| [`tests/`](tests/) | Lightweight deterministic tests. |
| [`requirements-lightweight.txt`](requirements-lightweight.txt) | Versions verified for preparation and tests. |
| [`requirements.txt`](requirements.txt) | Dependencies for the original implementations. |
| [`.gitignore`](.gitignore) | Excludes local data, credentials, and generated artifacts. |

## Installation

The instructions in this section are for the historical notebook and script. For the recommended workflow, start with [preparation and lightweight tests](#prepare-data-without-training).

From the repository root in PowerShell, create a virtual environment and install the [listed dependencies](requirements.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dependency versions are unpinned. Runtime compatibility has yet to be verified.

## Usage

Open [Project_final.ipynb](Project_final.ipynb) and run one experiment block at a time, or execute all blocks from the repository root.

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook Project_final.ipynb
# Alternatively, run every block and generate local dashboards.
.\.venv\Scripts\python.exe project_final.py
```

The MLP block reads the CSV before later blocks with synthetic fallbacks. Running the full workflow can train several neural models.

## Dataset and inputs

Provide an authorized copy of `dynamic_supply_chain_logistics_dataset.csv` at `data/dynamic_supply_chain_logistics_dataset.csv`. The original publisher and redistribution terms remain unverified. Use a header row containing:

- Features `fuel_consumption_rate`, `traffic_congestion_level`, `warehouse_inventory_level`, `loading_unloading_time`, and `disruption_likelihood_score`.
- Coordinates `vehicle_gps_latitude` and `vehicle_gps_longitude`.
- Source target columns `delay_probability` and `shipping_costs`. The first block expects these columns before the code replaces their values with proxy targets.

## Historical results

These tables describe the original implementation. The revised comparison has yet to run. The lower hybrid proxy noise makes the historical scores unsuitable for ranking the architectures.

The original notebook recorded the following results on generated proxy targets. The saved values have yet to be independently reproduced.

| Regressor | Delay-risk R² | Shipping-cost R² |
|---|---:|---:|
| MLP | 0.9671 | 0.9904 |
| LSTM | 0.9689 | 0.9902 |
| 1D CNN | 0.9673 | 0.9901 |
| CNN–BiLSTM | 0.9967 | 0.9962 |

| CNN–BiLSTM target | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Delay-risk proxy | 0.0128 | 0.0159 | — |
| Shipping-cost proxy | 5.10 | 6.32 | 4.45% |

## Known limitations

- The proxy labels are derived from the inputs. These scores do not measure observed delays, shipping costs, or operational savings.
- Scaling is fit before the train/test split. Neighbor matching uses the full cleaned dataset.
- Feature bounds do not enforce feasibility across feature combinations. The code does not sequence waypoints or enforce road distances, capacity, or time windows.

## Future improvements

- Fit preprocessing on training data only and compare against simple baselines on observed outcomes.
- Define an explicit route objective and operational constraints, then evaluate feasible routes on a common benchmark.

## Acknowledgements and attribution

The staged script and notebook are the source for the methodology and historical metrics. Dataset attribution remains pending confirmation of the original publisher.
