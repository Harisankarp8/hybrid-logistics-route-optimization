"""Load data, split records, and fit preprocessing on training rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURES = (
    "fuel_consumption_rate", "traffic_congestion_level",
    "warehouse_inventory_level", "loading_unloading_time",
    "disruption_likelihood_score",
)
SOURCE_TARGETS = ("delay_probability", "shipping_costs")
COORDINATES = ("vehicle_gps_latitude", "vehicle_gps_longitude")
PROXIES = ("risk_proxy", "cost_proxy")
REQUIRED = FEATURES + SOURCE_TARGETS + COORDINATES


def load_dataset(path):
    """Read an explicit CSV. Loading errors never switch to demonstration data."""
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError) as error:
        raise ValueError("Could not read the CSV. Check its path, encoding and format.") from error
    return validate_dataset(frame)


def validate_dataset(frame):
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Required columns missing: {', '.join(missing)}")
    clean = frame.copy()
    for name in FEATURES + SOURCE_TARGETS:
        raw = clean[name]
        numeric = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & ~np.isfinite(numeric)
        if invalid.any():
            raise ValueError(f"{name} contains nonnumeric or nonfinite values.")
        clean[name] = numeric
    # Coordinates are optional for modeling. Invalid pairs are excluded at lookup.
    for name in COORDINATES:
        clean[name] = pd.to_numeric(clean[name], errors="coerce")
    clean = clean.dropna(subset=list(FEATURES)).reset_index(drop=True)
    if clean.empty:
        raise ValueError("No records have complete model features.")
    return clean


def synthetic_dataset(size, seed):
    """Independent demonstration rows, with placeholders for unused source targets."""
    if type(size) is not int or size < 5:
        raise ValueError("Synthetic data needs at least five rows.")
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.uniform([5, 0, 0, 0.5, 0], [20, 10, 1000, 5, 1], (size, len(FEATURES))),
        columns=FEATURES,
    )
    frame[SOURCE_TARGETS[0]] = np.nan
    frame[SOURCE_TARGETS[1]] = np.nan
    # Artificial points for exercising coordinate validation, without route linkage.
    frame[list(COORDINATES)] = rng.uniform(-1, 1, (size, 2))
    return frame


def split_records(frame, *, seed, validation_fraction, test_fraction, chronological):
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError("Fractions must be positive and sum to less than one.")
    count = len(frame)
    n_validation = int(count * validation_fraction)
    n_test = int(count * test_fraction)
    n_train = count - n_validation - n_test
    if min(n_train, n_validation, n_test) < 1:
        raise ValueError("Too few records for nonempty train, validation and test splits.")
    if chronological:
        if "timestamp" not in frame:
            raise ValueError("Chronological splitting requires a timestamp column.")
        times = pd.to_datetime(frame["timestamp"], format="ISO8601", errors="coerce", utc=True)
        if times.isna().any():
            raise ValueError("Chronological splitting requires parseable timestamps.")
        order = np.argsort(times.to_numpy(), kind="stable")
        sorted_times = times.iloc[order].reset_index(drop=True)
        for boundary in (n_train, n_train + n_validation):
            if sorted_times.iloc[boundary - 1] == sorted_times.iloc[boundary]:
                raise ValueError("A split boundary crosses tied timestamps. Adjust the fractions.")
    else:
        order = np.random.default_rng(seed).permutation(count)
    return tuple(frame.iloc[part].copy() for part in
                 np.split(order, [n_train, n_train + n_validation]))


def feature_matrix(frame):
    return frame.loc[:, list(FEATURES)].to_numpy(dtype=float)


def proxy_inputs(frame):
    fuel, traffic, inventory, handling, disruption = feature_matrix(frame).T
    return np.column_stack((
        0.4 * traffic + 0.3 * disruption + 0.2 * handling - 0.1 * inventory / 1000,
        0.6 * fuel + 0.3 * traffic + 0.1 * disruption,
    ))


@dataclass
class Partition:
    records: pd.DataFrame
    features: np.ndarray
    targets: np.ndarray


@dataclass
class PreparedData:
    train: Partition
    validation: Partition
    test: Partition
    feature_scaler: StandardScaler
    target_scaler: MinMaxScaler


def prepare_data(frame, config):
    frames = split_records(
        frame, seed=config.seed, validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction, chronological=config.chronological,
    )
    x_scaler = StandardScaler().fit(feature_matrix(frames[0]))
    proxy_scaler = MinMaxScaler().fit(proxy_inputs(frames[0]))
    streams = np.random.SeedSequence(config.seed).spawn(len(frames))
    partitions = []
    for records, stream in zip(frames, streams):
        scaled = proxy_scaler.transform(proxy_inputs(records))
        noise = np.random.default_rng(stream).normal(
            scale=(config.risk_noise, config.cost_noise), size=scaled.shape
        )
        risk = np.clip(scaled[:, 0] + noise[:, 0], 0, 1)
        cost = 50 + 450 * scaled[:, 1] + noise[:, 1]
        targets = np.column_stack((risk, cost))
        records[list(PROXIES)] = targets
        partitions.append(Partition(records, x_scaler.transform(feature_matrix(records)), targets))
    y_scaler = MinMaxScaler().fit(partitions[0].targets)
    return PreparedData(*partitions, x_scaler, y_scaler)
