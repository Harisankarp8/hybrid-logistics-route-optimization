"""Bounded feature-space search and training-only waypoint matching."""

import random

import numpy as np

from .data import COORDINATES, FEATURES, feature_matrix


def eligible_records(prepared):
    records = prepared.train.records
    coordinates = records.loc[:, list(COORDINATES)].to_numpy(dtype=float)
    valid = np.isfinite(coordinates).all(axis=1) & (
        np.abs(coordinates) <= [90, 180]
    ).all(axis=1)
    pool = records.iloc[np.flatnonzero(valid)].copy()
    if pool.empty:
        raise ValueError("No training records have valid coordinate pairs.")
    return pool


def objective(normalized_targets, config):
    predictions = np.asarray(normalized_targets, dtype=float)
    if (predictions.ndim != 2 or predictions.shape[1] != 2
            or not np.isfinite(predictions).all()):
        raise ValueError("Predictors must return finite risk and cost pairs.")
    weights = np.array([config.risk_weight, config.cost_weight], dtype=float)
    return predictions @ (weights / weights.sum())


def score_profiles(candidates, predictor, feature_scaler, config):
    predictions = np.asarray(predictor(feature_scaler.transform(candidates)))
    if predictions.shape != (len(candidates), 2):
        raise ValueError("Predictor must return one risk and cost pair per candidate.")
    return objective(predictions, config)


def profile_bounds(prepared):
    rows = feature_matrix(prepared.train.records)
    return rows.min(axis=0), rows.max(axis=0)


def genetic_search(prepared, predictor, config):
    """Minimize predicted proxy scores subject to training feature bounds."""
    lower, upper = profile_bounds(prepared)
    # Independent, local Python RNG avoids changing randomness in model fits.
    rng = random.Random(config.seed)
    population = np.array([
        [rng.uniform(lo, hi) for lo, hi in zip(lower, upper)]
        for _ in range(config.population_size)
    ])
    best_candidate, best_score = None, float("inf")
    history = []
    parent_count = max(1, config.population_size // 5)
    for generation in range(config.generations):
        if (not np.isfinite(population).all() or (population < lower).any()
                or (population > upper).any()):
            raise ValueError("Candidate population violates training feature bounds.")
        scores = score_profiles(population, predictor, prepared.feature_scaler, config)
        ranking = np.argsort(scores, kind="stable")
        index = ranking[0]
        if scores[index] < best_score:
            best_candidate, best_score = population[index].copy(), float(scores[index])
        history.append(best_score)
        if generation + 1 == config.generations:
            break
        parents = population[ranking[:parent_count]]
        next_generation = list(parents)
        while len(next_generation) < config.population_size:
            first, second = rng.choice(parents), rng.choice(parents)
            child = [a if rng.random() < 0.5 else b for a, b in zip(first, second)]
            for i, value in enumerate(child):
                if rng.random() < config.mutation_rate:
                    child[i] = value * rng.uniform(0.95, 1.05)
            next_generation.append(np.clip(child, lower, upper))
        population = np.asarray(next_generation)
    return best_candidate, best_score, history


def eligible_record_search(prepared, predictor, config):
    pool = eligible_records(prepared)
    candidates = feature_matrix(pool)
    scores = score_profiles(candidates, predictor, prepared.feature_scaler, config)
    best = int(np.argmin(scores))
    return candidates[best].copy(), float(scores[best])


def match_waypoints(candidate, prepared, neighbors):
    """Return training-only candidates ordered by standardized Euclidean distance."""
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError("neighbors must be a positive integer.")
    candidate = np.asarray(candidate, dtype=float)
    if candidate.shape != (len(FEATURES),) or not np.isfinite(candidate).all():
        raise ValueError("Candidate must contain one finite value per model feature.")
    pool = eligible_records(prepared)
    scaled = prepared.feature_scaler.transform(feature_matrix(pool))
    query = prepared.feature_scaler.transform(candidate.reshape(1, -1))[0]
    distances = np.linalg.norm(scaled - query, axis=1)
    order = np.argsort(distances, kind="stable")[:neighbors]
    matches = pool.iloc[order].loc[:, list(FEATURES + COORDINATES)].copy()
    matches["feature_distance"] = distances[order]
    return matches
