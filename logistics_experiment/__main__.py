"""Command-line entry point. Running without --train only prepares data."""

import argparse
import json

from .config import Config
from .data import feature_matrix, load_dataset, prepare_data, synthetic_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", help="Path to an authorized local CSV.")
    inputs.add_argument("--synthetic", type=int, metavar="ROWS", help="Use generated demo rows.")
    parser.add_argument("--config", help="JSON file overriding default experiment settings.")
    parser.add_argument("--train", action="store_true", help="Explicitly fit and evaluate all models.")
    args = parser.parse_args(argv)
    try:
        config = Config.from_json(args.config) if args.config else Config()
        frame = (load_dataset(args.data) if args.data is not None
                 else synthetic_dataset(args.synthetic, config.seed))
        prepared = prepare_data(frame, config)
        summary = {
            "input": "synthetic" if args.synthetic is not None else "local CSV",
            "split": "chronological" if config.chronological else "seeded random",
            "seed": config.seed,
            "rows": {name: len(getattr(prepared, name).records)
                     for name in ("train", "validation", "test")},
            "training": args.train,
        }
        if args.train:
            summary["models"] = run_models(prepared, config)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


def run_models(prepared, config):
    from .models import fit_predictors, metrics
    from .optimize import (
        eligible_record_search, eligible_records, genetic_search, match_waypoints, score_profiles,
    )

    # Fail on unusable coordinates before starting any model fits.
    eligible_records(prepared)
    results = {}
    for name, predict in fit_predictors(prepared, config):
        candidate, score, history = genetic_search(prepared, predict, config)
        _, baseline_score = eligible_record_search(prepared, predict, config)
        matches = match_waypoints(candidate, prepared, config.neighbors)
        match_scores = score_profiles(
            feature_matrix(matches),
            predict, prepared.feature_scaler, config,
        )
        results[name] = {
            "test_proxy_metrics": metrics(
                prepared.test.targets,
                prepared.target_scaler.inverse_transform(predict(prepared.test.features)),
            ),
            "ga_objective": score,
            "eligible_record_objective": baseline_score,
            "ga_history": history,
            "waypoint_feature_distances": matches["feature_distance"].tolist(),
            "waypoint_objective_changes": (match_scores - score).tolist(),
        }
    return results


if __name__ == "__main__":
    main()
