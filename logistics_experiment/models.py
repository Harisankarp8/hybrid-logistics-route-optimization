"""Model training and evaluation, invoked only when explicitly requested."""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

from .data import PROXIES


def metrics(actual, predicted):
    result = {}
    for i, name in enumerate(PROXIES):
        y, y_hat = actual[:, i], predicted[:, i]
        result[name] = {
            "mae": float(mean_absolute_error(y, y_hat)),
            "rmse": float(np.sqrt(mean_squared_error(y, y_hat))),
            "r2": float(r2_score(y, y_hat)) if len(y) > 1 and np.ptp(y) > 0 else None,
        }
    return result


def fit_predictors(prepared, config):
    # Check the optional dependency before starting even the lightweight fits.
    from .neural import initialize_tensorflow, neural_predictors

    tf = initialize_tensorflow(config)
    x = prepared.train.features
    y = prepared.target_scaler.transform(prepared.train.targets)
    validation = (
        prepared.validation.features,
        prepared.target_scaler.transform(prepared.validation.targets),
    )
    for name, factory in (
        ("median", lambda: DummyRegressor(strategy="median")),
        ("ridge", lambda: Ridge(alpha=config.ridge_alpha)),
        ("mlp", lambda: MLPRegressor(
            hidden_layer_sizes=config.mlp_layers, max_iter=config.mlp_max_iter,
            random_state=config.seed, learning_rate_init=config.learning_rate,
        )),
    ):
        estimators = [factory().fit(x, target) for target in y.T]

        def predict(features, estimators=estimators):
            return np.column_stack([model.predict(features) for model in estimators])

        yield name, predict
    yield from neural_predictors(tf, x, y, validation, config)
