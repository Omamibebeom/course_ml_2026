"""Frame-wise behavior cloning baselines with shared state normalization."""

from collections.abc import Callable
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.spatial import cKDTree
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


MLP_ARCHITECTURES = {
    "mlp": ((64, 64), "relu"),
    "mlp_narrow": ((32, 32), "relu"),
    "mlp_deep": ((64, 64, 64), "relu"),
    "mlp_identity": ((64, 64), "identity"),
}
BASELINES = ("knn", "ridge", "mlp")
ABLATIONS = ("mlp_narrow", "mlp_deep", "mlp_identity")


@dataclass
class FittedPolicy:
    predict: Callable[[np.ndarray], np.ndarray]
    learned_parameters: int
    stored_floats: int
    iterations: int | None = None
    hit_iteration_limit: bool = False


def fit_policy(model: str, states: np.ndarray, actions: np.ndarray, seed: int,
               *, one_hot_width: int = 0) -> FittedPolicy:
    scaler = StandardScaler().fit(states)
    mean = scaler.mean_.astype(np.float32)
    # Prevent almost-constant coordinates from amplifying floating-point noise.
    scale = np.maximum(scaler.scale_, 1e-3).astype(np.float32)
    if one_hot_width:
        mean[-one_hot_width:] = 0
        scale[-one_hot_width:] = 1
    states = (states - mean) / scale
    actions = np.clip(actions, -1.0, 1.0)
    scaler_size = mean.size + scale.size

    def standardize(state: np.ndarray) -> np.ndarray:
        return (state.astype(np.float32, copy=False) - mean) / scale

    if model == "knn":
        tree = cKDTree(states)
        neighbors = min(5, len(states))

        def predict(state: np.ndarray) -> np.ndarray:
            indices = tree.query(standardize(state), k=[*range(1, neighbors + 1)])[1]
            return actions[indices].mean(axis=0)

        return FittedPolicy(predict, 0, states.size + actions.size + scaler_size)

    if model == "ridge":
        regressor = Ridge(alpha=1.0).fit(states, actions)
        weights, bias = regressor.coef_.T, regressor.intercept_

        def predict(state: np.ndarray) -> np.ndarray:
            return standardize(state) @ weights + bias

        n_parameters = weights.size + bias.size
        return FittedPolicy(predict, n_parameters, n_parameters + scaler_size)

    layers, activation = MLP_ARCHITECTURES[model]
    regressor = MLPRegressor(
        hidden_layer_sizes=layers,
        activation=activation,
        solver="adam",
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=300,
        n_iter_no_change=15,
        early_stopping=False,
        random_state=seed,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        regressor.fit(states, actions)
    hit_limit = any(issubclass(item.category, ConvergenceWarning) for item in caught)
    for item in caught:
        if not issubclass(item.category, ConvergenceWarning):
            warnings.warn(item.message, item.category, stacklevel=2)

    hidden_layers = list(zip(regressor.coefs_[:-1], regressor.intercepts_[:-1]))
    output_weights, output_bias = regressor.coefs_[-1], regressor.intercepts_[-1]
    use_relu = activation == "relu"

    def predict(state: np.ndarray) -> np.ndarray:
        hidden = standardize(state)
        for weights, bias in hidden_layers:
            hidden = hidden @ weights + bias
            if use_relu:
                hidden = np.maximum(hidden, 0)
        return hidden @ output_weights + output_bias

    n_parameters = sum(array.size for array in regressor.coefs_ + regressor.intercepts_)
    return FittedPolicy(
        predict, n_parameters, n_parameters + scaler_size, regressor.n_iter_, hit_limit
    )
