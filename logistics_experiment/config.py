"""Shared settings for both the CLI and the experiment functions."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    seed: int = 42
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    chronological: bool = False
    risk_noise: float = 0.05
    cost_noise: float = 10.0
    risk_weight: float = 0.5
    cost_weight: float = 0.5
    population_size: int = 50
    generations: int = 20
    mutation_rate: float = 0.1
    neighbors: int = 5
    ridge_alpha: float = 1.0
    mlp_layers: tuple = (64, 32)
    mlp_max_iter: int = 500
    lstm_units: int = 50
    cnn_filters: int = 64
    hybrid_filters: int = 128
    hybrid_lstm_units: int = 64
    lstm_epochs: int = 20
    cnn_epochs: int = 30
    hybrid_epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 0.001
    early_stopping_patience: int = 20
    lr_patience: int = 8
    deterministic_tensorflow: bool = True

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer.")
        for name in ("chronological", "deterministic_tensorflow"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean.")
        for name in (
            "population_size", "generations", "neighbors", "mlp_max_iter", "lstm_units",
            "cnn_filters", "hybrid_filters", "hybrid_lstm_units", "lstm_epochs",
            "cnn_epochs", "hybrid_epochs", "batch_size", "early_stopping_patience", "lr_patience",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.population_size < 2:
            raise ValueError("population_size must be at least two.")
        if (not isinstance(self.mlp_layers, (list, tuple)) or not self.mlp_layers
                or any(type(n) is not int or n < 1 for n in self.mlp_layers)):
            raise ValueError("mlp_layers must contain positive integers.")
        object.__setattr__(self, "mlp_layers", tuple(self.mlp_layers))
        for name in (
            "validation_fraction", "test_fraction", "risk_noise", "cost_noise",
            "risk_weight", "cost_weight", "mutation_rate", "ridge_alpha", "learning_rate",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if not (0 < self.validation_fraction < 1 and 0 < self.test_fraction < 1
                and self.validation_fraction + self.test_fraction < 1):
            raise ValueError("Split fractions must be positive and sum to less than one.")
        weight_sum = self.risk_weight + self.cost_weight
        if not math.isfinite(weight_sum) or weight_sum <= 0:
            raise ValueError("Objective weights must have a finite positive sum.")
        if self.mutation_rate > 1 or self.learning_rate <= 0:
            raise ValueError("Use mutation_rate in [0, 1] and a positive learning_rate.")

    @classmethod
    def from_json(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object.")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration settings: {', '.join(sorted(unknown))}")
        return cls(**values)
