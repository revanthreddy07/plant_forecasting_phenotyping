"""Model registry."""
from __future__ import annotations

from .arhmm import ARHMM
from .base import Forecaster
from .baselines import LinearBaseline, Persistence
from .dtw_knn import DTWKNN
from .neural import LSTMForecaster, VanillaRNN

REGISTRY: dict[str, type[Forecaster]] = {
    "persistence": Persistence,
    "linear": LinearBaseline,
    "dtw_knn": DTWKNN,
    "arhmm": ARHMM,
    "rnn": VanillaRNN,
    "lstm": LSTMForecaster,
}

LABELS = {k: v.label for k, v in REGISTRY.items()}


def build_model(name: str, params: dict | None, seed: int = 0) -> Forecaster:
    params = dict(params or {})
    if name in {"arhmm", "rnn", "lstm"}:
        params.setdefault("seed", seed)
    return REGISTRY[name](**params)


__all__ = ["REGISTRY", "LABELS", "build_model", "Forecaster"]
