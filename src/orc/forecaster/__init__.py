"""Forecasting with Reservoir Computers."""

from orc.forecaster.base import CRCForecasterBase, RCForecasterBase
from orc.forecaster.models import CESNForecaster, EnsembleESNForecaster, ESNForecaster
from orc.forecaster.train import (
    accumulate_RCForecaster,
    train_CESNForecaster,
    train_EnsembleESNForecaster,
    train_ESNForecaster,
    train_RCForecaster,
    train_RCForecaster_streaming,
)

__all__ = [
    "RCForecasterBase",
    "CRCForecasterBase",
    "ESNForecaster",
    "CESNForecaster",
    "EnsembleESNForecaster",
    "train_RCForecaster",
    "train_RCForecaster_streaming",
    "accumulate_RCForecaster",
    "train_ESNForecaster",
    "train_CESNForecaster",
    "train_EnsembleESNForecaster",
]
