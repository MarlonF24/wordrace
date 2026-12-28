"""Load fitted tree or linear estimators and predict with their recorded input columns."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import joblib
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge

from ..features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
    InputSchema,
)
from .config import (
    FeatureInputSettings,
)
from .outputs import (
    CostPredictionBatch,
)

CLASSICAL_MODEL_FILENAME = "classical.joblib"
"""Filename shared by classical training exports and their recorded fit recipes."""


class ClassicalCostModel(BaseModel):
    """Keep the fitted predictors and their selected input columns together."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    format_version: Literal[4] = 4
    """Version of the saved estimator fields."""
    cost_regressor: HistGradientBoostingRegressor | ExtraTreesRegressor | Ridge
    """Estimator of the minimum route cost for reachable pairs."""
    reachability: HistGradientBoostingClassifier
    """Classifier trained on all training rows. It never prunes search."""
    columns: np.ndarray
    """Original base/structure column indices accepted by __call__."""
    structural_width: NonNegativeInt
    """Number of additional graph columns expected after base inputs."""
    input_schema: InputSchema
    """Complete named base and graph-column layout checked before serving."""

    @model_validator(mode="after")
    def require_input_layout(self) -> Self:
        """Reject incompatible column meanings or invalid selected-column indices."""
        # Saved estimators select columns by index, so check their meanings before use.
        self.input_schema.require_layout(self.structural_width)
        if (
            self.columns.ndim != 1
            or not np.issubdtype(self.columns.dtype, np.integer)
            or not len(self.columns)
            or (self.columns < 0).any()
            or (self.columns >= COST_FEATURE_COUNT + self.structural_width).any()
            or len(np.unique(self.columns)) != len(self.columns)
        ):
            raise ValueError(
                "Classical model columns must be distinct valid input-column indices."
            )
        return self

    @property
    def graph_columns(self) -> tuple[str, ...]:
        """Return graph-column meanings from the complete saved input schema."""
        return self.input_schema.graph_columns

    @property
    def features(self) -> FeatureInputSettings:
        """Derive required inputs from the fitted estimator's recorded column selection."""
        language = bool(
            (self.columns < COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start).any()
        )
        return FeatureInputSettings(
            language=language, graph_feature_count=self.structural_width
        )

    @property
    def device(self) -> torch.device:
        """Classical estimators execute on the CPU."""
        return torch.device("cpu")

    @property
    def parameter_count(self) -> None:
        """Neural parameter counts do not apply to these fitted estimators."""
        return None

    @classmethod
    def load(cls, path: Path) -> ClassicalCostModel:
        """Read fitted estimators and their input layout from a saved artifact."""
        return cls.model_validate(joblib.load(path))

    def save(self, path: Path) -> None:
        """Write estimators and typed metadata using the bundle's declared field schema.

        The stored mapping contains library estimators rather than a pickled
        project class, so the file is independent of the training CLI's module name.
        """
        joblib.dump(self.model_dump(), path)

    def __call__(self, features: torch.Tensor) -> CostPredictionBatch:
        """Predict complete base-plus-graph tensor rows through the shared model interface.

        The fitted estimators run on the CPU. Input tensors are detached and moved
        there before selecting their recorded columns. Outputs are CPU tensors.
        """
        # Keep conversion to scikit-learn's array format inside the model implementation.
        selected = features.detach().cpu().numpy()[:, self.columns]
        return CostPredictionBatch(
            torch.from_numpy(self.cost_regressor.predict(selected).astype(np.float32)),
            torch.from_numpy(
                self.reachability.decision_function(selected).astype(np.float32)
            ),
        )
