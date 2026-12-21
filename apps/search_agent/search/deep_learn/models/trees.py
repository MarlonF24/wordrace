"""Load fitted boosted-tree estimators and predict with their recorded input columns."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge

from search_agent.search.deep_learn.features.schema import (
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.deep_learn.models.config import FeatureInputs
from search_agent.search.deep_learn.models.outputs import CostPredictionBatch


class TreeBundle(BaseModel):
    """Keep the fitted predictors and their selected input columns together.

    Attributes:
        format_version: Version of the saved estimator fields.
        cost_regressor: Estimator of the minimum route cost for reachable pairs.
        reachability: Classifier trained on all training rows. It never prunes search.
        columns: Original base/structure column indices accepted by __call__.
        structural_width: Number of additional graph columns expected after base inputs.
        graph_columns: Ordered meanings of those columns, checked before serving.
            Archived artifacts without names remain available for offline analysis.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    format_version: Literal[3] = 3
    cost_regressor: HistGradientBoostingRegressor | ExtraTreesRegressor | Ridge
    reachability: HistGradientBoostingClassifier
    columns: np.ndarray
    structural_width: int
    graph_columns: tuple[str, ...] = ()

    @property
    def features(self) -> FeatureInputs:
        """Derive required inputs from the fitted estimator's recorded column selection."""
        language = bool(
            (self.columns < COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start).any()
        )
        return FeatureInputs(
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
    def load(cls, path: Path) -> TreeBundle:
        """Read the explicit artifact format, including trees written by a CLI process."""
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
        # Keep conversion to scikit-learn's array format inside the tree implementation.
        selected = features.detach().cpu().numpy()[:, self.columns]
        return CostPredictionBatch(
            torch.from_numpy(self.cost_regressor.predict(selected).astype(np.float32)),
            torch.from_numpy(
                self.reachability.decision_function(selected).astype(np.float32)
            ),
        )
