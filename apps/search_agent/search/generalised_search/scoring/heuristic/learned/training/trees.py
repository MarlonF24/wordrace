"""Fit boosted-tree cost/reachability estimators using fixed data partitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    metrics_json,
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.loaders import (
    CostDataModule,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    FeatureGroup,
    InputSchema,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.trees import (
    TreeBundle,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.config import (
    DataSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.training.metrics import (
    CostMetrics,
)
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge


class TreeSettings(BaseSettings):
    """Define one tree control using the same files and partitions as neural trials.

    Attributes:
        data: Locations of the labeled examples, the separate file of graph
            measurements for those examples, and the source/target word IDs.
            See training.config.DataSettings for how these files are checked and split.
        output_dir: Fresh directory for fitted estimators, recipe and validation metrics.
        leaves: Maximum number of leaves in each tree. A leaf gives the prediction
            for examples that follow one sequence of decisions through the tree.
            More leaves allow the tree to distinguish more combinations of inputs.
        iterations: Maximum boosting rounds, with validation-based early stopping.
        seed: Random seed supplied to both estimators.
        family: Cost regressor. All families use the same reachability classifier.
        loss: Cost objective used by boosting.
        language: Include the three scalar language similarities alongside rules/graph.
        ridge_alpha: Strength of L2 regularization for the ridge comparison.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    data: DataSettings
    output_dir: Path
    leaves: PositiveInt = 31
    iterations: PositiveInt = 250
    seed: int = 42
    family: Literal["boosting", "extra_trees", "ridge"] = "boosting"
    loss: Literal["absolute_error", "squared_error"] = "squared_error"
    language: bool = False
    ridge_alpha: float = 10


def fit_trees(settings: TreeSettings) -> None:
    """Fit paired estimators, then save grouped validation results without reading test rows."""
    if settings.output_dir.exists():
        raise FileExistsError(settings.output_dir)
    data = CostDataModule(settings.data)
    data.setup()
    if data.dataset is None or data.indices is None:
        raise RuntimeError("The data module did not create its partitions.")
    features, labels = (tensor.numpy() for tensor in data.dataset.tensors)
    columns = np.arange(
        (
            COST_FEATURE_SLICES[FeatureGroup.COSINE_SIMILARITY].start
            if settings.language
            else COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start
        ),
        features.shape[1],
    )
    selected = features[:, columns]
    train, validation, _ = (indices.numpy() for indices in data.indices)
    reachable_train, reachable_validation = (
        train[labels[train] >= 0],
        validation[labels[validation] >= 0],
    )

    # Explicit goal-held-out validation prevents internal random stopping splits from leaking targets.
    match settings.family:
        case "boosting":
            cost_regressor = HistGradientBoostingRegressor(
                loss=settings.loss,
                max_iter=settings.iterations,
                max_leaf_nodes=settings.leaves,
                random_state=settings.seed,
            )
            cost_regressor.fit(
                selected[reachable_train],
                labels[reachable_train],
                X_val=selected[reachable_validation],
                y_val=labels[reachable_validation],
            )
        case "extra_trees":
            cost_regressor = ExtraTreesRegressor(
                n_estimators=64,
                max_depth=16,
                min_samples_leaf=16,
                max_features=0.7,
                n_jobs=1,
                random_state=settings.seed,
            )
            cost_regressor.fit(selected[reachable_train], labels[reachable_train])
        case "ridge":
            cost_regressor = Ridge(alpha=settings.ridge_alpha)
            cost_regressor.fit(selected[reachable_train], labels[reachable_train])
    classifier = HistGradientBoostingClassifier(
        max_iter=settings.iterations,
        max_leaf_nodes=settings.leaves,
        random_state=settings.seed,
    )
    classifier.fit(
        selected[train],
        labels[train] >= 0,
        X_val=selected[validation],
        y_val=labels[validation] >= 0,
    )
    bundle = TreeBundle(
        cost_regressor=cost_regressor,
        reachability=classifier,
        columns=columns,
        structural_width=features.shape[1] - COST_FEATURE_COUNT,
        input_schema=InputSchema(graph_columns=data.structural_schema),
    )

    # Record the same partition IDs and comparable metrics as the neural queue.
    metrics = CostMetrics()
    metrics.update(
        bundle(torch.from_numpy(features[validation])),
        torch.from_numpy(labels[validation]),
    )
    values = {f"val/{name}": float(value) for name, value in metrics.compute().items()}
    settings.output_dir.mkdir(parents=True)
    # Store imported estimator classes, avoiding a reference to the CLI's __main__ module.
    bundle.save(settings.output_dir / "trees.joblib")
    torch.save(data.indices, settings.output_dir / "split_indices.pt")
    (settings.output_dir / "config.json").write_text(settings.model_dump_json(indent=2))
    (settings.output_dir / "validation_metrics.json").write_text(metrics_json([values]))
    (settings.output_dir / "identity.json").write_text(
        json.dumps(
            {
                "dataset_sha256": sha256_file(settings.data.path),
                "examples_sha256": sha256_file(settings.data.examples_path)
                if settings.data.examples_path
                else None,
                "structural_sha256": sha256_file(settings.data.structural_path)
                if settings.data.structural_path
                else None,
                "structural_schema": data.structural_schema,
                "regression_rounds": getattr(cost_regressor, "n_iter_", None),
                "classification_rounds": classifier.n_iter_,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    fit_trees(CliApp.run(TreeSettings))
