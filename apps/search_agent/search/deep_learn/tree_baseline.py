"""Fit boosted-tree controls on network measurements, game rules and scalar similarity.

Trees receive cosine similarity, Euclidean distance and dot product, but not the
384 values of each word vector or their elementwise interactions. This is a
deliberate tabular baseline, not an input-matched neural architecture comparison.
Only training rows fit trees. Explicit grouped validation rows control stopping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from search_agent.search.deep_learn.cost_model import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    CostPrediction,
)
from search_agent.search.deep_learn.training import (
    CostDataModule,
    CostMetrics,
    DataSettings,
    metrics_json,
    sha256_file,
)


class TreeSettings(BaseSettings):
    """Define one tree control using the same files and partitions as neural trials.

    Attributes:
        data: Locations of the labeled examples, the separate file of graph
            measurements for those examples, and the source/target word IDs.
            See training.DataSettings for how these files are checked and split.
        output_dir: Fresh directory for fitted estimators, recipe and validation metrics.
        leaves: Maximum number of leaves in each tree. A leaf gives the prediction
            for examples that follow one sequence of decisions through the tree.
            More leaves allow the tree to distinguish more combinations of inputs.
        iterations: Maximum boosting rounds, with validation-based early stopping.
        seed: Random seed supplied to both estimators.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    data: DataSettings
    output_dir: Path
    leaves: PositiveInt = 31
    iterations: PositiveInt = 250
    seed: int = 42


@dataclass
class TreeBundle:
    """Keep the fitted predictors and their selected input columns together.

    Attributes:
        distance: Regressor trained on reachable rows, in directed move units.
        reachability: Classifier trained on all training rows. It never prunes search.
        columns: Original base/structure column indices accepted by predict.
        structural_width: Number of additional graph columns expected after base inputs.
    """

    distance: HistGradientBoostingRegressor
    reachability: HistGradientBoostingClassifier
    columns: np.ndarray
    structural_width: int

    @classmethod
    def load(cls, path: Path) -> "TreeBundle":
        """Read the explicit artifact format, including trees written by a CLI process."""
        artifact = joblib.load(path)
        if artifact["format_version"] != 1:
            raise ValueError("Unsupported tree artifact format.")
        return cls(
            artifact["distance"],
            artifact["reachability"],
            artifact["columns"],
            artifact["structural_width"],
        )

    def predict(self, features: np.ndarray) -> CostPrediction:
        """Return distance estimates and binary logits for complete base/structure rows."""
        selected = features[:, self.columns]
        return CostPrediction(
            torch.from_numpy(self.distance.predict(selected).astype(np.float32)),
            torch.from_numpy(
                self.reachability.decision_function(selected).astype(np.float32)
            ),
        )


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
        COST_FEATURE_SLICES["cosine_similarity"].start, features.shape[1]
    )
    selected = features[:, columns]
    train, validation, _ = (indices.numpy() for indices in data.indices)
    reachable_train, reachable_validation = (
        train[labels[train] >= 0],
        validation[labels[validation] >= 0],
    )

    # Explicit goal-held-out validation prevents internal random stopping splits from leaking targets.
    distance = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=settings.iterations,
        max_leaf_nodes=settings.leaves,
        random_state=settings.seed,
    )
    distance.fit(
        selected[reachable_train],
        labels[reachable_train],
        X_val=selected[reachable_validation],
        y_val=labels[reachable_validation],
    )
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
        distance, classifier, columns, features.shape[1] - COST_FEATURE_COUNT
    )

    # Record the same partition IDs and comparable metrics as the neural queue.
    metrics = CostMetrics()
    metrics.update(
        bundle.predict(features[validation]), torch.from_numpy(labels[validation])
    )
    values = {f"val/{name}": float(value) for name, value in metrics.compute().items()}
    settings.output_dir.mkdir(parents=True)
    # Store imported estimator classes, avoiding a reference to the CLI's __main__ module.
    joblib.dump(
        {
            "format_version": 1,
            "distance": distance,
            "reachability": classifier,
            "columns": columns,
            "structural_width": bundle.structural_width,
        },
        settings.output_dir / "trees.joblib",
    )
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
                "regression_rounds": distance.n_iter_,
                "classification_rounds": classifier.n_iter_,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    fit_trees(CliApp.run(TreeSettings))
