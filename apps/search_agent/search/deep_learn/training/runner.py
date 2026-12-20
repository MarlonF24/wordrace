"""Generate data, fit a configured model, or evaluate an existing checkpoint.

This module coordinates validated settings, loaders and the Lightning task.
It also provides the command-line entry point for one experiment."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from pydantic_settings import CliApp

from search_agent.search.deep_learn.artifacts import metrics_json, sha256_file
from search_agent.search.deep_learn.data.loaders import CostDataModule
from search_agent.search.deep_learn.data.sampled_pairs import MapCostDataset
from search_agent.search.deep_learn.features.language import COST_FEATURE_COUNT
from search_agent.search.deep_learn.models.bundles import export_model
from search_agent.search.deep_learn.training.config import (
    ExperimentIdentity,
    ExperimentSettings,
)
from search_agent.search.deep_learn.training.metrics import VALIDATION_COST_MAE
from search_agent.search.deep_learn.training.objectives import distance_weights
from search_agent.search.deep_learn.training.task import CostTask


def run(settings: ExperimentSettings) -> list[Mapping[str, float]]:
    """Generate examples, fit a model, or evaluate a complete checkpoint.

    Args:
        settings: Complete operation description from `ExperimentSettings`.

    Returns:
        An empty list for generation, otherwise Lightning's list of named metrics.
        Training returns validation metrics unless `test_after_fit` is enabled.
        Explicit "validate"/"evaluate" modes return validation/test metrics.

    Side effects:
        Generation queries PostgreSQL and writes a dataset plus a JSON recipe.
        Training writes configuration, partition indices, Lightning checkpoints,
        metrics, and `candidate_model.pt` from the best validation checkpoint.
        Explicit evaluation loads a checkpoint and writes Lightning's usual logs.
        No operation promotes weights to the model used by the HTTP service.

    Raises:
        FileExistsError: Generation would overwrite a dataset, or fresh training
            would reuse an output directory without a checkpoint.
        ValueError: Dataset, feature schema, split, or checkpoint checks fail.
    """
    # Seed model/training randomness. Dataset partition randomness has its own setting.
    seed_everything(settings.training.seed, workers=True)
    # Category supervision and model outputs must describe the same training task.
    if bool(settings.model.distance_categories) != bool(
        settings.objective.distance_classification_weight
    ):
        raise ValueError(
            "Distance categories and their classification objective must be enabled together."
        )
    if settings.mode == "generate":
        if settings.data.path.exists():
            raise FileExistsError(settings.data.path)
        MapCostDataset.generate(
            n_examples=settings.generation.examples,
            path=settings.data.path,
            rng_seed=settings.training.seed,
            **settings.generation.model_dump(exclude={"examples"}),
        )
        settings.data.path.with_suffix(".json").write_text(
            settings.model_dump_json(indent=2)
        )
        return []

    # Protect earlier experiment outputs unless the caller explicitly resumes a
    # checkpoint.
    if (
        settings.mode == "train"
        and settings.output_dir.exists()
        and settings.checkpoint is None
    ):
        raise FileExistsError(
            f"Use a new output directory or --checkpoint: {settings.output_dir}"
        )

    # Content hashes and settings identify the exact data and evaluation partition.
    data = CostDataModule(settings.data, ranking=settings.objective.ranking_weight > 0)
    data.setup()
    identity = ExperimentIdentity(
        dataset_sha256=sha256_file(settings.data.path),
        data=settings.data,
        structural_sha256=sha256_file(settings.data.structural_path)
        if settings.data.structural_path
        else None,
        structural_schema=data.structural_schema,
        feature_count=COST_FEATURE_COUNT + len(data.structural_schema),
        examples_sha256=sha256_file(settings.data.examples_path)
        if settings.data.examples_path
        else None,
    )
    # Require the architecture's appended input width to match the verified graph
    # schema.
    if settings.model.features.graph_feature_count != len(data.structural_schema):
        raise ValueError("Model structural width does not match the sidecar schema.")
    # Fit optional distance weights using training labels only, then construct the task.
    task = CostTask(
        settings.training,
        identity,
        settings.model,
        settings.objective,
        distance_weights(data.training_labels(), settings.objective),
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    # Record the recipe and original row memberships before a new fit starts.
    if settings.checkpoint is None:
        settings.output_dir.joinpath("config.json").write_text(
            settings.model_dump_json(indent=2)
        )
        torch.save(data.indices, settings.output_dir / "split_indices.pt")

    # Lightning retains optimizer, scheduler, epoch, and callback state for resuming.
    checkpoint = ModelCheckpoint(
        dirpath=settings.output_dir / "checkpoints",
        filename="best",
        monitor=VALIDATION_COST_MAE,
        mode="min",
        save_last=True,
    )
    callbacks: list[Callback] = [checkpoint]
    # Optional early stopping uses the same validation MAE as checkpoint selection.
    if settings.training.patience is not None:
        callbacks.append(
            EarlyStopping(
                monitor=VALIDATION_COST_MAE,
                mode="min",
                patience=settings.training.patience,
            )
        )
    trainer = Trainer(
        accelerator=settings.training.accelerator,
        devices=1,
        precision=settings.training.precision,
        max_epochs=settings.training.epochs,
        deterministic=settings.training.deterministic,
        gradient_clip_val=settings.training.gradient_clip_val,
        callbacks=callbacks,
        logger=CSVLogger(settings.output_dir, name="metrics"),
        log_every_n_steps=50,
        enable_progress_bar=False,
    )
    # Explicit evaluation loads a checkpoint without entering the weight-update loop.
    if settings.mode == "validate":
        return trainer.validate(task, datamodule=data, ckpt_path=settings.checkpoint)
    if settings.mode == "evaluate":
        return trainer.test(task, datamodule=data, ckpt_path=settings.checkpoint)
    # Train, then reload the best validation checkpoint before reporting or exporting.
    trainer.fit(task, datamodule=data, ckpt_path=settings.checkpoint)
    validation_results = trainer.validate(task, datamodule=data, ckpt_path="best")
    results = (
        trainer.test(task, datamodule=data, ckpt_path="best")
        if settings.test_after_fit
        else validation_results
    )

    # Export architecture settings and tensors so inference never needs Lightning.
    export_model(
        task.model,
        settings.output_dir / "candidate_model.pt",
        graph_columns=data.structural_schema,
    )
    settings.output_dir.joinpath("identity.json").write_text(
        identity.model_dump_json(indent=2)
    )
    settings.output_dir.joinpath(
        "test_metrics.json" if settings.test_after_fit else "validation_metrics.json"
    ).write_text(metrics_json(results))
    return results


if __name__ == "__main__":
    # Pydantic validates command-line values before any dataset or model is opened.
    run(CliApp.run(ExperimentSettings))
