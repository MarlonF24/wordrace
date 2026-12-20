"""Turn word pairs and game rules into distance and reachability predictions."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
import polars as pl
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import EMBEDDING_DIMENSION, SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints, SearchPolicies
from search_agent.search.deep_learn.features.embeddings import get_semantic_embeddings
from search_agent.search.deep_learn.features.encoding import PairInputEncoder
from search_agent.search.deep_learn.features.lookup import (
    GraphFeatureLookup,
)
from search_agent.search.deep_learn.models.bundles import load_inference
from search_agent.search.deep_learn.models.outputs import InferenceModel
from search_agent.search.deep_learn.serving.config import ServingManifest

PREDICTION_BATCH_SIZE = 512


class WordPrediction(NamedTuple):
    """Describe one ordered word pair.

    Attributes:
        distance: Estimated remaining number of directed moves, before clipping.
        reachable_probability: Estimated probability in [0, 1] that a route exists.
    """

    distance: float
    reachable_probability: float


type BoundWordPredictor = Callable[
    [Collection[str]], Awaitable[dict[str, WordPrediction]]
]


class WordPairPredictor(Protocol):
    """Prepare one target and rules, then predict batches of source words."""

    async def bind_target(
        self, target: str, session: AsyncSession, constraints: EdgeConstraints
    ) -> BoundWordPredictor:
        """Return a predictor for these rules and target, using the open DB session.

        The returned callable maps source words to distance and reachability.
        Missing language vectors are represented by zero vectors. Graph inputs mark
        words absent from the exported dictionary through the missing-word values
        defined by `GraphFeatureIndex.pairs`.
        """
        ...


class SavedWordPredictor:
    """Predict arbitrary valid rule masks with one loaded neural model.

    Attributes:
        model: Model trained with the same shared graph semantics as features.
        word_ids: Stable exported vertex ID for each dictionary word.
        features: Shared graph measurements, or None for models using rules and
            optional language vectors without graph measurements.
        encoder: Torch implementation of the common language/rule input layout.
        device: Device holding the trained parameters and prediction tensors.
    """

    def __init__(
        self,
        model: InferenceModel,
        word_ids: dict[str, int],
        features: GraphFeatureLookup | None,
        policies: SearchPolicies,
    ) -> None:
        """Check input width and bind prepared model/feature objects without file lookup."""
        # Reject a model/table mismatch before a request can reach the network.
        width = len(features.schema()) if features else 0
        if width != model.features.graph_feature_count:
            raise ValueError("Graph feature columns do not match the model.")
        # Keep model and feature encoding on the same inference device.
        self.model = model
        self.policies = policies
        self.word_ids = word_ids
        self.features = features
        self.device = model.device
        self.encoder = PairInputEncoder(model.features.language != "none").to(
            self.device
        )

    @classmethod
    def load(cls, path: Path, device: torch.device) -> SavedWordPredictor:
        """Validate complete assets and input meaning before accepting any requests."""
        # A plain language-only weight file requires no graph assets.
        if path.suffix != ".json":
            model = load_inference(path, device)
            if model.features.graph_feature_count:
                raise ValueError("A graph model requires its serving manifest.")
            return cls(model, {}, None, SearchPolicies())

        # A manifest supplies and verifies every graph asset required by its model.
        manifest = ServingManifest.model_validate_json(path.read_text())
        # Word IDs must select the same rows in every packaged table.
        nodes = pl.read_parquet(manifest.nodes.resolve(path.parent)).sort("node_id")
        if not np.array_equal(
            nodes["node_id"].to_numpy(), np.arange(len(nodes))
        ) or nodes["word"].n_unique() != len(nodes):
            raise ValueError("Graph nodes require unique words and contiguous IDs.")
        # Verify file contents before loading any numerical graph measurements.
        for table in manifest.tables:
            table.resolve(path.parent)
        features = (
            GraphFeatureLookup.load(path.parent / "tables", manifest.features)
            if manifest.features
            else None
        )
        columns = features.schema() if features else ()
        model = load_inference(
            manifest.model.resolve(path.parent), device, expected_graph_columns=columns
        )
        return cls(
            model,
            dict(zip(nodes["word"].to_list(), nodes["node_id"].to_list())),
            features,
            manifest.search,
        )

    async def bind_target(
        self, target: str, session: AsyncSession, constraints: EdgeConstraints
    ) -> BoundWordPredictor:
        """Prepare one target and masks, accepting arbitrary field/POS combinations.

        Missing language vectors become zero vectors, matching dataset preparation.
        Graph-only models perform no embedding queries. No configuration catalogue
        or configuration-specific graph construction is used.
        """
        # Fetch the fixed target once. Graph-only models need no embedding query.
        use_language = self.model.features.language != "none"
        target_rows = (
            await get_semantic_embeddings(session, [target]) if use_language else []
        )
        target_vector = (
            target_rows[0][1]
            if target_rows
            else np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
        )
        target_id = self.word_ids.get(target, -1)
        # Preserve the rule-column order defined by features.language.
        gather_graph = (
            self.features.bind_target(target_id, constraints) if self.features else None
        )
        flags = torch.tensor(
            [
                [
                    float(constraints.lemmatized),
                    *(
                        float(field in constraints.available_lexical_fields)
                        for field in SelectableLexicalKey
                    ),
                    *(float(pos in constraints.available_pos) for pos in WinkPosTag),
                ]
            ],
            device=self.device,
        )

        async def predict(words: Collection[str]) -> dict[str, WordPrediction]:
            """Predict one batch with the same feature computation used during training."""
            if not words:
                return {}
            # Score each distinct word once and bound temporary tensor memory.
            unique_words = list(dict.fromkeys(words))
            predictions: dict[str, WordPrediction] = {}
            for offset in range(0, len(unique_words), PREDICTION_BATCH_SIZE):
                selected = unique_words[offset : offset + PREDICTION_BATCH_SIZE]
                # Gather optional language vectors and replace absent values consistently.
                source = torch.empty((len(selected), 0), device=self.device)
                target_tensor = source
                if use_language:
                    vectors = dict(await get_semantic_embeddings(session, selected))
                    values = np.stack(
                        [
                            vectors.get(
                                word, np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
                            )
                            for word in selected
                        ]
                    )
                    source = torch.as_tensor(
                        np.nan_to_num(values, nan=0, posinf=0, neginf=0),
                        device=self.device,
                    )
                    target_tensor = torch.as_tensor(
                        np.nan_to_num(target_vector, nan=0, posinf=0, neginf=0),
                        device=self.device,
                    ).expand_as(source)
                # Gather static background values and exact counts under these rules.
                graph = torch.empty((len(selected), 0), device=self.device)
                if gather_graph is not None:
                    pairs = np.array(
                        [(self.word_ids.get(word, -1), target_id) for word in selected],
                        dtype=np.int64,
                    )
                    graph = torch.as_tensor(
                        gather_graph(pairs[:, 0]), device=self.device
                    )
                # Share numerical feature construction with training and disable gradients.
                with torch.inference_mode():
                    result = self.model.predict(
                        self.encoder(
                            source,
                            target_tensor,
                            flags.expand(len(selected), -1),
                            graph,
                        )
                    )
                    distances = result.cost.cpu().tolist()
                    probabilities = result.reachable_logit.sigmoid().cpu().tolist()
                # Associate each output with its requested word, independent of DB order.
                predictions.update(
                    {
                        word: WordPrediction(distance, probability)
                        for word, distance, probability in zip(
                            selected, distances, probabilities
                        )
                    }
                )
            return predictions

        return predict
