"""Translate words and rules into the inputs required by a saved neural model.

Search consumes WordPairPredictor. SavedWordPredictor reads either the original
plain dense weights, a neural bundle without graph inputs, or a serving manifest
that supplies graph tables as well. Training and search share GraphFeatureIndex
for graph measurements and the same base column layout for language inputs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.features.embeddings import get_semantic_embeddings
from search_agent.search.deep_learn.features.encoding import PairInputEncoder
from search_agent.search.deep_learn.models.bundles import NeuralModel, load_model
from search_agent.search.deep_learn.serving.config import ServingManifest
from search_agent.search.deep_learn.serving.graph_lookup import GraphFeatureLookup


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
        Words missing a required language vector are omitted. Graph models use the
        explicit missing-word indicators defined by GraphFeatureIndex for unknown IDs.
        """
        ...


class SavedWordPredictor:
    """Prepare the numerical inputs required by a loaded neural model.

    Attributes:
        model: Selected neural family in evaluation mode.
        graph: Saved word-to-ID mapping and rule-specific graph measurements, or
            None for a model that uses language vectors and rules alone.
        device: Device holding the model parameters and prediction inputs.
        encoder: Torch operations that construct the common numerical input row.
        uses_embeddings: Whether the model's declared features include language inputs.
    """

    def __init__(
        self, model: NeuralModel, graph: GraphFeatureLookup | None = None
    ) -> None:
        """Bind prepared components and verify the model's input requirements.

        Args:
            model: Network whose settings declare the feature groups it consumes.
            graph: Required when the model consumes graph measurements. Its column
                count must agree with the model's settings. load additionally checks
                the saved semantic schema and verifies the lookup files.
        """
        # Reject incompatible components before a search can request predictions.
        width = len(graph.columns) if graph is not None else 0
        if width != model.settings.features.graph_feature_count:
            raise ValueError(
                "The model requires matching graph lookup tables and column names."
            )

        self.model = model.eval()
        self.graph = graph
        self.device = next(model.parameters()).device
        self.encoder = PairInputEncoder(self.uses_embeddings).to(self.device)

    @property
    def uses_embeddings(self) -> bool:
        """Read whether language vectors belong to the loaded model's feature selection."""
        return self.model.settings.features.language != "none"

    @classmethod
    def load(cls, path: Path, device: torch.device) -> SavedWordPredictor:
        """Read a neural weight file or JSON manifest and construct prepared components.

        Plain and versioned weights are read by models.bundles.load_model. A graph
        model requires a manifest containing its exact node table and reference
        arrays. Unsupported game rules are rejected by GraphFeatureLookup.
        """
        # File-format selection belongs at the loading boundary. Constructed
        # predictors hold components, without retaining alternate source forms.
        match path.suffix:
            case ".json":
                manifest = ServingManifest.model_validate_json(path.read_text())
                model = load_model(
                    manifest.model.resolve(path.parent),
                    device,
                    expected_graph_columns=manifest.inputs.graph_columns,
                )
                manifest.inputs.require_layout(
                    model.settings.features.graph_feature_count
                )
                graph = (
                    GraphFeatureLookup.load(manifest, path.parent)
                    if manifest.inputs.graph_columns
                    else None
                )
                return cls(model, graph)
            case _:
                return cls(load_model(path, device))

    async def bind_target(
        self, target: str, session: AsyncSession, constraints: EdgeConstraints
    ) -> BoundWordPredictor:
        """Prepare rule flags, graph measurements and any target vector once.

        Graph-only models perform no embedding queries. For a language model with
        no target vector, the returned callable omits every requested source word.
        """
        # Preserve the enum declaration order used when training data was written.
        rules = torch.tensor(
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
        gather_graph = (
            self.graph.bind_target(target, constraints) if self.graph else None
        )
        target_rows = (
            await get_semantic_embeddings(session, [target])
            if self.uses_embeddings
            else []
        )
        target_vector = target_rows[0][1] if target_rows else None

        async def predict(words: Collection[str]) -> dict[str, WordPrediction]:
            """Predict a source batch while reusing the target and rules prepared above."""
            # Missing required language inputs produce the documented absent result.
            if not words or (self.uses_embeddings and target_vector is None):
                return {}
            selected = list(dict.fromkeys(words))
            if self.uses_embeddings:
                rows = await get_semantic_embeddings(session, selected)
                if not rows:
                    return {}
                selected = [word for word, _ in rows]
                source = torch.as_tensor(
                    np.stack([vector for _, vector in rows]), device=self.device
                )
                target_tensor = torch.as_tensor(
                    target_vector, device=self.device
                ).expand_as(source)
            else:
                source = torch.empty((len(selected), 0), device=self.device)
                target_tensor = source

            # Gather static measurements using word IDs. No graph traversal or
            # database query is needed to prepare graph-only model inputs.
            graph = torch.empty((len(selected), 0), device=self.device)
            if gather_graph is not None:
                graph = torch.as_tensor(gather_graph(selected), device=self.device)

            # Keep numerical feature construction with the Torch prediction step.
            with torch.inference_mode():
                features = self.encoder(
                    source, target_tensor, rules.expand(len(selected), -1), graph
                )
                output = self.model(features)
                distances = output.cost.cpu().tolist()
                probabilities = output.reachable_logit.sigmoid().cpu().tolist()
            return {
                word: WordPrediction(distance, probability)
                for word, distance, probability in zip(
                    selected, distances, probabilities
                )
            }

        return predict
