"""Predict whether a word can reach a target and how many moves it might take.

Load the model and its files once at startup. For each search, bind_target
prepares the target word and rules. The search can then send successive
groups of candidate words without preparing the target again.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import torch
from search_agent.search.contracts import LinkLookupConstraints
from search_agent.search.graph.adjacency import TaggedAdjacencyLayout
from search_agent.search.graph.artifacts import GRAPH_TAGGED_DIRECTORY, GraphIdentity
from sqlalchemy.ext.asyncio import AsyncSession

from ..contracts import CostPrediction, CostPredictor, TargetBoundCostPredictor
from ..features.assembly import (
    PairFeatureAssembler,
)
from ..features.graph.lookup import (
    EmptyGraphFeatures,
    GraphFeatureLookup,
)
from ..features.language.lookup import (
    DatabaseEmbeddingLookup,
)
from ..features.pair_lookup import (
    PairFeatureLookup,
)
from ..models.bundles import (
    load_inference,
)
from ..models.common import (
    CostModel,
)
from ..models.outputs import (
    INFERENCE_BATCH_SIZE,
)
from .config import (
    TABLES_DIRECTORY,
    ServingManifest,
)


class LearnedCostPredictor(CostPredictor):
    """Use one trained model for all rule combinations accepted by the game."""

    def __init__(
        self,
        model: CostModel,
        feature_lookup: PairFeatureLookup,
    ) -> None:
        """Check that the model and its input tables agree on columns, vectors and device."""
        # Reject a model/table mismatch before a request can reach the network.
        width = len(feature_lookup.graph.schema())
        if width != model.features.graph_feature_count:
            raise ValueError("Graph feature columns do not match the model.")
        if feature_lookup.assembler.uses_embeddings != model.features.language:
            raise ValueError("Language inputs differ from the model's requirements.")
        if feature_lookup.device != model.device:
            raise ValueError("Feature lookup and model must use the same device.")

        # Depend on two prepared services. Construction belongs to load() or the caller.
        self.model = model
        """Numerical predictor and its own input requirements."""
        self.feature_lookup = feature_lookup
        """Prepared word-pair lookup using the same column meanings and device
        as the model. Owns word IDs, providers and numerical input construction."""

    @classmethod
    def load(
        cls, manifest: ServingManifest, directory: Path, device: torch.device
    ) -> LearnedCostPredictor:
        """Load the model described by a serving manifest.

        Pass the directory containing the manifest so relative paths resolve
        to the files packaged with this model. A missing file, a changed
        file or a mismatch in word numbers prevents the model from loading.
        """
        # Word IDs must select the same rows in every packaged table.
        tables = directory / TABLES_DIRECTORY
        identity = GraphIdentity.read(directory)
        nodes = identity.verify_nodes(manifest.nodes.resolve(directory))
        if (
            manifest.features
            and TaggedAdjacencyLayout.read(tables / GRAPH_TAGGED_DIRECTORY).graph
            != identity
        ):
            raise ValueError(
                "Graph feature arrays differ from the serving graph identity."
            )

        # Verify file contents before loading any numerical graph measurements.
        for table in manifest.tables:
            table.resolve(directory)
        graph = (
            GraphFeatureLookup.load(tables, manifest.features)
            if manifest.features
            else EmptyGraphFeatures()
        )
        columns = graph.schema()
        model = load_inference(
            manifest.model.resolve(directory), device, expected_graph_columns=columns
        )

        # The same word ID must pick out the right row in every graph table.
        feature_lookup = PairFeatureLookup(
            dict(zip(nodes["word"].to_list(), nodes["node_id"].to_list(), strict=True)),
            DatabaseEmbeddingLookup(model.features.language),
            graph,
            PairFeatureAssembler(model.features.language),
            model.device,
        )
        return cls(model, feature_lookup)

    async def bind_target(
        self, target: str, session: AsyncSession, constraints: LinkLookupConstraints
    ) -> TargetBoundCostPredictor:
        """Prepare one target and masks, accepting arbitrary field/POS combinations.

        Missing language vectors become zero vectors, matching dataset preparation.
        Graph-only models perform no embedding queries. No configuration catalogue
        or configuration-specific graph construction is used.
        """
        # Delegate provider alignment and fixed-target caching to the feature service.
        gather_features = await self.feature_lookup.bind_target(
            target, session, constraints
        )

        async def predict(words: Collection[str]) -> dict[str, CostPrediction]:
            """Predict one batch with the same feature computation used during training."""
            if not words:
                return {}

            # Score each distinct word once and bound temporary tensor memory.
            unique_words = list(dict.fromkeys(words))
            predictions: dict[str, CostPrediction] = {}

            for offset in range(0, len(unique_words), INFERENCE_BATCH_SIZE):
                selected = unique_words[offset : offset + INFERENCE_BATCH_SIZE]

                # Feature construction and numerical prediction have separate, explicit interfaces.
                features = await gather_features(selected)

                with torch.inference_mode():
                    result = self.model(features)
                    costs = result.cost.cpu().tolist()
                    probabilities = result.reachable_logit.sigmoid().cpu().tolist()

                # Associate each output with its requested word, independent of DB order.
                predictions.update(
                    {
                        word: CostPrediction(cost, probability)
                        for word, cost, probability in zip(
                            selected, costs, probabilities, strict=True
                        )
                    }
                )
            return predictions

        return predict
