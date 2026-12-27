"""Turn word pairs and game rules into cost and reachability predictions."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import torch
from search_agent.search.contracts import LinkLookupConstraints
from search_agent.search.generalised_search.scoring.heuristic.learned.features.assembly import (
    PairFeatureAssembler,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    EmptyGraphFeatures,
    GraphFeatureLookup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.language.lookup import (
    DatabaseEmbeddingLookup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.lookup import (
    PairFeatureLookup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    load_inference,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.common import (
    CostModel,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.outputs import (
    INFERENCE_BATCH_SIZE,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
    ServingManifest,
)
from search_agent.search.graph.adjacency import TaggedAdjacencyLayout
from search_agent.search.graph.artifacts import GraphIdentity
from sqlalchemy.ext.asyncio import AsyncSession

from ..contracts import CostPrediction, CostPredictor, TargetBoundCostPredictor


class LearnedCostPredictor(CostPredictor):
    """Predict word-pair costs and reachability with one prepared model.

    Attributes:
        model: Numerical predictor and its own input requirements.
        feature_lookup: Prepared word-pair lookup using the same column meanings and device
            as the model. Owns word IDs, providers and numerical input construction.
    """

    def __init__(
        self,
        model: CostModel,
        feature_lookup: PairFeatureLookup,
        is_lower_bound_on_remaining_cost: bool = False,
    ) -> None:
        """Check input width and bind prepared model/feature objects without file lookup."""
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
        self.feature_lookup = feature_lookup
        self._is_lower_bound_on_remaining_cost = is_lower_bound_on_remaining_cost

    @property
    def is_lower_bound_on_remaining_cost(self) -> bool:
        return self._is_lower_bound_on_remaining_cost

    @classmethod
    def load(cls, path: Path, device: torch.device) -> LearnedCostPredictor:
        """Load one serving manifest and validate its assets before accepting requests."""
        # A manifest supplies and verifies every graph asset required by its model.
        manifest = ServingManifest.model_validate_json(path.read_text())

        # Word IDs must select the same rows in every packaged table.
        identity = GraphIdentity.read(path.parent)
        nodes = identity.verify_nodes(manifest.nodes.resolve(path.parent))
        if (
            manifest.features
            and TaggedAdjacencyLayout.read(path.parent / "tables/tagged").graph
            != identity
        ):
            raise ValueError(
                "Graph feature arrays differ from the serving graph identity."
            )

        # Verify file contents before loading any numerical graph measurements.
        for table in manifest.tables:
            table.resolve(path.parent)
        graph = (
            GraphFeatureLookup.load(path.parent / "tables", manifest.features)
            if manifest.features
            else EmptyGraphFeatures()
        )
        columns = graph.schema()
        model = load_inference(
            manifest.model.resolve(path.parent), device, expected_graph_columns=columns
        )

        # Assemble providers explicitly at the loading boundary, keeping runtime injection uniform.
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
