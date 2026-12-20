"""Encode numerical word inputs with Torch operations that can travel with a model.

Word lookup and loading saved graph measurements happen outside this module.
Differences, products and similarities are ordinary tensor operations, so an
exported neural model can include them instead of reimplementing them in a server.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from search_agent.search.deep_learn.features.language import (
    COST_FEATURE_COSINE_EPSILON,
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.deep_learn.models.bundles import NeuralModel
from search_agent.search.deep_learn.models.outputs import CostPrediction


class PairInputEncoder(nn.Module):
    """Construct the input row expected by an existing trained model.

    Attributes:
        uses_embeddings: Whether the model consumes any language inputs. False
            fills their unused columns with zero and performs no vector comparisons.
    """

    def __init__(self, uses_embeddings: bool) -> None:
        """Choose whether language comparisons are required by the consuming model."""
        super().__init__()
        self.uses_embeddings = uses_embeddings

    def forward(
        self, source: Tensor, target: Tensor, rules: Tensor, graph: Tensor
    ) -> Tensor:
        """Encode aligned numerical inputs for a batch of ordered word pairs.

        Args:
            source: Source embeddings shaped (rows, embedding dimensions), or an
                empty (rows, 0) tensor when embeddings are unused.
            target: Matching target embeddings, with the same shape as source.
            rules: Base-form flag followed by lexical-field and POS masks in the
                enum order used by features.language. One rule row per word pair.
            graph: Ordered graph measurements shaped (rows, graph_feature_count).
                A model without graph inputs receives an empty (rows, 0) tensor.

        Returns:
            Base input columns followed by graph columns, all on the inputs' device.
        """
        # Preserve the stored input layout while avoiding unused language work entirely.
        if not self.uses_embeddings:
            unused = rules.new_zeros(
                (len(rules), COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED].start)
            )
            return torch.cat((unused, rules, graph), dim=1)

        # Keep each comparison as a tensor operation so export can include its computation.
        difference = target - source
        product = source * target
        dot = product.sum(dim=1, keepdim=True)
        norm_product = (
            source.square().sum(dim=1, keepdim=True).sqrt()
            * target.square().sum(dim=1, keepdim=True).sqrt()
        )
        cosine = dot / (norm_product + COST_FEATURE_COSINE_EPSILON)
        euclidean = difference.square().sum(dim=1, keepdim=True).sqrt()
        return torch.cat(
            (source, target, difference, product, cosine, euclidean, dot, rules, graph),
            dim=1,
        )


class EncodedNeuralModel(nn.Module):
    """Combine numerical feature encoding with the trained neural network.

    Attributes:
        encoder: Computes language comparisons, or skips them for graph-only models.
        network: Trained family producing distance and reachability outputs.
    """

    def __init__(self, network: NeuralModel) -> None:
        """Bind encoding to the feature requirements recorded by the trained network."""
        super().__init__()
        self.encoder = PairInputEncoder(network.settings.features.language != "none")
        self.network = network

    def forward(
        self, source: Tensor, target: Tensor, rules: Tensor, graph: Tensor
    ) -> CostPrediction:
        """Predict aligned word pairs after encoding their raw numerical inputs."""
        return self.network(self.encoder(source, target, rules, graph))
