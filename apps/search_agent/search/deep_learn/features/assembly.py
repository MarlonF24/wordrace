"""Assemble numerical word inputs with operations that can travel with a model.

Word lookup and loading saved graph measurements happen outside this module.
Differences and similarities are ordinary tensor operations, so an
exported neural model can include them instead of reimplementing them in a server.
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
)
from search_agent.search.deep_learn.features.language.vectors import (
    COSINE_NORM_EPSILON,
    write_pair_interactions,
)
from search_agent.search.deep_learn.features.schema import (
    COST_FEATURE_COUNT,
    COST_FEATURE_SLICES,
    CostFeatureBatch,
    FeatureGroup,
)


class PairFeatureAssembler(nn.Module):
    """Convert aligned embeddings, rule flags and graph values into model input rows.

    Attributes:
        uses_embeddings: Include language vectors and comparisons when true.
            Otherwise fill their unused columns with zeros to preserve the saved layout.

    This module has no learned parameters. It calculates vector differences and
    similarities and stacks them with rule flags and graph measurements. Learned
    projections and transformer layers belong to the numerical model that consumes
    these rows.
    """

    def __init__(self, uses_embeddings: bool) -> None:
        """Construct the input row expected by an existing trained model.

        Args:
            uses_embeddings: Whether the model consumes any language inputs. False
                fills their unused columns with zero and performs no vector comparisons.
        """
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
                enum order used by features.rules. One rule row per word pair.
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
        dot = (source * target).sum(dim=1, keepdim=True)
        norm_product = torch.linalg.vector_norm(
            source, dim=1, keepdim=True
        ) * torch.linalg.vector_norm(target, dim=1, keepdim=True)
        cosine = dot / (norm_product + COSINE_NORM_EPSILON)
        euclidean = torch.linalg.vector_norm(difference, dim=1, keepdim=True)
        return torch.cat(
            (source, target, difference, cosine, euclidean, dot, rules, graph),
            dim=1,
        )


def build_cost_features(
    current_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"],
    target_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"],
    lemmatized: bool,
    lexical_field_mask: Float[np.ndarray, f"{NUM_SELECTABLE_LEXICAL_KEYS}"],
    pos_mask: Float[np.ndarray, f"{NUM_WINK_POS_TAGS}"],
) -> CostFeatureBatch:
    """Build model inputs from endpoint embeddings and graph settings.

    Args:
        current_embedding: Current-word embedding for each candidate row.
        target_embedding: Target-word embedding aligned with each candidate.
        lemmatized: Whether the graph uses lemmatized link targets.
        lexical_field_mask: Enabled lexical fields in enum declaration order.
        pos_mask: Enabled POS tags in enum declaration order.

    Returns:
        Float tensor using the feature layout shared by training and inference.
    """
    current = np.asarray(current_embedding, dtype=np.float32)
    target = np.asarray(target_embedding, dtype=np.float32)
    features = np.empty((current.shape[0], COST_FEATURE_COUNT), dtype=np.float32)
    # Fill named groups so generation, inference, and analysis share the layout.
    features[:, COST_FEATURE_SLICES[FeatureGroup.CURRENT_EMBEDDING]] = current
    features[:, COST_FEATURE_SLICES[FeatureGroup.TARGET_EMBEDDING]] = target
    write_pair_interactions(features, current, target)
    features[:, COST_FEATURE_SLICES[FeatureGroup.LEMMATIZED]] = float(lemmatized)
    features[:, COST_FEATURE_SLICES[FeatureGroup.LEXICAL_FIELD_MASK]] = (
        lexical_field_mask
    )
    features[:, COST_FEATURE_SLICES[FeatureGroup.POS_MASK]] = pos_mask
    return torch.from_numpy(features)
