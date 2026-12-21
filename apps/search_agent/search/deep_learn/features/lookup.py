"""Assemble word-pair inputs from explicit language and graph providers.

Language implementations live in features.language. Numerical graph tables and
providers live in features.graph. This module owns their alignment by word and
combination with rule flags through PairFeatureAssembler, independent of model family.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection

import numpy as np
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.contracts import EdgeConstraints, LookupWord
from search_agent.search.deep_learn.features.assembly import PairFeatureAssembler
from search_agent.search.deep_learn.features.graph.lookup import GraphFeatures
from search_agent.search.deep_learn.features.language.lookup import WordEmbeddingLookup
from search_agent.search.deep_learn.features.rules import encode_rule_flags
from search_agent.search.deep_learn.features.schema import COST_FEATURE_COUNT

type TargetBoundFeatureLookup = Callable[
    [Collection[LookupWord]], Awaitable[torch.Tensor]
]


class PairFeatureLookup:
    """Gather aligned features without loading a model or constructing providers.

    Attributes:
        word_ids: Exported vertex ID for each normalized dictionary word. Missing
            words use ID -1, which graph providers represent with missing-word values.
        embeddings: Injected language-vector provider. A zero width disables language.
        graph: Injected provider of ordered graph measurements. EmptyGraphFeatures
            supplies zero columns when graph measurements are disabled.
        assembler: Numerical transformation from raw vectors, rules and graph values
            to the common model input layout. Its language choice must match embeddings.
        device: Device on which assembled float32 input tensors are returned.
    """

    def __init__(
        self,
        word_ids: dict[str, int],
        embeddings: WordEmbeddingLookup,
        graph: GraphFeatures,
        assembler: PairFeatureAssembler,
        device: torch.device,
    ) -> None:
        """Bind prepared providers and reject an embedding width the assembler cannot use."""
        # Both endpoints must have the width expected by the common numerical layout.
        expected_width = EMBEDDING_DIMENSION if assembler.uses_embeddings else 0
        if embeddings.width != expected_width:
            raise ValueError(
                "Embedding provider width differs from the input assembler."
            )

        self.word_ids = word_ids
        self.embeddings = embeddings
        self.graph = graph
        self.assembler = assembler
        self.device = device

    async def bind_target(
        self, target: LookupWord, session: AsyncSession, constraints: EdgeConstraints
    ) -> TargetBoundFeatureLookup:
        """Prepare one target and return a lookup for batches of normalized source words.

        The returned callable retains the supplied session, target vector, rule flags
        and graph provider's request-local caches. Use it while that session is open.
        Its output rows preserve input order, including repeated or unknown words.
        """
        # Fetch fixed-target inputs once and reuse them throughout one search request.
        target_vector = await self.embeddings.fetch([target], session)
        gather_graph = self.graph.bind_target(
            self.word_ids.get(target, -1), constraints
        )
        flags = torch.as_tensor(
            encode_rule_flags(constraints), device=self.device
        ).unsqueeze(0)
        target_tensor = torch.as_tensor(target_vector, device=self.device)

        async def gather(words: Collection[LookupWord]) -> torch.Tensor:
            """Align provider rows and encode them on the configured model device."""
            if not words:
                return torch.empty(
                    (0, COST_FEATURE_COUNT + len(self.graph.schema())),
                    device=self.device,
                    dtype=torch.float32,
                )

            # Use one ordering for embedding rows, vertex IDs and the returned tensor.
            ordered_words = tuple(words)
            source = torch.as_tensor(
                await self.embeddings.fetch(ordered_words, session), device=self.device
            )
            vertices = np.array(
                [self.word_ids.get(word, -1) for word in ordered_words], dtype=np.int64
            )
            graph = torch.as_tensor(gather_graph(vertices), device=self.device)

            # Share the same tensor operations with offline evaluation and model export.
            return self.assembler(
                source,
                target_tensor.expand_as(source),
                flags.expand(len(ordered_words), -1),
                graph,
            )

        return gather
