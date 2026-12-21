"""Generated and persisted datasets for cost-approximation training."""

from __future__ import annotations

import math
from itertools import chain
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
import torch as t
from jaxtyping import Float
from tqdm.auto import tqdm

from search_agent.db import EMBEDDING_DIMENSION
from search_agent.search.contracts import EdgeConstraints
from search_agent.search.deep_learn.data.sampling import (
    CostSearchSettings,
    EmbeddingCache,
    GeneratedIterTensorDataset,
    SamplingStrategy,
)
from search_agent.search.deep_learn.data.storage import MapTensorDataset
from search_agent.search.deep_learn.features.assembly import build_cost_features
from search_agent.search.deep_learn.features.schema import (
    COST_FEATURE_COUNT,
    REACHABLE_COST_LABEL_MIN,
    UNREACHABLE_COST_LABEL,
    CostFeatureBatch,
    CostLabelBatch,
)
from search_agent.search.igraph_search import IgraphSearch


class IterCostDataset(GeneratedIterTensorDataset[CostFeatureBatch, CostLabelBatch]):
    """Generate source-target rows and label them with graph shortest-path cost.

    ``source_sampling`` controls the distribution of current words. Random
    sampling keeps the original uniform source-target task. Out-neighbor
    sampling draws current words from legal graph moves when possible, which
    better matches the candidates the heuristic will score during search while
    preserving the same cost-approximation labels and model interface.

    Attributes:
        source_batch_size: Number of source endpoints per generated cost matrix.
        target_batch_size: Number of targets compared with each source endpoint.
        source_sampling: "random" samples endpoints directly. "neighbors" replaces
            source anchors with eligible cached outgoing neighbors where possible.

    Inherited sampling/cache settings are defined on GeneratedIterTensorDataset.
    """

    class EmbeddingBatch(NamedTuple):
        """Keep sampled source and target words aligned with their embedding rows.

        Attributes:
            start_words: Source dictionary keys, one per cost-matrix row.
            start_embeddings: Float32 matrix with one word vector per start_words item.
            target_words: Target dictionary keys, one per cost-matrix column.
            target_embeddings: Float32 matrix with one word vector per target_words
                item.

        Every source is compared with every target, so the resulting example count is
        len(start_words) * len(target_words), not their sum.
        """

        start_words: tuple[str, ...]
        start_embeddings: Float[np.ndarray, f"source_batch_size {EMBEDDING_DIMENSION}"]
        target_words: tuple[str, ...]
        target_embeddings: Float[np.ndarray, f"target_batch_size {EMBEDDING_DIMENSION}"]

    def __init__(
        self,
        rng_seed: int | None = None,
        source_batch_size: int = 4,
        target_batch_size: int = 4096,
        batches_per_shuffle: int | None = None,
        batches_in_embedding_cache: int = 64,
        lexical_field_prob_yes: float = 0.8,
        pos_prob_yes: float = 0.8,
        source_sampling: SamplingStrategy = "random",
    ):
        """Configure generated source-target cost matrices.

        Args:
            rng_seed: Optional base seed for reproducible worker-local sampling.
            source_batch_size: Number of start words in each cost matrix.
            target_batch_size: Number of target words in each cost matrix.
            batches_per_shuffle: Optional number of generated matrices to
                concatenate and row-shuffle before yielding.
            batches_in_embedding_cache: Number of generated matrices whose
                embedding rows should fit in the per-worker cache.
            lexical_field_prob_yes: Probability that each lexical field is
                enabled for a generated search configuration.
            pos_prob_yes: Probability that each Wink POS tag is enabled for a
                generated search configuration.
            source_sampling: Source-word sampling strategy. ``"random"``
                samples uniformly from the embedding cache. ``"neighbors"``
                samples legal outgoing graph neighbors when cached embeddings
                are available, falling back to random words otherwise.
        """
        assert source_batch_size > 0, (
            f"source_batch_size must be positive, got {source_batch_size}."
        )
        assert target_batch_size > 0, (
            f"target_batch_size must be positive, got {target_batch_size}."
        )
        assert source_sampling in ("random", "neighbors"), (
            f"source_sampling must be one of ('random', 'neighbors'), got {source_sampling}."
        )

        super().__init__(
            rng_seed=rng_seed,
            batches_per_shuffle=batches_per_shuffle,
            batches_in_embedding_cache=batches_in_embedding_cache,
            lexical_field_prob_yes=lexical_field_prob_yes,
            pos_prob_yes=pos_prob_yes,
        )
        self.source_batch_size = source_batch_size
        self.target_batch_size = target_batch_size
        self.source_sampling = source_sampling

    @property
    def embedding_rows_per_batch(self) -> int:
        """Return cached embedding rows needed for one source-target matrix."""
        return self.source_batch_size + self.target_batch_size

    def sample_embeddings(
        self,
        embedding_cache: EmbeddingCache,
        search: IgraphSearch,
        rng: np.random.Generator,
        search_settings: CostSearchSettings,
    ) -> EmbeddingBatch:
        """Select endpoints using this generator's configured source-word strategy.

        Args:
            embedding_cache: Reused database word/vector pool for this iterator.
            search: Exact graph index used when sampling outgoing neighbors.
            rng: NumPy generator controlling endpoint choices.
            search_settings: Rules defining legal neighbors in the neighbors strategy.

        Returns:
            EmbeddingBatch with sources and targets. Random sampling uses disjoint pool
            rows. Neighbor replacement can produce repeated or overlapping words.
        """
        # Keep strategy selection separate from how exact pair costs are labeled.
        if self.source_sampling == "neighbors":
            return self.sample_out_neighbor_embeddings(
                embedding_cache, search, rng, search_settings
            )
        return self.sample_random_embeddings(embedding_cache, rng)

    def sample_random_embeddings(
        self, embedding_cache: EmbeddingCache, rng: np.random.Generator
    ) -> EmbeddingBatch:
        """Sample disjoint source and target rows for one cost matrix.

        Args:
            embedding_cache: Worker-local pool of words and embeddings.
            rng: Worker-local random generator.

        Returns:
            Start and target words plus aligned embeddings.
        """
        sample_count = self.source_batch_size + self.target_batch_size
        # Sampling without replacement prevents a row from being both source
        # and target inside the same cost matrix.
        indices = rng.choice(
            len(embedding_cache.words), size=sample_count, replace=False
        )
        words = tuple(embedding_cache.words[index] for index in indices)
        embeddings = embedding_cache.embeddings[indices]
        return self.EmbeddingBatch(
            start_words=words[: self.source_batch_size],
            start_embeddings=embeddings[: self.source_batch_size],
            target_words=words[self.source_batch_size :],
            target_embeddings=embeddings[self.source_batch_size :],
        )

    def sample_out_neighbor_embeddings(
        self,
        embedding_cache: EmbeddingCache,
        search: IgraphSearch,
        rng: np.random.Generator,
        search_settings: CostSearchSettings,
    ) -> EmbeddingBatch:
        """Choose source words resembling words discovered during actual search.

        Args:
            embedding_cache: Word/vector pool used both for anchors and final endpoints.
            search: Exact graph index supplying outgoing links from sampled anchor
                words.
            rng: Generator for anchor, target, and neighbor selection.
            search_settings: Base-form, dictionary-field, and POS rules for legal moves.

        Returns:
            EmbeddingBatch of final sources and targets. Each random anchor is replaced
            by one of its cached legal neighbors if available, otherwise retained. Only
            final-source-to-target costs become labels. The anchor adds no move to
            that cost. Replacements can repeat words or overlap target words.
        """
        # Choose random anchors and targets before replacing anchors with legal
        # neighbors.
        sample_count = self.source_batch_size + self.target_batch_size
        indices = rng.choice(
            len(embedding_cache.words), size=sample_count, replace=False
        )
        fallback_start_words = tuple(
            embedding_cache.words[index] for index in indices[: self.source_batch_size]
        )
        target_words = tuple(
            embedding_cache.words[index] for index in indices[self.source_batch_size :]
        )
        embedding_by_word = dict(
            zip(embedding_cache.words, embedding_cache.embeddings, strict=True)
        )
        cached_words = set(embedding_cache.words)
        edge_constraints = EdgeConstraints(
            lemmatized=search_settings.lemmatized,
            available_lexical_fields=frozenset(search_settings.lexical_fields),
            available_pos=frozenset(search_settings.available_pos),
        )

        # Keep the cost labels source-target only: the sampled anchor is used
        # solely to draw starts from the same distribution as legal search moves.
        start_words = tuple(
            self.sample_out_neighbor_word(
                fallback_word=fallback_word,
                cached_words=cached_words,
                search=search,
                edge_constraints=edge_constraints,
                rng=rng,
            )
            for fallback_word in fallback_start_words
        )

        return self.EmbeddingBatch(
            start_words=start_words,
            start_embeddings=np.asarray(
                [embedding_by_word[word] for word in start_words], dtype=np.float32
            ),
            target_words=target_words,
            target_embeddings=np.asarray(
                [embedding_by_word[word] for word in target_words], dtype=np.float32
            ),
        )

    def sample_out_neighbor_word(
        self,
        fallback_word: str,
        cached_words: set[str],
        search: IgraphSearch,
        edge_constraints: EdgeConstraints,
        rng: np.random.Generator,
    ) -> str:
        """Choose a cached legal neighbor, or keep the anchor if none is available.

        Args:
            fallback_word: Anchor word whose outgoing links are inspected, and the
                result
                returned when none of those neighbors has a cached embedding.
            cached_words: Pool of words for which this iterator has numeric vectors.
            search: Exact graph index used to enumerate outgoing moves.
            edge_constraints: Game rules applied when obtaining those neighbors.
            rng: Generator used to choose among the eligible returned neighbors.

        Returns:
            An eligible neighbor word or fallback_word. No database lookup is made.
        """
        # Only neighbors with cached vectors can become model-ready source examples.
        neighbor_words = tuple(
            neighbor
            for neighbor in search.out_neighbors(fallback_word, edge_constraints)
            if neighbor in cached_words
        )
        # Retaining the anchor keeps batch dimensions fixed when no cached move is
        # available.
        if not neighbor_words:
            return fallback_word
        return neighbor_words[rng.integers(len(neighbor_words))]

    def generate_batch(
        self,
        embedding_cache: EmbeddingCache,
        search: IgraphSearch,
        rng: np.random.Generator,
        search_settings: CostSearchSettings,
    ) -> tuple[CostFeatureBatch, CostLabelBatch]:
        """Generate one fixed-settings source-target matrix and flatten it.

        Args:
            embedding_cache: Worker-local embedding pool.
            search: Reused shortest-path search object.
            rng: Worker-local random generator.
            search_settings: Graph options used to label and featurize rows.

        Returns:
            Feature rows and labels. Infinite graph costs are replaced with
            ``UNREACHABLE_COST_LABEL``.
        """
        embedding_batch = self.sample_embeddings(
            embedding_cache, search, rng, search_settings
        )

        # One search call labels the full source-target matrix under fixed settings.
        pair_costs: Float[np.ndarray, "source_batch_size target_batch_size"] = (
            search.distance_matrix(
                start_words=embedding_batch.start_words,
                target_words=embedding_batch.target_words,
                edge_constraints=EdgeConstraints(
                    lemmatized=search_settings.lemmatized,
                    available_lexical_fields=frozenset(search_settings.lexical_fields),
                    available_pos=frozenset(search_settings.available_pos),
                ),
            )
        )
        # Expand the cost matrix axes into one row per source-target pair.
        current_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"] = (
            np.repeat(
                embedding_batch.start_embeddings,
                embedding_batch.target_embeddings.shape[0],
                axis=0,
            )
        )
        target_embedding: Float[np.ndarray, f"batch_size {EMBEDDING_DIMENSION}"] = (
            np.tile(
                embedding_batch.target_embeddings,
                (embedding_batch.start_embeddings.shape[0], 1),
            )
        )
        features = build_cost_features(
            current_embedding=current_embedding,
            target_embedding=target_embedding,
            lemmatized=search_settings.lemmatized,
            lexical_field_mask=search_settings.lexical_field_mask,
            pos_mask=search_settings.pos_mask,
        )
        labels: Float[np.ndarray, " batch_size"] = pair_costs.ravel()
        # Infinite graph costs become the finite sentinel used by the loss.
        labels[~np.isfinite(labels)] = UNREACHABLE_COST_LABEL
        return features, t.from_numpy(labels)


class MapCostDataset(MapTensorDataset[CostFeatureBatch, CostLabelBatch]):
    """Store word-pair feature rows and exact minimum-route-cost labels.

    The feature order is defined by `features.language.COST_FEATURE_SLICES`. A label >= 0
    is an exact minimum path cost. Current generators assign cost 1 to every
    legal move and use unweighted graph algorithms. They do not read edge weights.
    SENTINEL_LABEL (-1) means no allowed route exists. Tensor
    files do not retain endpoint word IDs, so embedding collisions cannot later be
    resolved without additional source information.

    Attributes:
        KIND: The saved dataset identifier, cost_approximation.
        SENTINEL_LABEL: -1, excluded from regression but used for reachability labels.
        features: Base float32 feature matrix inherited from MapTensorDataset.
        labels: Aligned minimum-route costs, or the unreachable marker.
    """

    KIND = "cost_approximation"
    SENTINEL_LABEL = UNREACHABLE_COST_LABEL

    @classmethod
    def validate_feature_count(cls, feature_count: int) -> None:
        """Reject tensor rows that do not use the fixed base cost-feature layout.

        Args:
            feature_count: Stored or constructed column count. It must equal
                features.language.COST_FEATURE_COUNT. Graph columns are attached separately by
                CostDataModule rather than saved into this base dataset format.
        """
        assert feature_count == COST_FEATURE_COUNT, (
            f"{cls.KIND} requires {COST_FEATURE_COUNT} features, got {feature_count}."
        )

    @staticmethod
    def _is_reachable_label(labels: CostLabelBatch) -> t.Tensor:
        """Return the reachability class encoded by cost labels."""
        return labels >= REACHABLE_COST_LABEL_MIN

    @staticmethod
    def _copy_selected_rows(
        output_features: t.Tensor,
        output_labels: t.Tensor,
        output_order: t.Tensor,
        output_offset: int,
        features: CostFeatureBatch,
        labels: CostLabelBatch,
        indices: t.Tensor,
    ) -> int:
        """Copy a selected class of examples into predetermined shuffled positions.

        Args:
            output_features: Preallocated final feature matrix modified in place.
            output_labels: Corresponding final label vector modified in place.
            output_order: Permutation of output row IDs defining final randomized order.
            output_offset: Number of examples already placed into that permutation.
            features: Generated batch containing candidate feature rows.
            labels: Labels aligned with that generated batch.
            indices: Batch-local row IDs selected to fill the remaining class quota.

        Returns:
            Number of copied rows, which the caller adds to its filled-row count.
        """
        selected_count = indices.numel()
        if selected_count == 0:
            return selected_count

        output_indices = output_order[output_offset : output_offset + selected_count]
        output_features[output_indices] = features.index_select(0, indices)
        output_labels[output_indices] = labels.index_select(0, indices)
        return selected_count

    @classmethod
    def generate_from_iterable_with_reachable_share(
        cls,
        iterable_dataset: GeneratedIterTensorDataset[CostFeatureBatch, CostLabelBatch],
        n_examples: int,
        reachable_share: float,
        path: Path | None = None,
        rng_seed: int | None = None,
        description: str = "Generate cost dataset",
    ) -> Self:
        """Collect rows until the reachable and unreachable quotas are filled.

        Args:
            iterable_dataset: produces batches of features and labels to sample from.
            n_examples: total number of rows to collect, including both classes.
            reachable_share: Fraction of reachable rows, in [0, 1]. Their count is
                floor(n_examples * reachable_share). The other rows are unreachable.
            path: Optional path used to save the collected dataset.
            rng_seed: Optional seed for the final row shuffle.
            description: Progress-bar label.

        Returns:
            Finite dataset with the requested total size and class balance.
        """
        # Require valid quotas before allocating the final randomized dataset.
        assert n_examples > 0, f"n_examples must be positive, got {n_examples}."
        assert 0 <= reachable_share <= 1, (
            f"reachable_share must be in [0, 1], got {reachable_share}."
        )

        # Round the reachable quota down. The remaining rows belong to the unreachable
        # class.
        reachable_target_count = math.floor(n_examples * reachable_share)
        unreachable_target_count = n_examples - reachable_target_count
        reachable_count = 0
        unreachable_count = 0
        shuffle_generator = (
            t.Generator().manual_seed(rng_seed) if rng_seed is not None else None
        )
        output_order = t.randperm(n_examples, generator=shuffle_generator)

        # The generated source is infinite, so its first batch defines the
        # concrete tensor dtype, device, and feature width for one allocation.
        generated_batches = iter(iterable_dataset)
        first_features, first_labels = next(generated_batches)
        output_features = t.empty(
            (n_examples, first_features.shape[1]),
            dtype=first_features.dtype,
            device=first_features.device,
        )
        output_labels = t.empty(
            n_examples,
            dtype=first_labels.dtype,
            device=first_labels.device,
        )

        progress = tqdm(total=n_examples, desc=description, dynamic_ncols=True)
        for features, labels in chain(
            ((first_features, first_labels),),
            generated_batches,
        ):
            # Filter generated rows into class-specific quotas. This keeps the
            # finite map dataset's class balance independent of graph topology.
            reachable_mask = cls._is_reachable_label(labels)
            (reachable_indices,) = t.nonzero(reachable_mask, as_tuple=True)
            (unreachable_indices,) = t.nonzero(~reachable_mask, as_tuple=True)

            reachable_keep_count = reachable_target_count - reachable_count
            selected_reachable = reachable_indices[:reachable_keep_count]
            added_reachable = cls._copy_selected_rows(
                output_features,
                output_labels,
                output_order,
                reachable_count + unreachable_count,
                features,
                labels,
                selected_reachable,
            )
            reachable_count += added_reachable

            unreachable_keep_count = unreachable_target_count - unreachable_count
            selected_unreachable = unreachable_indices[:unreachable_keep_count]
            added_unreachable = cls._copy_selected_rows(
                output_features,
                output_labels,
                output_order,
                reachable_count + unreachable_count,
                features,
                labels,
                selected_unreachable,
            )
            unreachable_count += added_unreachable

            progress.update(added_reachable + added_unreachable)
            if progress.n == n_examples:
                break

        progress.close()
        dataset = cls(output_features, output_labels)

        if path is not None:
            dataset.save(path)
        return dataset

    @classmethod
    def generate(
        cls,
        n_examples: int,
        path: Path | None = None,
        rng_seed: int | None = None,
        source_batch_size: int = 4,
        target_batch_size: int = 4096,
        batches_in_embedding_cache: int = 16,
        lexical_field_prob_yes: float = 0.8,
        pos_prob_yes: float = 0.8,
        reachable_share: float | None = None,
        source_sampling: SamplingStrategy = "random",
    ) -> Self:
        """Generate a finite set of exact cost examples and optionally save it.

        Args:
            n_examples: Positive number of word pairs to retain.
            path: Optional tensor-file destination passed to MapTensorDataset.save.
            rng_seed: Seed for in-memory sampling and class-balanced row shuffling.
                Does not seed PostgreSQL's initial random embedding-pool query.
            source_batch_size: Number of source words in each cost matrix.
            target_batch_size: Number of targets compared with every source in that
                matrix. Their product is the generated batch's example count.
            batches_in_embedding_cache: Multiplier of the sources-plus-targets count
                used to size the cached embedding pool. Larger pools use more RAM.
            lexical_field_prob_yes: Per-field enabling probability before ensuring at
                least one dictionary field remains selected.
            pos_prob_yes: Corresponding probability for each Wink POS tag.
            reachable_share: Desired fraction of reachable rows. The reachable count is
                floor(n_examples * reachable_share). None preserves the sampled balance.
            source_sampling: Random source-pool sampling or legal-neighbor replacement.
                See IterCostDataset.sample_embeddings for the two strategies.

        Returns:
            A finite MapCostDataset. Generation opens PostgreSQL and loads graph
            snapshots.
            With a class quota, sampling continues until both requested counts are
            filled.
            It can take a long time if a requested class is rare or absent.
        """
        iterable_dataset = IterCostDataset(
            rng_seed=rng_seed,
            source_batch_size=source_batch_size,
            target_batch_size=target_batch_size,
            batches_per_shuffle=None,
            batches_in_embedding_cache=batches_in_embedding_cache,
            lexical_field_prob_yes=lexical_field_prob_yes,
            pos_prob_yes=pos_prob_yes,
            source_sampling=source_sampling,
        )
        # Use class quotas only when explicitly requested. Otherwise retain natural
        # sampling balance.
        if reachable_share is not None:
            return cls.generate_from_iterable_with_reachable_share(
                iterable_dataset,
                n_examples=n_examples,
                reachable_share=reachable_share,
                path=path,
                rng_seed=rng_seed,
                description="Generate cost dataset",
            )

        return cls.generate_from_iterable(
            iterable_dataset,
            n_examples=n_examples,
            path=path,
            description="Generate cost dataset",
        )
