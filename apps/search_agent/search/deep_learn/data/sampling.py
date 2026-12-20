"""Sample word vectors and rule settings, then generate reproducible tensor batches.

Each iterator retains a database sample and exact-search object. Generation
labels pairs under the same game settings that are recorded in the input row.
"""

from __future__ import annotations

import time
from abc import abstractmethod
from collections.abc import Iterator, Sized
from typing import Literal, NamedTuple, cast

import numpy as np
import torch as t
from jaxtyping import Float
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from torch.utils.data import (
    BatchSampler,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
    get_worker_info,
)

from search_agent.db import (
    EMBEDDING_DIMENSION,
    NUM_SELECTABLE_LEXICAL_KEYS,
    NUM_WINK_POS_TAGS,
    SYNC_SESSION_MAKER,
    Embeddings,
    SelectableLexicalKey,
    WinkPosTag,
)
from search_agent.search.igraph_search import IgraphSearch

type SamplingStrategy = Literal["random", "neighbors"]

SELECTABLE_LEXICAL_KEYS = tuple(SelectableLexicalKey)
WINK_POS_TAGS = tuple(WinkPosTag)


class EmbeddingCache(NamedTuple):
    """Keep sampled words and their numeric meaning vectors in matching order.

    Attributes:
        words: Dictionary keys from the sampled ml.embeddings rows. Index i names
            the word whose vector is stored in embeddings[i].
        embeddings: Float32 matrix (number_of_words, EMBEDDING_DIMENSION). Generation
            samples rows from this pool rather than querying PostgreSQL for each pair.
    """

    words: tuple[str, ...]
    embeddings: Float[np.ndarray, f"n_embeddings {EMBEDDING_DIMENSION}"]


class CostSearchSettings(NamedTuple):
    """Represent one set of game rules both for exact search and as model inputs.

    Each generated distance matrix uses one instance of these settings, so its labels
    and feature flags refer to the same legal dictionary moves.

    Attributes:
        lemmatized: Whether links point to clicked words' base forms, such as eat for
            eats. Endpoints themselves are not rewritten by this flag.
        lexical_field_mask: Float32 0/1 vector in SELECTABLE_LEXICAL_KEYS order.
            One means links in that dictionary field may be followed.
        lexical_fields: The same enabled fields as a set, used by exact graph search.
        pos_mask: Float32 0/1 vector in WINK_POS_TAGS order. A token's POS describes
            its use in source text, not the POS of the destination dictionary entry.
        available_pos: The same enabled POS tags as a set, used for filtering edges.
    """

    lemmatized: bool
    lexical_field_mask: Float[np.ndarray, f"{NUM_SELECTABLE_LEXICAL_KEYS}"]
    lexical_fields: set[SelectableLexicalKey]
    pos_mask: Float[np.ndarray, f"{NUM_WINK_POS_TAGS}"]
    available_pos: set[WinkPosTag]


def sample_nonempty_mask(
    rng: np.random.Generator,
    size: int,
    prob_yes: float,
) -> Float[np.ndarray, " size"]:
    """Sample independent binary choices while guaranteeing one enabled item.

    Args:
        rng: Random generator that owns the sample.
        size: Number of independent choices.
        prob_yes: Probability that each choice is initially enabled. If all choices
            are off, one random choice is enabled even when prob_yes is zero.

    Returns:
        Dense binary mask with exactly ``size`` entries.
    """
    # Sample independently first. The fallback prevents a graph with no enabled options.
    mask = (rng.random(size) < prob_yes).astype(np.float32)
    if not mask.any():
        mask[int(rng.integers(size))] = 1.0
    return mask


def load_embedding_cache(
    sync_session: Session,
    cache_size: int,
) -> EmbeddingCache:
    """Load a random embedding cache for generated datasets.

    Args:
        sync_session: Open synchronous SQLAlchemy session used for the sample.
        cache_size: Number of word/embedding rows to keep in memory.

    Returns:
        Sampled words and their embeddings in matching order.
    """
    # Load a reusable database sample. Its ordering is controlled by PostgreSQL
    # random().
    stmt = (
        select(Embeddings.word, Embeddings.embedding)
        .order_by(func.random())
        .limit(cache_size)
    )
    rows = sync_session.execute(stmt).all()
    # A smaller-than-requested pool cannot support the configured no-replacement
    # sampling.
    assert len(rows) == cache_size, (
        f"Expected {cache_size} embedding rows, got {len(rows)}."
    )

    words, embeddings = zip(*rows)
    return EmbeddingCache(
        words=words, embeddings=np.asarray(embeddings, dtype=np.float32)
    )


def sample_lexical_field_mask(
    rng: np.random.Generator,
    prob_yes: float = 0.8,
) -> Float[np.ndarray, f"{NUM_SELECTABLE_LEXICAL_KEYS}"]:
    """Sample the lexical fields allowed during one search-labeling call.

    Args:
        rng: Random generator that owns reproducibility for this worker.
        prob_yes: Independent probability that each lexical field is enabled.

    Returns:
        Dense binary mask with at least one enabled lexical field.
    """
    return sample_nonempty_mask(rng, NUM_SELECTABLE_LEXICAL_KEYS, prob_yes)


def sample_pos_mask(
    rng: np.random.Generator,
    prob_yes: float = 0.8,
) -> Float[np.ndarray, f"{NUM_WINK_POS_TAGS}"]:
    """Sample enabled Wink POS tags with at least one available tag.

    Args:
        rng: Random generator that owns reproducibility for this worker.
        prob_yes: Independent probability that each POS tag is enabled.

    Returns:
        Dense binary mask aligned with the ``WinkPosTag`` enum order.
    """
    return sample_nonempty_mask(rng, NUM_WINK_POS_TAGS, prob_yes)


def sample_cost_search_settings(
    rng: np.random.Generator,
    lexical_field_prob_yes: float = 0.8,
    pos_prob_yes: float = 0.8,
) -> CostSearchSettings:
    """Sample one graph configuration for generated labels and features.

    Args:
        rng: Random generator used for lemmatization and constraint choices.
        lexical_field_prob_yes: Probability passed to ``sample_lexical_field_mask``.
        pos_prob_yes: Probability passed to ``sample_pos_mask``.

    Returns:
        Search settings represented both as model features and search options.
    """
    lexical_field_mask = sample_lexical_field_mask(rng, lexical_field_prob_yes)
    pos_mask = sample_pos_mask(rng, pos_prob_yes)
    lemmatized_choice_count = 2
    # Keep set forms for search and dense masks for the matching model features.
    lexical_fields = {
        key
        for key, enabled in zip(
            SELECTABLE_LEXICAL_KEYS,
            lexical_field_mask,
            strict=True,
        )
        if bool(enabled)
    }
    available_pos = {
        tag
        for tag, enabled in zip(WINK_POS_TAGS, pos_mask, strict=True)
        if bool(enabled)
    }
    return CostSearchSettings(
        lemmatized=bool(rng.integers(lemmatized_choice_count)),
        lexical_field_mask=lexical_field_mask,
        lexical_fields=lexical_fields,
        pos_mask=pos_mask,
        available_pos=available_pos,
    )


def get_worker_rng_seed(rng_seed: int | None) -> int | None:
    """Return a worker-specific seed for generated dataset iteration.

    Args:
        rng_seed: Optional base seed supplied by the caller.

    Returns:
        ``None`` when no deterministic seed was requested, the base seed in the
        main process, or the base seed offset by the DataLoader worker id.
    """
    # Use separate streams for DataLoader processes without seeding unrelated database
    # work.
    worker_info = get_worker_info()
    if rng_seed is None or worker_info is None:
        return rng_seed
    # IterableDataset is copied into each worker process. Offsetting the seed
    # keeps reproducible runs reproducible without making every worker replay
    # the same random stream.
    return rng_seed + worker_info.id


type FeatureBatch = Float[t.Tensor, "batch_size n_features"]
type LabelBatch = Float[t.Tensor, " batch_size"]


class GenerationThroughput(NamedTuple):
    """Describe how quickly an example generator produced measured batches.

    Attributes:
        batches: Number of timed generate_batch calls, excluding warm-up calls.
        instances: Total labeled examples returned by those timed calls.
        embedding_cache_size: Number of word/vector rows loaded into the reused pool.
        seconds: Wall-clock seconds spent generating the measured batches.
        instances_per_second: instances / seconds. Initial database and graph-loading
            work is outside this timing window.
    """

    batches: int
    instances: int
    embedding_cache_size: int
    seconds: float
    instances_per_second: float


def make_index_batch_sampler(
    data_source: Sized,
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool = False,
    generator: t.Generator | None = None,
) -> BatchSampler:
    """Group dataset row indices for loaders that slice whole tensor batches.

    Args:
        data_source: The exact dataset or Subset passed to the DataLoader. Indices
            are local to this object. Using the original dataset for a subset would
            select the wrong rows.
        batch_size: Maximum number of row indices in each yielded group.
        shuffle: Use random order when True, sequential order otherwise.
        drop_last: Discard the final incomplete batch when True.
        generator: Optional PyTorch random generator used by random ordering.

    Returns:
        A BatchSampler yielding lists of row indices, not feature tensors. For direct
        dataset slicing, pass it as the loader's sampler with batch_size=None.
    """
    index_sampler = (
        RandomSampler(data_source, generator=generator)
        if shuffle
        else SequentialSampler(data_source)
    )
    return BatchSampler(index_sampler, batch_size, drop_last)


class GeneratedIterTensorDataset[TF: FeatureBatch, TL: LabelBatch](
    IterableDataset[tuple[TF, TL]]
):
    """Produce an unlimited stream of already-batched feature/label tensors.

    Subclasses define the embedding-pool size required for one batch and implement
    `generate_batch`. Each iterator opens its own database session and graph caches.
    It is not a finite row-indexed dataset. Consumers must stop after enough batches.

    Attributes:
        rng_seed: Optional seed for NumPy sampling. Worker IDs offset the base seed
            so separate DataLoader processes do not repeat one in-memory stream.
            This does not seed the database's random embedding-pool query.
        batches_per_shuffle: Number of generated matrices whose rows are joined and
            shuffled before yielding. None yields each generated matrix directly.
        batches_in_embedding_cache: Multiplier of embedding_rows_per_batch used to
            size the word/vector pool. It is not a pool-refresh interval.
        lexical_field_prob_yes: Probability of enabling each dictionary field before
            the fallback that guarantees at least one enabled field.
        pos_prob_yes: Corresponding probability for each Wink POS tag.
    """

    def __init__(
        self,
        rng_seed: int | None = None,
        batches_per_shuffle: int | None = 8,
        batches_in_embedding_cache: int = 64,
        lexical_field_prob_yes: float = 0.8,
        pos_prob_yes: float = 0.8,
    ):
        """Configure generation and optional cross-batch row shuffling.

        Args:
            rng_seed: Optional base seed. DataLoader workers receive offset
                seeds so they do not replay the same random stream.
            batches_per_shuffle: Number of generated batches to concatenate and
                row-shuffle before yielding. ``None`` yields each generated
                batch directly.
            batches_in_embedding_cache: Number of generated batches whose
                embedding rows should fit in the per-worker cache.
            lexical_field_prob_yes: Probability that each lexical field is
                enabled while sampling a search graph configuration.
            pos_prob_yes: Probability that each Wink POS tag is enabled while
                sampling a search graph configuration.
        """
        # Validate batching and selection probabilities before storing the generation
        # recipe.
        assert batches_per_shuffle is None or batches_per_shuffle > 0, (
            f"batches_per_shuffle must be positive or None, got {batches_per_shuffle}."
        )
        assert batches_in_embedding_cache > 0, (
            f"batches_in_embedding_cache must be positive, got {batches_in_embedding_cache}."
        )
        assert 0.0 <= lexical_field_prob_yes <= 1.0, (
            f"lexical_field_prob_yes must be in [0, 1], got {lexical_field_prob_yes}."
        )
        assert 0.0 <= pos_prob_yes <= 1.0, (
            f"pos_prob_yes must be in [0, 1], got {pos_prob_yes}."
        )
        super().__init__()
        self.rng_seed = rng_seed
        self.batches_per_shuffle = batches_per_shuffle
        self.batches_in_embedding_cache = batches_in_embedding_cache
        self.lexical_field_prob_yes = lexical_field_prob_yes
        self.pos_prob_yes = pos_prob_yes

    @property
    @abstractmethod
    def embedding_rows_per_batch(self) -> int:
        """Number of cached embedding rows consumed by one generated batch."""

    @abstractmethod
    def generate_batch(
        self,
        embedding_cache: EmbeddingCache,
        search: IgraphSearch,
        rng: np.random.Generator,
        search_settings: CostSearchSettings,
    ) -> tuple[TF, TL]:
        """Generate one labeled tensor batch under one graph setting.

        Args:
            embedding_cache: Per-worker random embedding sample.
            search: Reused shortest-path search object with graph caches.
            rng: Worker-local random generator.
            search_settings: Graph options used for labels and feature columns.

        Returns:
            Model-ready feature and label tensors with matching first dimension.
        """

    def benchmark_throughput(
        self, n_batches: int = 3, warmup_batches: int = 4
    ) -> GenerationThroughput:
        """Measure steady-state generation throughput after graph/cache warmup.

        Args:
            n_batches: Number of timed batches.
            warmup_batches: Untimed batches used to populate caches and avoid
                first-call setup cost in the measurement.

        Returns:
            Counts and elapsed time for the measured generation window.
        """
        # Use the same generator/cache/search path as training, but discard
        # warmup timings so graph construction and cache effects do not dominate.
        rng = np.random.default_rng(get_worker_rng_seed(self.rng_seed))
        search_settings = sample_cost_search_settings(
            rng,
            lexical_field_prob_yes=self.lexical_field_prob_yes,
            pos_prob_yes=self.pos_prob_yes,
        )
        measured_instances = 0
        embedding_cache_size = (
            self.batches_in_embedding_cache * self.embedding_rows_per_batch
        )

        with SYNC_SESSION_MAKER() as sync_session:
            search = IgraphSearch()
            embedding_cache = load_embedding_cache(sync_session, embedding_cache_size)
            self.generate_batch(embedding_cache, search, rng, search_settings)

            for _ in range(warmup_batches):
                self.generate_batch(embedding_cache, search, rng, search_settings)

            start_time = time.perf_counter()
            for _ in range(n_batches):
                _, labels = self.generate_batch(
                    embedding_cache, search, rng, search_settings
                )
                measured_instances += labels.shape[0]
            elapsed_seconds = time.perf_counter() - start_time

        stats = GenerationThroughput(
            batches=n_batches,
            instances=measured_instances,
            embedding_cache_size=embedding_cache_size,
            seconds=elapsed_seconds,
            instances_per_second=measured_instances / elapsed_seconds,
        )
        print(stats)
        return stats

    def __iter__(self) -> Iterator[tuple[TF, TL]]:
        """Yield an infinite stream of generated feature/label batches.

        Each DataLoader worker opens its own DB session, graph search object,
        embedding cache, and random generator. When ``batches_per_shuffle`` is
        set, rows from several fixed-setting batches are mixed before yielding.
        """
        # Each DataLoader worker owns its generator so multiprocessing does not
        # replay identical samples across workers.
        rng = np.random.default_rng(get_worker_rng_seed(self.rng_seed))

        with SYNC_SESSION_MAKER() as sync_session:
            # Reuse expensive DB/search/cache state for this worker iterator.
            search = IgraphSearch()
            embedding_cache = load_embedding_cache(
                sync_session,
                self.batches_in_embedding_cache * self.embedding_rows_per_batch,
            )

            while True:
                if self.batches_per_shuffle is None:
                    # Fast path: subclasses already return model-ready batches.
                    yield self.generate_batch(
                        embedding_cache=embedding_cache,
                        search=search,
                        rng=rng,
                        search_settings=sample_cost_search_settings(
                            rng,
                            lexical_field_prob_yes=self.lexical_field_prob_yes,
                            pos_prob_yes=self.pos_prob_yes,
                        ),
                    )
                    continue

                feature_batches: list[t.Tensor] = []
                label_batches: list[t.Tensor] = []

                # Mix rows across several fixed-setting batches when requested.
                for _ in range(self.batches_per_shuffle):
                    features, labels = self.generate_batch(
                        embedding_cache=embedding_cache,
                        search=search,
                        rng=rng,
                        search_settings=sample_cost_search_settings(
                            rng,
                            lexical_field_prob_yes=self.lexical_field_prob_yes,
                            pos_prob_yes=self.pos_prob_yes,
                        ),
                    )
                    feature_batches.append(features)
                    label_batches.append(labels)

                features = t.cat(feature_batches)
                labels = t.cat(label_batches)

                # Shuffle rows after concatenation so fixed-setting matrix
                # batches do not reach the model as large contiguous blocks.
                order = rng.permutation(labels.shape[0])
                features = features[order]
                labels = labels[order]

                yield cast(tuple[TF, TL], (features, labels))
