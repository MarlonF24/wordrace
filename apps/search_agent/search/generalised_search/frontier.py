"""Maintain admitted paths and fixed queue priorities for one search root.

The algorithm supplies exclusive cost limits. This module retains the cheapest path per word,
maintains queue priorities, expands batches, and keeps the best queued words under
an optional queue-size limit. OPEN names the words waiting for expansion. It does not calculate
solution bounds or interpret how the two traversal directions form a game route.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from typing import NamedTuple, Protocol, runtime_checkable

from pqdict import pqdict
from search_agent.search.contracts import LinkLookupConstraints, LookupWord
from search_agent.search.generalised_search.contracts import (
    MIN_EDGE_COST,
    SearchLink,
    SearchNode,
)

type LinkBatch = dict[LookupWord, tuple[SearchLink, ...]]
type Scores[T] = dict[T, float]


@runtime_checkable
class BoundLinkLookup(Protocol):
    """Read normalized, unique neighbors under one immutable set of traversal rules."""

    @property
    def constraints(self) -> LinkLookupConstraints:
        """Return the legal labels and traversal direction used by every call."""
        ...

    async def __call__(self, source_words: Collection[LookupWord], /) -> LinkBatch:
        """Return sorted neighbors for each known source; missing sources may be omitted."""
        ...


@runtime_checkable
class BoundScorer(Protocol):
    """Assign priorities that remain stored until a cheaper path is enqueued.

    In the guarantees below, f(n) is this callable's priority for candidate n,
    and g(n) is n.cost, the accumulated cost from this frontier's root.

    Every supplied node requires a score. Signed values and infinities are valid;
    NaN is rejected. Guarantees apply throughout each queued score's lifetime,
    including subsequent changes to either frontier. They are promises by the
    implementation, not properties inferred or proved by the engine.
    """

    async def __call__(self, nodes: Collection[SearchNode], /) -> Scores[SearchNode]:
        """Return one priority per node; smaller priorities are expanded first."""
        ...

    @property
    def is_upper_bounded_by_current_cost(self) -> bool:
        """Whether every priority satisfies f(n) <= g(n)."""
        return False

    @property
    def is_lower_bound_on_total_cost(self) -> bool:
        """Whether f(n) <= g(n) + h*(n) toward the fixed opposite root.

        h*(n) is the cheapest remaining path cost to that root, following
        this frontier's traversal direction and legal-link rules.

        Remaining cost h* is zero at the goal. This promise alone does not bound
        a Collide solution, whose meeting word need not be the opposite root.
        """
        return False


class FrontierView(Protocol):
    """Expose current search state without queue mutation or expansion methods.

    Read properties when needed: trimming can replace the underlying OPEN queue.
    best_by_word includes expanded, queued, and beam-trimmed admitted paths.
    """

    @property
    def root_word(self) -> LookupWord:
        """Return this frontier's fixed initial word."""
        ...

    @property
    def constraints(self) -> LinkLookupConstraints:
        """Return the bound reader's authoritative lookup constraints."""
        ...

    @property
    def open(self) -> Mapping[LookupWord, float]:
        """Return current queued priorities, indexed by word."""
        ...

    @property
    def best_by_word(self) -> Mapping[LookupWord, SearchNode]:
        """Return the cheapest admitted path per word, including unqueued paths."""
        ...


class ExpansionBatch(NamedTuple):
    """Count expanded words independently of the children admitted from their links.

    Attributes:
        expanded_count: Number of source words whose links were requested,
            including sources with no neighbors.
        admitted_nodes: Children that strictly improved the stored path for
            their word and met the admission cost limit."""

    expanded_count: int
    admitted_nodes: tuple[SearchNode, ...]


class Frontier(FrontierView):
    """Maintain one root's cheapest admitted paths, reader, scorer, and OPEN queue.

    Construction seeds a zero-cost root. The search construction routine attaches
    a scorer once both frontier objects exist. A stationary target needs no scorer.
    Equal or more costly paths never replace an admitted path; cheaper paths can
    reopen expanded or beam-trimmed words.
    """

    def __init__(self, root_word: LookupWord, link_lookup: BoundLinkLookup) -> None:
        """Seed discovered state without reading links, scoring, or queueing the root."""
        self._root_word = root_word
        self.link_lookup = link_lookup
        self._scorer: BoundScorer | None = None
        self._open: pqdict[LookupWord, float] = pqdict()
        self._best_by_word = {root_word: SearchNode(root_word, 0.0, 0)}

    @property
    def root_word(self) -> LookupWord:
        return self._root_word

    @property
    def constraints(self) -> LinkLookupConstraints:
        return self.link_lookup.constraints

    @property
    def open(self) -> Mapping[LookupWord, float]:
        return self._open

    @property
    def best_by_word(self) -> Mapping[LookupWord, SearchNode]:
        return self._best_by_word

    @property
    def scorer(self) -> BoundScorer:
        """Return the prepared scorer, rejecting use before active-lane initialization."""

        # Reject scoring before the active frontier has completed its two-stage initialization.
        if self._scorer is None:
            raise RuntimeError(
                "Attach a scorer before operating on an active frontier."
            )
        return self._scorer

    def attach_scorer(self, scorer: BoundScorer) -> None:
        """Complete initialization exactly once before traversal begins."""

        # Keep every queued score associated with the same scorer throughout traversal.
        if self._scorer is not None:
            raise RuntimeError("A frontier's scorer can only be attached once.")
        self._scorer = scorer

    def __bool__(self) -> bool:
        """Return whether any word awaits expansion."""
        return bool(self._open)

    @property
    def minimum_queue_score(self) -> float:
        """Return the smallest stored priority, or infinity for an empty queue."""
        score = self._open.topvalue(None)
        return score if score is not None else math.inf

    @property
    def queued_words(self) -> Collection[LookupWord]:
        """Return current queued keys without copying discovered paths."""
        return self._open.keys()

    def _score_cutoff(
        self, continuation_cost_limit: float, fixed_target_score_limit: float | None
    ) -> float | None:
        """Select the strongest applicable cutoff from the bound scorer's promises."""

        # A priority above the continuation cutoff also bounds accumulated cost when f <= g.
        if self.scorer.is_upper_bounded_by_current_cost:
            return continuation_cost_limit

        # Use fixed-root estimates only when the algorithm supplies a valid fixed-target cutoff.
        if self.scorer.is_lower_bound_on_total_cost:
            return fixed_target_score_limit
        return None

    def _admit(
        self, nodes: Iterable[SearchNode], *, admission_cost_limit: float
    ) -> tuple[SearchNode, ...]:
        """Record strict cost improvements below the supplied admission limit.

        Remove an old OPEN entry immediately, so no queued priority can describe
        an obsolete path while scoring or the algorithm's meeting checks run.
        Return only the final cheapest improvement per word in this batch.
        """
        admitted: dict[LookupWord, SearchNode] = {}
        for node in nodes:
            # Keep only useful improvements; cost equality preserves the earlier path.
            previous = self._best_by_word.get(node.word)
            if node.cost >= admission_cost_limit or (
                previous is not None and node.cost >= previous.cost
            ):
                continue

            # The replacement awaits an explicit queue decision with updated bounds.
            self._open.pop(node.word, None)
            self._best_by_word[node.word] = node
            admitted[node.word] = node
        return tuple(admitted.values())

    async def enqueue(
        self,
        nodes: Iterable[SearchNode],
        *,
        continuation_cost_limit: float,
        fixed_target_score_limit: float | None,
        terminal_words: frozenset[LookupWord] = frozenset(),
    ) -> None:
        """Score current admitted continuations and insert them without another await.

        Terminal and boundary paths stay available for meetings. Missing scores or
        NaN raise ValueError. Existing priorities are never refreshed merely because
        the frontier context changes.
        """
        # Exclude superseded batch entries as well as paths with no useful continuation.
        candidates = tuple(
            node
            for node in nodes
            if self._best_by_word.get(node.word) is node
            and node.cost < continuation_cost_limit
            and node.word not in terminal_words
        )
        if not candidates:
            return

        # Validate the whole score batch before mutating OPEN.
        scores = await self.scorer(candidates)
        cutoff = self._score_cutoff(continuation_cost_limit, fixed_target_score_limit)
        for node in candidates:
            # Reject an invalid score batch before inserting any of its candidates into OPEN.
            if node not in scores or math.isnan(scores[node]):
                raise ValueError(
                    f"Scorer returned a missing or NaN score for '{node.word}'."
                )
        for node in candidates:
            score = scores[node]

            # Retain only priorities below the cutoff justified by this scorer.
            if cutoff is None or score < cutoff:
                self._open[node.word] = score

    def _pop_batch(
        self,
        size: int | None,
        *,
        continuation_cost_limit: float,
        fixed_target_score_limit: float | None,
    ) -> tuple[SearchNode, ...]:
        """Pop useful continuations in stored-priority order without forgetting paths."""
        cutoff = self._score_cutoff(continuation_cost_limit, fixed_target_score_limit)
        count = len(self._open) if size is None else size
        batch: list[SearchNode] = []
        while self._open and len(batch) < count:
            word, score = self._open.popitem()
            # All subsequent priorities fail too when the minimum exceeds a proven cutoff.
            if cutoff is not None and score >= cutoff:
                self._open.clear()
                break
            node = self._best_by_word[word]
            if node.cost < continuation_cost_limit:
                batch.append(node)
        return tuple(batch)

    async def expand_batch(
        self,
        size: int | None,
        *,
        admission_cost_limit: float,
        continuation_cost_limit: float,
        fixed_target_score_limit: float | None,
    ) -> ExpansionBatch:
        """Read one popped batch and admit its useful children without enqueueing.

        expanded_count counts words whose links were requested, including dead ends.
        Admission uses its own limit because a child can complete a meeting even
        when it cannot be expanded. Provider failures propagate to the search runner.
        """
        batch = self._pop_batch(
            size,
            continuation_cost_limit=continuation_cost_limit,
            fixed_target_score_limit=fixed_target_score_limit,
        )

        # Avoid provider calls when no queued path can continue under the current limits.
        if not batch:
            return ExpansionBatch(0, ())
        links = await self.link_lookup(tuple(node.word for node in batch))

        # Check provider cost invariants before constructing accumulated path records.
        children: list[SearchNode] = []
        for node in batch:
            for edge in links.get(node.word, ()):
                cost = node.cost + edge.cost
                if (
                    not math.isfinite(edge.cost)
                    or edge.cost < MIN_EDGE_COST
                    or not math.isfinite(cost)
                ):
                    raise ValueError(
                        "Link costs must be finite and at least MIN_EDGE_COST."
                    )
                children.append(SearchNode(edge.target, cost, node.depth + 1, node))
        return ExpansionBatch(
            len(batch), self._admit(children, admission_cost_limit=admission_cost_limit)
        )

    def trim_queue(
        self,
        limit: int | None,
        *,
        continuation_cost_limit: float,
        fixed_target_score_limit: float | None,
    ) -> None:
        """Retain the best K eligible queued priorities without removing admitted paths.

        A discarded word reenters only after a strict cost improvement. A finite
        beam sacrifices completeness and optimality. None leaves lazy eligibility
        checks to popping rather than scanning the unrestricted queue.
        """

        # Preserve all admitted paths while retaining only the best permitted queue priorities.
        if limit is None:
            return
        cutoff = self._score_cutoff(continuation_cost_limit, fixed_target_score_limit)
        retained: list[tuple[LookupWord, float]] = []
        while self._open and len(retained) < limit:
            word, score = self._open.popitem()
            # Ordered priorities permit stopping at the first failed score bound.
            if cutoff is not None and score >= cutoff:
                break
            if self._best_by_word[word].cost < continuation_cost_limit:
                retained.append((word, score))
        self._open = pqdict(retained)
