"""Answer hint and analysis requests using the graph loaded at startup.

A hint can reuse a shortest route found during a longer search. If there is
no confirmed answer for these words and rules, run the requested search.
The HTTP handler decides whether to send the paths or just their length.
"""

from prometheus_client import Counter

from search_agent.api.models import SearchRequest
from search_agent.db.search.result_cache import (
    cache_key,
    read_result,
    write_result,
)
from search_agent.logger import logger
from search_agent.search.contracts import (
    CollideSearchResult,
    RegularSearchResult,
    SearchAlgorithms,
)

CACHE_LOOKUPS = Counter(
    "wordrace_cache_lookups",
    "Lookups that supplied a usable answer (hit) or required a search (miss).",
    ["outcome"],
)
# Expose both zeros from startup so a cold cache shows 0% hits even
# before the first successful lookup.
CACHE_HITS = CACHE_LOOKUPS.labels("hit")
CACHE_MISSES = CACHE_LOOKUPS.labels("miss")

SEARCH_RESULTS = Counter(
    "wordrace_search_results",
    "Completed searches, including answers reused from the cache.",
    ["mode", "purpose", "status", "source"],
)


def _matches_words(request: SearchRequest, result: RegularSearchResult) -> bool:
    """Check that the returned paths belong to the requested word pair.

    Args:
        request: Words in the order supplied by the caller.
        result: A validated result. Its type determines where to look for the
            requested target. Collide has already checked that both paths meet.

    Returns:
        True for matching paths or an outcome with no paths to check.
    """
    if not result.start_path:
        return True

    # In Collide the second path starts at the target. In Regular the first
    # path must reach the target itself.
    target = (
        result.target_path[0]
        if isinstance(result, CollideSearchResult)
        else result.start_path[-1]
    )
    return result.start_path[0] == request.start and target == request.target


class SearchService:
    """Share one installation's search algorithms across HTTP requests."""

    def __init__(
        self,
        interactive: SearchAlgorithms,
        verification: SearchAlgorithms,
        graph_id: str | None,
    ) -> None:
        """Keep the searches that the API prepared at startup.

        Args:
            interactive: Searches configured for the time a player waits for a hint.
            verification: Searches for saved games. These can have more time.
            graph_id: Version of the loaded dictionary links. None disables caching.
        """
        self.interactive = interactive
        self.verification = verification
        self.graph_id = graph_id

    async def regular(self, request: SearchRequest) -> RegularSearchResult:
        """Follow links from the start word to the fixed target.

        Args:
            request: The words, allowed links and whether to use verification limits.

        Returns:
            The path including both words, or an empty path with the reason
            search stopped. Only an exact result guarantees the fewest moves.

        Raises:
            ValueError: The algorithm returned a path for different words.
        """
        # A confirmed answer also applies when a review allows more time than a hint.
        key, result = await self._lookup(request, RegularSearchResult)
        if result is None:
            algorithms = self.verification if request.verify else self.interactive
            result = await algorithms.regular(
                request.start, request.target, request.constraints
            )

            # Some algorithms return no path without saying whether a route is impossible.
            if result is None:
                result = RegularSearchResult(
                    start_path=(), status="incomplete", stop_reason="unreported"
                )
            await self._save(request, key, result)
        return result

    async def collide(self, request: SearchRequest) -> CollideSearchResult:
        """Follow links from both words until the paths reach a common word.

        Args:
            request: Both starting words, rules for both sides and choice of limits.

        Returns:
            Both paths in click order, or two empty paths if no meeting was
            found. An exact result minimizes the total moves across both sides.

        Raises:
            ValueError: The algorithm started either path at the wrong word.
        """
        # A confirmed answer also applies when a review allows more time than a hint.
        key, result = await self._lookup(request, CollideSearchResult)
        if result is None:
            algorithms = self.verification if request.verify else self.interactive
            result = await algorithms.collide(
                request.start, request.target, request.constraints
            )

            # Some algorithms return no path without saying whether a route is impossible.
            if result is None:
                result = CollideSearchResult(
                    start_path=(),
                    target_path=(),
                    status="incomplete",
                    stop_reason="unreported",
                )
            await self._save(request, key, result)
        return result

    async def _lookup[Result: RegularSearchResult](
        self, request: SearchRequest, result_type: type[Result]
    ) -> tuple[str | None, Result | None]:
        """Look for a reusable answer before running the algorithm.

        Args:
            request: Words and rules to match. The time limit can differ.
            result_type: Expected path format. It determines the game mode
                in the key so we cannot read Collide paths as a Regular route.

        Returns:
            The key for a later write and the matching result, if any.
            A missing key means the algorithm has no fixed graph to cache against.
        """
        if not self.graph_id:
            return None, None

        # A cache row can have the correct shape but describe different words
        # or a different graph. Allow a fresh search to replace it.
        key = cache_key(
            request.start,
            request.target,
            request.constraints,
            result_type.mode,
            self.graph_id,
        )
        result = await read_result(key, result_type=result_type)
        if (
            result is None
            or result.graph_id != self.graph_id
            or not _matches_words(request, result)
        ):
            CACHE_MISSES.inc()
            return key, None

        CACHE_HITS.inc()
        _log_result(request, result, source="cache")
        return key, result

    async def _save(
        self, request: SearchRequest, key: str | None, result: RegularSearchResult
    ) -> None:
        """Check a newly computed answer before sharing it with later requests.

        Args:
            request: The words the algorithm should have used.
            key: Cache key from the lookup, or None to skip storage.
            result: Answer to log and, if confirmed, save.

        Raises:
            ValueError: A returned path belongs to a different word pair.
        """
        if not _matches_words(request, result):
            raise ValueError("The search returned a route for different words.")

        # Results without a matching graph can still answer the current request.
        if key and result.graph_id == self.graph_id:
            await write_result(key, result)
        _log_result(request, result, source="solver")


def _log_result(
    request: SearchRequest, result: RegularSearchResult, *, source: str
) -> None:
    """Record what the API found, including the paths omitted from a hint.

    Args:
        request: Current words and whether this search was for a saved review.
        result: Validated paths and the reason search stopped.
        source: "cache" for a saved answer or "solver" for a new search.
    """
    # Use only categories controlled by the service. Words, paths and
    # free-form stopping reasons must never become metric labels.
    purpose = "verification" if request.verify else "hint"
    SEARCH_RESULTS.labels(result.mode.value, purpose, result.status, source).inc()
    logger.info(
        "%s search completed: %s and %s %s; purpose=%s status=%s reason=%s source=%s.",
        result.mode.value.capitalize(),
        request.start,
        request.target,
        (result.start_path, result.target_path)
        if isinstance(result, CollideSearchResult)
        else result.start_path,
        purpose,
        result.status,
        result.stop_reason,
        source,
    )
