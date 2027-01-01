/** Browse verified public challenges or the current browser's saved games. */
import type { Metadata } from 'next';
import Link from 'next/link';
import { Globe2, Route, Waypoints, List } from 'lucide-react';
import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import { getDistanceRecords, getPersonalHistory } from '@/lib/db/data/exploration';
import { explorationLink, readExplorationFilters, type ExplorationParams } from '@/lib/exploration-filters';
import { buildWordGraph, GRAPH_GAME_LIMIT } from '@/lib/word-graph';
import { ExplorationFilterForm } from './filters';
import { PagedResults } from './paged-results';
import { RecordsTable } from './records-table';
import { HistoryList } from './history-list';
import { WordGraph } from './word-graph';

export const metadata: Metadata = { title: 'Explore', robots: { index: false, follow: false } };

/** Show public distance records or a player's own saved games.
 *
 * @param props.searchParams - The URL selects a view, filters, page and optional game to highlight.
 * @returns One page of records or history, or a graph of the player's recent games.
 */
export default async function ExplorePage({ searchParams }: { searchParams: Promise<ExplorationParams> }) {
    // The URL chooses the view. Only the player cookie identifies whose routes we may show.
    const params = await searchParams;
    const filters = readExplorationFilters(params);
    const playerId = await getPlayerIdFromCookie();
    const personal = params.scope === 'mine';
    const showGraph = personal && params.view === 'map';

    // Personal routes never enter the public branch, including its client components.
    const records = personal ? [] : await getDistanceRecords(filters, playerId);
    const history = personal ? await getPersonalHistory(filters, playerId, { graph: showGraph }) : [];

    // Drop the extra row used to detect older history before counting visits.
    const graphRaces = (showGraph ? history : []).slice(0, GRAPH_GAME_LIMIT).map((race) => ({
        id: race.game.id,
        startWord: race.game.startWord,
        targetWord: race.game.targetWord,
        startLinks: race.startLinks,
        targetLinks: race.targetLinks,
    }));
    const results = personal ? history : records;
    return (
        <main className="explore-page min-h-0 flex-1 overflow-y-auto px-4 py-8 sm:px-7 sm:py-12">
            <div className="mx-auto max-w-6xl">
                <p className="mb-3 text-xs font-extrabold uppercase tracking-[0.25em] text-primary">
                    A dictionary full of discoveries
                </p>
                <h1 className="font-(family-name:--font-space-grotesk) text-4xl font-bold tracking-tight sm:text-6xl">
                    Every word leads somewhere.
                </h1>
                <p className="mt-4 max-w-2xl text-sm leading-relaxed sm:text-base">
                    Discover distant word pairs, revisit your routes, and watch your own connections grow.
                </p>
                <nav aria-label="Explore views" className="mt-8 flex gap-2">
                    <Link
                        aria-current={!personal ? 'page' : undefined}
                        href={explorationLink(params, { scope: 'global', view: 'list' })}
                        className={`explore-tab ${!personal ? 'explore-tab-active' : ''}`}
                    >
                        <Globe2 className="size-4" />
                        Distance records
                    </Link>
                    <Link
                        aria-current={personal ? 'page' : undefined}
                        href={explorationLink(params, { scope: 'mine', view: 'list' })}
                        className={`explore-tab ${personal ? 'explore-tab-active' : ''}`}
                    >
                        <Route className="size-4" />
                        Your games
                    </Link>
                </nav>
                <section
                    aria-label={personal ? 'Your games' : 'Distance records'}
                    className="overflow-hidden rounded-b-xl rounded-tr-xl border-2 border-border bg-card text-card-foreground shadow-[6px_6px_0_var(--shadow-color)]"
                >
                    <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-border px-4 py-5 sm:px-6">
                        <div>
                            <h2 className="font-(family-name:--font-space-grotesk) text-2xl font-bold">
                                {personal ? 'Your trail through the dictionary' : 'Furthest words discovered'}
                            </h2>
                            <p className="mt-1 max-w-2xl text-xs leading-relaxed text-muted-foreground">
                                {personal
                                    ? 'Your games are saved for this browser. Clearing your player cookie starts a new history.'
                                    : filters.allRules
                                      ? 'Each row shows the fewest moves possible for one starting pair and set of rules.'
                                      : 'Each pair appears once per mode. If the shortest route takes 4 moves with one set of rules and 6 with another, we show the 6-move challenge. Compare both under More filters.'}
                            </p>
                        </div>
                        {personal && (
                            <nav aria-label="History display" className="flex rounded-md border border-border p-1">
                                <Link
                                    aria-current={!showGraph ? 'page' : undefined}
                                    className={`rounded px-3 py-2 text-sm font-bold ${!showGraph ? 'bg-primary' : ''}`}
                                    href={explorationLink(params, { scope: 'mine', view: 'list' })}
                                >
                                    <List className="mr-1 inline size-4" />
                                    List
                                </Link>
                                <Link
                                    aria-current={showGraph ? 'page' : undefined}
                                    className={`rounded px-3 py-2 text-sm font-bold ${showGraph ? 'bg-primary' : ''}`}
                                    href={explorationLink(params, { scope: 'mine', view: 'map' })}
                                >
                                    <Waypoints className="mr-1 inline size-4" />
                                    Graph
                                </Link>
                            </nav>
                        )}
                    </div>
                    <ExplorationFilterForm filters={filters} personal={personal} showGraph={showGraph} />
                    {!results.length && (showGraph || filters.page === 1) ? (
                        <div className="grid min-h-64 place-items-center px-6 py-12 text-center">
                            <div>
                                <Waypoints className="mx-auto mb-4 size-10 text-muted-foreground" />
                                <h3 className="text-xl font-bold">
                                    {personal ? 'Your next connection starts here' : 'A little more exploring to do'}
                                </h3>
                                <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-muted-foreground">
                                    {personal
                                        ? 'No saved games match these filters. Start a game or reset the filters to see your saved routes.'
                                        : 'No verified records match these filters yet. As challenges are explored and their minimum distances are proved, they appear here.'}
                                </p>
                                <Link className="mt-5 inline-block font-bold underline underline-offset-4" href="/">
                                    Start a new game →
                                </Link>
                            </div>
                        </div>
                    ) : showGraph ? (
                        <WordGraph
                            key={typeof params.race === 'string' ? params.race : ''}
                            initialRaceId={
                                typeof params.race === 'string' && graphRaces.some((race) => race.id === params.race)
                                    ? params.race
                                    : undefined
                            }
                            data={buildWordGraph(graphRaces)}
                            races={graphRaces.map(({ id, startWord, targetWord }) => ({ id, startWord, targetWord }))}
                            historyLimited={history.length > GRAPH_GAME_LIMIT}
                        />
                    ) : (
                        <PagedResults params={params} pagination={filters} hasNext={results.length > filters.pageSize}>
                            {!results.length ? (
                                <p className="p-6 text-center">No results on this page. Try an earlier page.</p>
                            ) : personal ? (
                                <HistoryList races={history.slice(0, filters.pageSize)} />
                            ) : (
                                <RecordsTable records={records.slice(0, filters.pageSize)} />
                            )}
                        </PagedResults>
                    )}
                </section>
                <p className="mt-6 text-xs leading-relaxed text-foreground/80">
                    {personal
                        ? 'Your graph shows moves you made, including those in unfinished games. Other players’ routes stay private.'
                        : 'Best player finishes include races with and without hints under the rules shown. Routes stay private. Trying a public pair starts a new game with hints off.'}
                </p>
            </div>
        </main>
    );
}
