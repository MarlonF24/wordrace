/** Let a player review one of their saved routes and compare it with the shortest possible finish. */
import { PagedResults } from '../../paged-results';
import { readPagination, type ExplorationParams } from '@/lib/exploration-filters';
import { GAME_MODES } from '@/lib/game-modes';
import type { Metadata } from 'next';
import { DeleteSavedGame } from '../../delete-saved-game';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { and, asc, eq } from 'drizzle-orm';
import { isEvaluationPending, isEvaluationUnfinished, evaluationMessage } from '@/lib/evaluation-status';
import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import { db } from '@/lib/db/data/client';
import { getPlayerRace } from '@/lib/db/data/service';
import { evaluationTable, racePositionTable, type RaceStep } from '@/lib/db/data/schema';
import { RulesSummary } from '../../rules-summary';
import { ReplayButton } from '../../replay-button';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { AnalysisControls } from './analysis-controls';
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from '@/components/ui/table';

export const metadata: Metadata = { title: 'Your route', robots: { index: false, follow: false } };

/** Show the words the player reached on one side in click order.
 *
 * @param props.title - Label identifying which side the player started from.
 * @param props.steps - Initial word followed by every click on this side.
 * @returns Numbered words with seconds elapsed since the first word.
 */
function RouteLane({ title, steps }: { title: string; steps: RaceStep[] }) {
    return (
        <section className="min-w-0">
            <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-muted-foreground">{title}</h3>
            <ol className="space-y-2">
                {steps.map((step, index) => (
                    <li
                        key={index}
                        className="flex items-center gap-3 rounded-lg border border-border/20 bg-muted/30 px-4 py-3"
                    >
                        <span className="w-6 shrink-0 font-mono text-xs text-muted-foreground">{index}</span>
                        <span className="min-w-0 flex-1 break-words font-bold">{step.word}</span>
                        <span className="shrink-0 font-mono text-xs text-muted-foreground">
                            {index ? `+${Math.floor((step.timestamp - steps[0].timestamp) / 1000)}s` : 'Start'}
                        </span>
                    </li>
                ))}
            </ol>
        </section>
    );
}

/** Review a saved route and, when possible, show where the player took extra moves.
 *
 * @param props.params - Game ID from the URL. The request cookie identifies the player.
 * @param props.searchParams - Page and number of positions to show in the analysis table.
 * @returns The player's route and available analysis. Show the missing page for
 * invalid IDs, deleted games and games this player has never joined.
 */
export default async function RouteReviewPage({
    params,
    searchParams,
}: {
    params: Promise<{ gameId: string }>;
    searchParams: Promise<ExplorationParams>;
}) {
    // A missing race and another player's race both lead to the same page.
    const { gameId } = await params;
    const playerId = await getPlayerIdFromCookie();
    const race = await getPlayerRace(gameId, playerId);
    if (!race?.game) notFound();

    // The initial position always has an evaluation. Compare individual
    // moves only after a finish played under one dictionary version.
    const game = race.game;
    const [evaluation] = await db.select().from(evaluationTable).where(eq(evaluationTable.id, game.evaluationId));
    const positions =
        race.found && race.dictionaryUnchanged
            ? await db
                  .select({
                      move: racePositionTable.moveNumber,
                      startIndex: racePositionTable.startIndex,
                      targetIndex: racePositionTable.targetIndex,
                      status: evaluationTable.status,
                      distance: evaluationTable.distance,
                      attempts: evaluationTable.attempts,
                      leaseUntil: evaluationTable.leaseUntil,
                      stopReason: evaluationTable.stopReason,
                  })
                  .from(racePositionTable)
                  .leftJoin(evaluationTable, eq(evaluationTable.id, racePositionTable.evaluationId))
                  .where(and(eq(racePositionTable.gameId, gameId), eq(racePositionTable.playerId, playerId)))
                  .orderBy(asc(racePositionTable.moveNumber))
            : [];

    // A move at the top of a page still depends on the previous page's last
    // position. Keep the whole route for comparisons and automatic refreshes.
    const query = await searchParams;
    const pagination = readPagination(query);
    const offset = (pagination.page - 1) * pagination.pageSize;
    const visiblePositions = positions.slice(offset, offset + pagination.pageSize);

    // Refresh only results that the worker can still improve automatically.
    const pending = isEvaluationPending(evaluation) || positions.some(isEvaluationPending);
    const minimum = evaluation.status === 'exact' ? evaluation.distance : null;
    const exact = minimum !== null;
    const canRequest = isEvaluationUnfinished(evaluation) || (exact && positions.some(isEvaluationUnfinished));

    // A longer route found by search would give a misleading comparison.
    const extraMoves = exact && race.found && race.dictionaryUnchanged ? race.linkCount - minimum : null;
    const startedAt = Math.min(race.startLinks[0].timestamp, race.targetLinks[0].timestamp);
    return (
        <main className="explore-page min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:py-8">
            <article className="mx-auto max-w-4xl">
                <Link href="/explore?scope=mine" className="text-sm font-bold underline underline-offset-4">
                    ← Your games
                </Link>
                <p className="mt-5 text-xs font-bold uppercase tracking-[0.25em] text-primary">
                    Your route ·{' '}
                    <Badge variant={race.found ? 'success' : 'outline'} className="tracking-normal">
                        {race.found ? 'Completed' : 'In progress'}
                    </Badge>
                </p>
                <h1 className="mt-3 break-words font-(family-name:--font-space-grotesk) text-4xl font-bold sm:text-5xl">
                    {game.startWord}
                    <span className="mx-3 text-primary">{GAME_MODES[game.mode].arrow}</span>
                    {game.targetWord}
                </h1>
                <section className="mt-5 overflow-hidden rounded-xl border-2 border-border bg-card p-5 text-card-foreground shadow-[6px_6px_0_var(--shadow-color)] sm:p-6">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                        <RulesSummary rules={game} />
                        <div className="flex flex-wrap items-center gap-2">
                            {!race.found && (
                                <Button asChild size="sm">
                                    <Link href={`/game/${game.id}`}>Continue race</Link>
                                </Button>
                            )}
                            <Link className="text-sm font-bold underline underline-offset-4" href={`/explore?scope=mine&view=map&race=${game.id}`}>See on your graph</Link>
                            <ReplayButton rules={game} label="Play again" />
                            <DeleteSavedGame
                                gameId={game.id}
                                words={`${game.startWord} / ${game.targetWord}`}
                                leaveReview
                            />
                        </div>
                    </div>
                    <div className="my-5 grid grid-cols-2 gap-3 sm:grid-cols-3">
                        <div className="rounded-lg bg-muted/60 p-4">
                            <p className="text-xs text-muted-foreground">Your moves</p>
                            <p className="mt-1 tabular-nums text-3xl font-bold">{race.linkCount}</p>
                        </div>
                        <div className="rounded-lg bg-muted/60 p-4">
                            <p className="text-xs text-muted-foreground">Recorded time</p>
                            <p className="mt-1 tabular-nums text-3xl font-bold">
                                {Math.floor(race.durationMs / 1000)}
                                <span className="text-sm">s</span>
                            </p>
                        </div>
                        <div className="col-span-2 rounded-lg bg-primary/25 p-4 sm:col-span-1">
                            <p className="text-xs text-muted-foreground">
                                {exact
                                    ? 'Verified minimum'
                                    : evaluation.distance != null
                                      ? 'Found route · unverified'
                                      : 'Minimum distance'}
                            </p>
                            <p className="mt-1 tabular-nums text-3xl font-bold">{evaluation.distance ?? '—'}</p>
                        </div>
                    </div>
                    {extraMoves !== null && extraMoves >= 0 && (
                        <p
                            className={`mb-6 rounded-lg border border-border/20 p-4 text-sm font-bold ${extraMoves === 0 ? 'bg-success text-success-foreground' : 'bg-muted'}`}
                        >
                            {extraMoves === 0
                                ? 'You matched the shortest possible route. Nicely connected.'
                                : `+${extraMoves} ${extraMoves === 1 ? 'move' : 'moves'} above the minimum`}
                        </p>
                    )}
                    {!race.dictionaryUnchanged && (
                        <p className="mb-5 text-xs leading-relaxed text-muted-foreground">
                            The dictionary changed during this game. You can still review the route, but we leave it out
                            of public finish counts and comparisons with the shortest route.
                        </p>
                    )}
                    {!exact && (
                        <div className="mb-6 space-y-3 rounded-lg border border-border/20 p-4">
                            <p className="text-sm leading-relaxed text-muted-foreground">
                                {evaluationMessage(evaluation)}
                            </p>
                        </div>
                    )}
                    <AnalysisControls key={game.id} gameId={game.id} pending={pending} canRequest={canRequest} />
                    {positions.length > 1 && (
                        <section className="my-5">
                            <h2 className="text-xl font-bold">How your route unfolded</h2>
                            <p className="mb-4 mt-2 text-xs leading-relaxed text-muted-foreground">
                                “Start” shows your starting words. Each click costs one move. If the minimum goes from 3
                                to 2, you’re still on a shortest route from the previous position. If it stays at 3,
                                that click added one move to your best possible finish.
                            </p>
                            <PagedResults
                                params={query}
                                pagination={pagination}
                                hasNext={offset + pagination.pageSize < positions.length}
                            >
                                <Table className="[&_td]:py-2">
                                    {!visiblePositions.length && (
                                        <caption className="py-4">No moves on this page. Try an earlier page.</caption>
                                    )}
                                    <TableHeader>
                                        <TableRow>
                                            <TableHead>Move</TableHead>
                                            <TableHead>Position</TableHead>
                                            <TableHead>Time</TableHead>
                                            <TableHead>Minimum left</TableHead>
                                            <TableHead>Effect of move</TableHead>
                                        </TableRow>
                                    </TableHeader>
                                    <TableBody>
                                        {visiblePositions.map((position, index) => {
                                            // Either lane may have moved last; elapsed time follows the latest saved step.
                                            const startStep = race.startLinks[position.startIndex];
                                            const targetStep = race.targetLinks[position.targetIndex];
                                            const elapsedSeconds = Math.floor(
                                                (Math.max(startStep.timestamp, targetStep.timestamp) - startedAt) / 1000
                                            );

                                            // The cost of this click is one move plus the change in remaining moves.
                                            // We need an exact distance on both sides of the click to measure it.
                                            const previous = positions[offset + index - 1];
                                            const additionalMoves =
                                                position.status === 'exact' &&
                                                previous?.status === 'exact' &&
                                                position.distance !== null &&
                                                previous.distance !== null
                                                    ? 1 + position.distance - previous.distance
                                                    : null;
                                            return (
                                                <TableRow key={position.move}>
                                                    <TableCell>{position.move || 'Start'}</TableCell>
                                                    <TableCell>
                                                        {startStep.word} {game.mode === 'collide' ? '/' : '→'}{' '}
                                                        {targetStep.word}
                                                    </TableCell>
                                                    <TableCell className="whitespace-nowrap tabular-nums">
                                                        {elapsedSeconds}s
                                                    </TableCell>
                                                    <TableCell>
                                                        {position.status === 'exact'
                                                            ? position.distance
                                                            : position.status === 'unreachable'
                                                              ? 'Unreachable'
                                                              : 'Unverified'}
                                                    </TableCell>
                                                    <TableCell>
                                                        {additionalMoves === null || additionalMoves < 0
                                                            ? '—'
                                                            : additionalMoves === 0
                                                              ? 'Shortest continuation'
                                                              : `+${additionalMoves} extra ${additionalMoves === 1 ? 'move' : 'moves'}`}
                                                    </TableCell>
                                                </TableRow>
                                            );
                                        })}
                                    </TableBody>
                                </Table>
                            </PagedResults>
                        </section>
                    )}
                    {positions.length <= 1 && (
                        <div className={`grid gap-8 ${game.mode === 'collide' ? 'sm:grid-cols-2' : ''}`}>
                            <RouteLane title={`From ${game.startWord}`} steps={race.startLinks} />
                            {game.mode === 'collide' && (
                                <RouteLane title={`From ${game.targetWord}`} steps={race.targetLinks} />
                            )}
                        </div>
                    )}
                    {game.mode === 'collide' && (
                        <p className="mt-5 text-xs leading-relaxed text-muted-foreground">
                            Both lanes follow outgoing dictionary links. A completed race ends at the same meeting word
                            on both sides.
                        </p>
                    )}
                    <p className="mt-6 text-xs leading-relaxed text-muted-foreground">
                        Times show seconds since the game began. Recorded time includes pauses between moves and stops
                        at the last saved move.
                    </p>
                    {evaluation.graphId && (
                        <details className="mt-4 text-xs text-muted-foreground">
                            <summary className="cursor-pointer">Distance verification</summary>
                            <p className="mt-2 break-all">
                                Search snapshot: {evaluation.graphId}. Result: {evaluation.status}.{' '}
                                {evaluation.status === 'exact'
                                    ? 'Search ruled out all shorter routes for this dictionary version and these rules.'
                                    : 'This result does not certify a shortest route for the playable dictionary.'}
                            </p>
                        </details>
                    )}
                </section>
            </article>
        </main>
    );
}
