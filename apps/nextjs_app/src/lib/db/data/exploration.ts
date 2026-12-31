/** List public distance records and the saved games of the player identified by the request cookie. */
import { and, eq, ilike, or, desc, asc, sql, isNull, type SQL } from 'drizzle-orm';
import { GRAPH_GAME_LIMIT } from '@/lib/word-graph';
import { SETTINGS } from '@/settings';
import { db } from './client';
import { evaluationTable, gamePlayerLink, gameTable } from './schema';
import type { ExplorationFilters } from '@/lib/exploration-filters';

/** Number of games or records to display on each page. */
export const HISTORY_PAGE_SIZE = 20;

/** Match literal substrings; SQL wildcards entered by players remain ordinary characters. */
function containsWord(word: string): string {
    return `%${word.replace(/[\\%_]/g, '\\$&')}%`;
}

/** List challenges whose shortest distance is known for the current dictionary.
 * Each challenge appears once, even if several players tried it. Count a player
 * once if they finished a visible attempt and all moves used the same dictionary.
 *
 * @param filters - Select matching challenges. Sort by longest minimum distance
 * unless the player asked for the most recently created analyses.
 * @param playerId - Identify which challenges this player tried. The "mine"
 * filter still counts finishes by everyone who played the same challenge.
 * @param limit - Number of visible rows per page, normally HISTORY_PAGE_SIZE.
 * @returns Public summaries with up to one extra row to detect the next page.
 * No player IDs, game IDs or routes are included.
 */
export async function getDistanceRecords(filters: ExplorationFilters, playerId: string, limit = HISTORY_PAGE_SIZE) {
    // A recorded minimum applies only to the same dictionary the game uses now.
    const definition = evaluationTable.definition;
    const conditions: (SQL | undefined)[] = [
        eq(evaluationTable.status, 'exact'),
        isNull(gamePlayerLink.deletedAt),
        eq(evaluationTable.expectedGraphId, SETTINGS.dictionaryGraphId),
        eq(evaluationTable.graphId, SETTINGS.dictionaryGraphId),
        sql`${evaluationTable.expectedGraphId} <> ''`,
    ];

    // Public records store the words and rules together as JSON.
    if (filters.word)
        conditions.push(
            sql`(${definition}->>'startWord' ILIKE ${containsWord(filters.word)} OR ${definition}->>'targetWord' ILIKE ${containsWord(filters.word)})`
        );
    if (filters.mode) conditions.push(sql`${definition}->>'mode' = ${filters.mode}`);
    if (filters.form !== 'all')
        conditions.push(sql`(${definition}->>'lemmatise')::boolean = ${filters.form === 'lemma'}`);
    if (filters.field)
        conditions.push(
            sql`(${definition}->'exclusiveEntryLexicalFields' || ${definition}->'exclusiveSenseLexicalFields' || ${definition}->'sharedLexicalFields') ? ${filters.field}`
        );

    // Group repeated sessions, while counting each player only once for completion.
    const completedPlayers = sql<number>`count(distinct case when ${gamePlayerLink.found} AND ${gamePlayerLink.dictionaryUnchanged} then ${gamePlayerLink.playerId} end)::int`;
    const playedByYou = sql<boolean>`bool_or(${gamePlayerLink.playerId} = ${playerId})`;
    return db
        .select({
            id: evaluationTable.id,
            definition,
            distance: evaluationTable.distance,
            completedPlayers,
            playedByYou,
        })
        .from(evaluationTable)
        .innerJoin(gameTable, eq(gameTable.evaluationId, evaluationTable.id))
        .innerJoin(gamePlayerLink, eq(gamePlayerLink.gameId, gameTable.id))
        .where(and(...conditions))
        .groupBy(evaluationTable.id)
        .having(
            and(filters.completed ? sql`${completedPlayers} > 0` : undefined, filters.mine ? playedByYou : undefined)
        )
        .orderBy(
            filters.sort === 'recent' ? desc(evaluationTable.createdAt) : desc(evaluationTable.distance),
            asc(evaluationTable.id)
        )
        .limit(limit + 1)
        .offset((filters.page - 1) * limit);
}

/** List one player's saved games, including attempts still in progress.
 *
 * @param filters - Select games by words, rules and completion. Lists show the
 * newest games first unless the player chose to sort by most moves.
 * @param playerId - Player identified by the request cookie. Deleted games stay hidden.
 * @param options.graph - Read the latest GRAPH_GAME_LIMIT games for the graph,
 * ignoring page and sort. By default read one page for the history list.
 * @returns Matching games and their routes. Both views get up to one extra row
 * so they can tell the player when more games match.
 */
export async function getPersonalHistory(filters: ExplorationFilters, playerId: string, { graph = false } = {}) {
    // Apply ownership and pending deletion before any filters or pagination.
    const conditions: (SQL | undefined)[] = [eq(gamePlayerLink.playerId, playerId), isNull(gamePlayerLink.deletedAt)];
    if (filters.word)
        conditions.push(
            or(
                ilike(gameTable.startWord, containsWord(filters.word)),
                ilike(gameTable.targetWord, containsWord(filters.word))
            )
        );
    if (filters.mode) conditions.push(eq(gameTable.mode, filters.mode));
    if (filters.form !== 'all') conditions.push(eq(gameTable.lemmatise, filters.form === 'lemma'));
    if (filters.field) conditions.push(sql`${gameTable.lexicalFields} ? ${filters.field}`);
    if (filters.completed) conditions.push(eq(gamePlayerLink.found, true));

    // The history list and word map use the player’s moves even while search is offline.
    return db
        .select({
            game: gameTable,
            startLinks: gamePlayerLink.startLinks,
            targetLinks: gamePlayerLink.targetLinks,
            found: gamePlayerLink.found,
            moves: gamePlayerLink.linkCount,
        })
        .from(gamePlayerLink)
        .innerJoin(gameTable, eq(gameTable.id, gamePlayerLink.gameId))
        .where(and(...conditions))
        .orderBy(
            !graph && filters.sort === 'moves' ? desc(gamePlayerLink.linkCount) : desc(gameTable.createdAt),
            asc(gameTable.id)
        )
        .limit(graph ? GRAPH_GAME_LIMIT + 1 : HISTORY_PAGE_SIZE + 1)
        .offset(graph ? 0 : (filters.page - 1) * HISTORY_PAGE_SIZE);
}

/** Public summary selected by getDistanceRecords; includes no histories or player identifiers. */
export type DistanceRecord = Awaited<ReturnType<typeof getDistanceRecords>>[number];
/** An owned game, its histories and starting-pair result for the list and graph views. */
export type PersonalRace = Awaited<ReturnType<typeof getPersonalHistory>>[number];
