/** List public distance records and the saved games of the player identified by the request cookie. */
import { and, eq, ilike, or, desc, asc, sql, isNull, type SQL } from 'drizzle-orm';
import { GRAPH_GAME_LIMIT } from '@/lib/word-graph';
import { SETTINGS } from '@/settings';
import { db } from './client';
import { evaluationTable, gamePlayerLink, gameTable, type ChallengeDefinition } from './schema';
import type { ExplorationFilters } from '@/lib/exploration-filters';

/** Match literal substrings; SQL wildcards entered by players remain ordinary characters. */
function containsWord(word: string): string {
    return `%${word.replace(/[\\%_]/g, '\\$&')}%`;
}

/** List challenges whose shortest distance is known for the current dictionary.
 * By default each pair and mode appears once, under the matching rules that
 * require the most moves. A tie goes to the first visible game. The completion
 * count and best finish always refer to the displayed rules alone.
 *
 * @param filters - Select matching challenges. Sort by longest minimum distance
 * unless the player asked to see newly played challenges first.
 * @param playerId - Identify which challenges this player tried. The "mine"
 * filter still counts finishes by everyone who played the same challenge.
 * @param limit - Override the page size for the shorter welcome page preview.
 * @returns Public summaries with up to one extra row to detect the next page.
 * No player IDs, game IDs or routes are included.
 */
export async function getDistanceRecords(
    filters: ExplorationFilters,
    playerId: string,
    limit: number = filters.pageSize
) {
    // A recorded minimum applies only to the same dictionary the game uses now.
    const definition = evaluationTable.definition;
    const conditions: (SQL | undefined)[] = [
        eq(evaluationTable.status, 'exact'),
        sql`${evaluationTable.distance} IS NOT NULL`,
        isNull(gamePlayerLink.deletedAt),
        eq(evaluationTable.expectedGraphId, SETTINGS.dictionaryGraphId),
        eq(evaluationTable.graphId, SETTINGS.dictionaryGraphId),
        sql`${evaluationTable.expectedGraphId} <> ''`,
    ];

    // Public records store the words and rules together as JSON.
    const mode = sql`${definition}->>'mode'`;
    const start = sql`${definition}->>'startWord'`;
    const target = sql`${definition}->>'targetWord'`;
    if (filters.word)
        conditions.push(or(ilike(start, containsWord(filters.word)), ilike(target, containsWord(filters.word))));
    if (filters.mode) conditions.push(eq(mode, filters.mode));
    if (filters.form !== 'all')
        conditions.push(sql`(${definition}->>'lemmatise')::boolean = ${filters.form === 'lemma'}`);
    if (filters.field)
        conditions.push(
            sql`(${definition}->'exclusiveEntryLexicalFields' || ${definition}->'exclusiveSenseLexicalFields' || ${definition}->'sharedLexicalFields') ? ${filters.field}`
        );

    // Aggregate attempts before comparing rule sets. Hints do not change legal moves.
    // A finish under a changed dictionary cannot be compared with this minimum.
    const finished = and(gamePlayerLink.found, gamePlayerLink.dictionaryUnchanged);
    const completedPlayers = sql<number>`count(distinct ${gamePlayerLink.playerId}) filter (where ${finished})::int`;
    const bestFinish = sql<number | null>`min(${gamePlayerLink.linkCount}) filter (where ${finished})`;
    const playedByYou = sql<boolean>`bool_or(${gamePlayerLink.playerId} = ${playerId})`;
    const firstPlayed = sql`min(${gameTable.createdAt})`;

    // Reversing a Regular pair can change the answer. In Collide either side
    // can move, so count both orders together even when showing every rule set.
    const firstWord = sql`case when ${mode} = 'collide' then least(${start}, ${target}) else ${start} end`;
    const secondWord = sql`case when ${mode} = 'collide' then greatest(${start}, ${target}) else ${target} end`;
    const rules = sql`${definition} - 'startWord' - 'targetWord'`;
    const publicChallenge = sql<ChallengeDefinition>`${rules} || jsonb_build_object(
        'startWord', ${firstWord}, 'targetWord', ${secondWord}
    )`;

    // Pick a stable row key when two Collide evaluations describe the same
    // challenge. It also breaks ties if two games started at the same instant.
    const recordId = sql<string>`min(${evaluationTable.id}::text)`;
    const rank = sql<number>`row_number() over (
        partition by ${mode}, ${firstWord}, ${secondWord}
        order by ${evaluationTable.distance} desc, ${firstPlayed}, ${recordId}
    )`;

    // Join only games that started at this position. Intermediate positions
    // belong to private route reviews, even when search has proved their distance.
    const challenges = db
        .select({
            id: recordId.as('record_id'),
            definition: publicChallenge.as('definition'),
            distance: evaluationTable.distance,
            completedPlayers: completedPlayers.as('completed_players'),
            bestFinish: bestFinish.as('best_finish'),
            playedByYou: playedByYou.as('played_by_you'),
            firstPlayed: firstPlayed.as('first_played'),
            rank: rank.as('pair_rank'),
        })
        .from(evaluationTable)
        .innerJoin(gameTable, eq(gameTable.evaluationId, evaluationTable.id))
        .innerJoin(gamePlayerLink, eq(gamePlayerLink.gameId, gameTable.id))
        .where(and(...conditions))
        .groupBy(mode, firstWord, secondWord, rules, evaluationTable.distance)
        .having(
            and(filters.completed ? sql`${completedPlayers} > 0` : undefined, filters.mine ? playedByYou : undefined)
        )
        .as('challenges');

    // Rank after applying filters and before paging. Otherwise a second set of
    // rules for the same pair could reappear on the next page.
    const { id, distance } = challenges;
    return db
        .select({
            id,
            definition: challenges.definition,
            distance,
            completedPlayers: challenges.completedPlayers,
            bestFinish: challenges.bestFinish,
            playedByYou: challenges.playedByYou,
        })
        .from(challenges)
        .where(filters.allRules ? undefined : eq(challenges.rank, 1))
        .orderBy(filters.sort === 'recent' ? desc(challenges.firstPlayed) : desc(distance), asc(id))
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
        .limit(graph ? GRAPH_GAME_LIMIT + 1 : filters.pageSize + 1)
        .offset(graph ? 0 : (filters.page - 1) * filters.pageSize);
}

/** Public summary selected by getDistanceRecords; includes no histories or player identifiers. */
export type DistanceRecord = Awaited<ReturnType<typeof getDistanceRecords>>[number];
/** An owned game, its histories and starting-pair result for the list and graph views. */
export type PersonalRace = Awaited<ReturnType<typeof getPersonalHistory>>[number];
