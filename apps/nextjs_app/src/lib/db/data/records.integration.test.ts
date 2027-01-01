/** Exercise real PostgreSQL transactions and a bounded fake search service.
 * Opt in with WORDRACE_DATABASE_TESTS=1 and run this file alone. It inserts
 * uniquely named fixture words/games, then removes only those rows in finally.
 */
import { expect, test } from 'bun:test';
import { readExplorationFilters } from '@/lib/exploration-filters';
import type { RichToken } from '../dictionary/types';

test.skipIf(process.env.WORDRACE_DATABASE_TESTS !== '1')(
    'validated races, private history and leased evaluations work together',
    async () => {
        // Configure the isolated search peer before loading immutable server settings.
        process.env.DICTIONARY_GRAPH_ID = 'integration-snapshot';
        let searchCalls = 0;
        let searchReady = false;
        let responseGraphId = 'integration-snapshot';
        let responseDistance = 1;
        let responseStatus: 'exact' | 'route_found' = 'exact';
        const search = Bun.serve({
            port: 0,
            hostname: '127.0.0.1',
            async fetch(request) {
                if (new URL(request.url).pathname === '/health')
                    return Response.json(
                        { status: searchReady ? 'ok' : 'starting' },
                        { status: searchReady ? 200 : 503 }
                    );
                // The game history worker must use the route-free endpoint, never the solver route APIs.
                if (new URL(request.url).pathname !== '/distance')
                    return new Response('Wrong endpoint', { status: 404 });
                searchCalls++;
                const body = (await request.json()) as { start: string; target: string };
                return Response.json({
                    status: responseStatus,
                    stop_reason: responseStatus === 'exact' ? 'proved' : 'expansion_limit',
                    graph_id: responseGraphId,
                    distance: body.start === body.target ? 0 : responseDistance,
                });
            },
        });
        process.env.SEARCH_AGENT_URL = `http://127.0.0.1:${search.port}`;
        const { db } = await import('./client');
        const { dictionary } = await import('../dictionary/schema');
        const { playerTable, gameTable, gamePlayerLink, evaluationTable, racePositionTable } = await import('./schema');
        const { createGame, addRaceStep, getPlayerRace } = await import('./service');
        const { countReadyEvaluations, processEvaluations, queueRaceAnalysis, renewEvaluations } =
            await import('./evaluations');
        const { metrics } = await import('@/lib/server/metrics');
        const { getDistanceRecords, getPersonalHistory } = await import('./exploration');
        const { and, eq, inArray } = await import('drizzle-orm');
        const { pool } = await import('../pool');
        // A move should need just one connection, even while the player's row is locked.
        // Fail promptly if it requests a second connection from the busy pool.
        pool.options.max = 2;
        pool.options.connectionTimeoutMillis = 1_000;
        const playerId = crypto.randomUUID();
        const otherPlayerId = crypto.randomUUID();
        const suffix = crypto
            .randomUUID()
            .replace(/-/g, '')
            .replace(/[0-9]/g, (digit) => String.fromCharCode(103 + Number(digit)));
        const origin = `origin${suffix}`;
        const target = `target${suffix}`;
        const token: RichToken = { word: target, lemma: target, pos: 'NOUN' };
        const gameIds: string[] = [];
        const evaluationIds: string[] = [];
        try {
            // Two synthetic entries supply one legal click without changing existing dictionary rows.
            await db.insert(dictionary).values([
                {
                    word: origin,
                    lexicalEntries: [{ pos: 'noun', senses: [{ lexicalFields: { glosses: [token] }, children: [] }] }],
                },
                {
                    word: target,
                    lexicalEntries: [{ pos: 'noun', senses: [{ lexicalFields: { glosses: [] }, children: [] }] }],
                },
            ]);
            await db.insert(playerTable).values([{ id: playerId }, { id: otherPlayerId }]);
            const settings = {
                startWord: origin,
                targetWord: target,
                mode: 'regular' as const,
                lemmatise: true,
                aiHintsEnabled: false,
                exclusiveEntryLexicalFields: {},
                exclusiveSenseLexicalFields: { glosses: true as const },
                sharedLexicalFields: {},
            };
            // A mistyped link should behave like a missing race, without causing a database error.
            expect(await getPlayerRace('missing-game', playerId)).toBeUndefined();

            // Concurrent starts share an evaluation even when only one player requests hints.
            const readyBeforeStart = await countReadyEvaluations();
            const [game, repeated] = await Promise.all([
                createGame(playerId, settings),
                createGame(playerId, { ...settings, aiHintsEnabled: true }),
            ]);
            gameIds.push(game.id, repeated.id);
            evaluationIds.push(game.evaluationId);
            expect(repeated.evaluationId).toBe(game.evaluationId);
            expect(await countReadyEvaluations()).toBe(readyBeforeStart + 1);

            // Starting search must not consume any challenge's retry budget.
            expect(await processEvaluations(1, [game.evaluationId])).toBeNull();
            const [waiting] = await db.select().from(evaluationTable).where(eq(evaluationTable.id, game.evaluationId));
            expect(waiting.attempts).toBe(0);
            expect(waiting.leaseUntil).toBeNull();
            searchReady = true;

            // Neither another cookie nor a forged token can append to the owner's history.
            await expect(addRaceStep(game.id, otherPlayerId, token)).rejects.toThrow('not joined');
            const busyConnection = await pool.connect();
            try {
                await expect(addRaceStep(game.id, playerId, { ...token, lemma: origin })).rejects.toThrow(
                    'not a legal link'
                );
            } finally {
                busyConnection.release();
            }

            // Two tabs may try the same finishing move. Only one can advance the race.
            expect((await getPlayerRace(game.id, playerId))?.linkCount).toBe(0);
            const concurrent = await Promise.allSettled([
                addRaceStep(game.id, playerId, token),
                addRaceStep(game.id, playerId, token),
            ]);
            expect(concurrent.filter((result) => result.status === 'fulfilled')).toHaveLength(1);
            expect((await getPlayerRace(game.id, playerId))?.linkCount).toBe(1);
            await expect(addRaceStep(game.id, playerId, token)).rejects.toThrow('already complete');

            // Count committed races, even when they share a job. Only the winning tab finished one.
            const report = await metrics.registry.metrics();
            expect(report).toContain('wordrace_race_events_total{mode="regular",event="started"} 2');
            expect(report).toContain('wordrace_race_events_total{mode="regular",event="finished"} 1');
            expect(report).not.toContain(origin);
            expect(report).not.toContain(playerId);

            // Completion queues one evaluation per actual position, reusing the initial job.
            await queueRaceAnalysis(game.id, playerId);
            const positions = await db
                .select()
                .from(racePositionTable)
                .where(eq(racePositionTable.gameId, game.id))
                .orderBy(racePositionTable.moveNumber);
            evaluationIds.push(
                ...positions.flatMap((position) => (position.evaluationId ? [position.evaluationId] : []))
            );
            expect(positions.map((position) => position.moveNumber)).toEqual([0, 1]);
            expect(positions[0].evaluationId).toBe(game.evaluationId);
            // Restrict due work to fixture jobs so the fake peer cannot assess other players' challenges.
            for (const id of new Set(evaluationIds)) {
                await db
                    .update(evaluationTable)
                    .set({ nextAttemptAt: new Date(0) })
                    .where(eq(evaluationTable.id, id));
            }
            // An unexpired lease blocks work; an expired lease can be reclaimed.
            await db
                .update(evaluationTable)
                .set({ leaseUntil: new Date(Date.now() + 60_000) })
                .where(eq(evaluationTable.id, game.evaluationId));
            expect(await processEvaluations(1, [game.evaluationId])).toBe(0);
            await db
                .update(evaluationTable)
                .set({ leaseUntil: new Date(0) })
                .where(eq(evaluationTable.id, game.evaluationId));
            const fixtureIds = [...new Set(evaluationIds)];
            await Promise.all([
                processEvaluations(fixtureIds.length, fixtureIds),
                processEvaluations(fixtureIds.length, fixtureIds),
            ]);
            // Only the starting pair needs traversal; the final position is already at its target.
            expect(searchCalls).toBe(1);
            const [finish] = await db
                .select()
                .from(evaluationTable)
                .where(eq(evaluationTable.id, positions.at(-1)!.evaluationId!));
            expect(finish.distance).toBe(0);
            expect(finish.status).toBe('exact');
            expect(finish.stopReason).toBe('already_at_target');
            const records = await getDistanceRecords(readExplorationFilters({ word: origin }), playerId);
            expect(records).toHaveLength(1);
            expect(records[0].completedPlayers).toBe(1);
            expect(records[0].bestFinish).toBe(1);
            expect(records[0].distance).toBe(1);
            expect(Object.keys(records[0]).sort()).toEqual([
                'bestFinish',
                'completedPlayers',
                'definition',
                'distance',
                'id',
                'playedByYou',
            ]);
            // The final position has a verified distance of zero, but nobody
            // started a game there. It must not appear as a second public pair.
            expect(await getDistanceRecords(readExplorationFilters({ word: target }), playerId)).toHaveLength(1);
            expect(await getPersonalHistory(readExplorationFilters({ word: origin }), otherPlayerId)).toHaveLength(0);

            // Filtering applies to the complete saved history, with independently known ordering.
            await db
                .update(gameTable)
                .set({ createdAt: new Date(0) })
                .where(eq(gameTable.id, game.id));
            await db
                .update(gameTable)
                .set({ createdAt: new Date(1_000) })
                .where(eq(gameTable.id, repeated.id));
            expect(
                (await getPersonalHistory(readExplorationFilters({ word: origin, sort: 'recent' }), playerId))[0].game
                    .id
            ).toBe(repeated.id);
            expect(
                (await getPersonalHistory(readExplorationFilters({ word: origin, sort: 'moves' }), playerId))[0].game.id
            ).toBe(game.id);
            expect(
                await getPersonalHistory(readExplorationFilters({ word: origin, completed: '1' }), playerId)
            ).toHaveLength(1);
            expect(
                await getPersonalHistory(readExplorationFilters({ word: origin, mode: 'collide' }), playerId)
            ).toHaveLength(0);

            // A graph mismatch removes the proof, even when the response contains a route.
            responseGraphId = 'different-snapshot';
            await db
                .update(evaluationTable)
                .set({ status: 'pending', attempts: 0, stopReason: null, nextAttemptAt: new Date(0) })
                .where(eq(evaluationTable.id, game.evaluationId));
            await processEvaluations(1, [game.evaluationId]);
            const [mismatched] = await db
                .select()
                .from(evaluationTable)
                .where(eq(evaluationTable.id, game.evaluationId));
            expect(mismatched.status).toBe('route_found');
            expect(await getDistanceRecords(readExplorationFilters({ word: origin }), playerId)).toHaveLength(0);

            // A configuration mismatch is terminal for this saved declaration; do not repeat expensive searches.
            expect(await processEvaluations(1, [game.evaluationId])).toBe(0);

            // The solver owns correctness, but malformed scalar responses must not become records.
            responseGraphId = 'integration-snapshot';
            responseDistance = -1;
            await db
                .update(evaluationTable)
                .set({ status: 'pending', distance: null, attempts: 0, stopReason: null, nextAttemptAt: new Date(0) })
                .where(eq(evaluationTable.id, game.evaluationId));
            await processEvaluations(1, [game.evaluationId]);
            const [malformed] = await db
                .select()
                .from(evaluationTable)
                .where(eq(evaluationTable.id, game.evaluationId));
            expect(malformed.status).toBe('offline');
            expect(malformed.distance).toBeNull();

            // A valid answer for another dictionary and an invalid reply need different fixes.
            const requests = await metrics.registry.metrics();
            expect(requests).toContain('wordrace_distance_request_seconds_count{outcome="unconfirmed"} 1');
            expect(requests).toContain('wordrace_distance_request_seconds_count{outcome="error"} 1');

            // The first position is part of every race. Another player
            // with no positions in this race cannot renew its starting job.
            const { EVALUATION_MAX_ATTEMPTS } = await import('@/lib/evaluation-status');
            await db
                .update(evaluationTable)
                .set({ attempts: EVALUATION_MAX_ATTEMPTS, nextAttemptAt: new Date(0) })
                .where(eq(evaluationTable.id, game.evaluationId));
            await renewEvaluations(game.id, otherPlayerId);
            expect(await processEvaluations(1, [game.evaluationId])).toBe(0);
            await renewEvaluations(game.id, playerId);

            // A valid upper bound can be displayed privately without entering the exact-distance ranking.
            responseDistance = 3;
            responseStatus = 'route_found';
            expect(await processEvaluations(1, [game.evaluationId])).toBe(1);
            const [estimate] = await db.select().from(evaluationTable).where(eq(evaluationTable.id, game.evaluationId));
            expect(estimate.status).toBe('route_found');
            expect(estimate.distance).toBe(3);
            expect(await getDistanceRecords(readExplorationFilters({ word: origin }), playerId)).toHaveLength(0);

            // Continuing after a dictionary-version change preserves the route without certifying it.
            const { challengeForGame } = await import('@/lib/challenges');
            const [older] = await db
                .insert(evaluationTable)
                .values(challengeForGame(repeated, 'older-snapshot'))
                .returning();
            evaluationIds.push(older.id);
            await db.update(gameTable).set({ evaluationId: older.id }).where(eq(gameTable.id, repeated.id));

            await addRaceStep(repeated.id, playerId, token);
            expect((await getPlayerRace(repeated.id, playerId))?.found).toBe(true);
            expect((await getPlayerRace(repeated.id, playerId))?.dictionaryUnchanged).toBe(false);

            // Deletion hides an owned attempt immediately; Undo is cookie-scoped and single-use.
            const { deleteSavedGame, undoSavedGameDeletion, purgeDeletedGames } = await import('./history-deletion');
            const { HISTORY_UNDO_MILLISECONDS } = await import('@/lib/history-deletion');
            await expect(deleteSavedGame(game.id, otherPlayerId)).rejects.toThrow('no longer');
            const receipt = await deleteSavedGame(game.id, playerId);
            expect(await getPlayerRace(game.id, playerId)).toBeUndefined();
            expect(await getPersonalHistory(readExplorationFilters({ word: origin }), playerId)).toHaveLength(1);
            await expect(undoSavedGameDeletion(game.id, receipt.token, otherPlayerId)).rejects.toThrow('expired');
            await undoSavedGameDeletion(game.id, receipt.token, playerId);
            expect((await getPlayerRace(game.id, playerId))?.found).toBe(true);
            const newer = await deleteSavedGame(game.id, playerId);
            await expect(undoSavedGameDeletion(game.id, receipt.token, playerId)).rejects.toThrow('expired');
            await db
                .update(gamePlayerLink)
                .set({ deletedAt: new Date(Date.now() - HISTORY_UNDO_MILLISECONDS - 1) })
                .where(eq(gamePlayerLink.gameId, game.id));
            await expect(undoSavedGameDeletion(game.id, newer.token, playerId)).rejects.toThrow('expired');
            await purgeDeletedGames(gameIds);
            expect(await db.select().from(gameTable).where(eq(gameTable.id, game.id))).toHaveLength(0);

            // Purging one player's copy never removes another player's membership or shared game.
            const saved = await getPlayerRace(repeated.id, playerId);
            await db.insert(gamePlayerLink).values({
                gameId: repeated.id,
                playerId: otherPlayerId,
                startLinks: saved!.startLinks,
                targetLinks: saved!.targetLinks,
            });
            await deleteSavedGame(repeated.id, playerId);
            await db
                .update(gamePlayerLink)
                .set({ deletedAt: new Date(Date.now() - HISTORY_UNDO_MILLISECONDS - 1) })
                .where(and(eq(gamePlayerLink.gameId, repeated.id), eq(gamePlayerLink.playerId, playerId)));
            await purgeDeletedGames(gameIds);
            expect((await getPlayerRace(repeated.id, otherPlayerId))?.found).toBe(true);

            // Distinct rules can give the same pair different minima. The
            // longer minimum wins even when only the easier game has a finish.
            const easier = await createGame(playerId, settings);
            gameIds.push(easier.id);
            evaluationIds.push(easier.evaluationId);
            const harder = await createGame(otherPlayerId, { ...settings, lemmatise: false });
            gameIds.push(harder.id);
            evaluationIds.push(harder.evaluationId);
            await addRaceStep(easier.id, playerId, token);
            for (const [race, distance] of [
                [easier, 1],
                [harder, 3],
            ] as const) {
                await db
                    .update(evaluationTable)
                    .set({ status: 'exact', distance, graphId: 'integration-snapshot' })
                    .where(eq(evaluationTable.id, race.evaluationId));
            }
            const publicPair = readExplorationFilters({ word: origin });
            const grouped = await getDistanceRecords(publicPair, playerId);
            expect(grouped).toHaveLength(1);
            expect(grouped[0]).toMatchObject({
                distance: 3,
                bestFinish: null,
                completedPlayers: 0,
                playedByYou: false,
            });
            const variants = await getDistanceRecords({ ...publicPair, allRules: true }, playerId);
            expect(variants.map((row) => row.distance)).toEqual([3, 1]);

            // Filter before ranking. A hidden winner must not hide a matching alternative.
            for (const filter of [{ mine: true }, { completed: true }, { form: 'lemma' as const }]) {
                const matching = await getDistanceRecords({ ...publicPair, ...filter }, playerId);
                expect(matching).toHaveLength(1);
                expect(matching[0]).toMatchObject({ distance: 1, bestFinish: 1, playedByYou: true });
            }

            // The first visible game wins a tie, regardless of when its analysis ran.
            await db
                .update(gameTable)
                .set({ createdAt: new Date(0) })
                .where(eq(gameTable.id, easier.id));
            await db.update(evaluationTable).set({ distance: 1 }).where(eq(evaluationTable.id, harder.evaluationId));
            expect((await getDistanceRecords(publicPair, playerId))[0].id).toBe(easier.evaluationId);

            // Make the reverse direction playable. In Regular it earns its own
            // row. In Collide, both orders share the same finish statistics.
            const reverseToken = { ...token, word: origin, lemma: origin };
            await db
                .update(dictionary)
                .set({
                    lexicalEntries: [
                        { pos: 'noun', senses: [{ lexicalFields: { glosses: [reverseToken] }, children: [] }] },
                    ],
                })
                .where(eq(dictionary.word, target));
            const reversed = { ...settings, startWord: target, targetWord: origin };
            for (const choices of [
                reversed,
                { ...settings, mode: 'collide' },
                { ...reversed, mode: 'collide' },
            ] as const) {
                const attempt = await createGame(otherPlayerId, choices);
                gameIds.push(attempt.id);
                evaluationIds.push(attempt.evaluationId);
                await db
                    .update(evaluationTable)
                    .set({ status: 'exact', distance: 1, graphId: 'integration-snapshot' })
                    .where(eq(evaluationTable.id, attempt.evaluationId));
                if (choices.mode === 'collide' && choices.startWord === target) {
                    await addRaceStep(attempt.id, otherPlayerId, reverseToken);
                }
            }
            const bothModes = await getDistanceRecords(publicPair, playerId);
            expect(bothModes.filter((row) => row.definition.mode === 'regular')).toHaveLength(2);
            const collide = bothModes.filter((row) => row.definition.mode === 'collide');
            expect(collide).toHaveLength(1);
            expect(collide[0]).toMatchObject({ bestFinish: 1, completedPlayers: 1 });
        } finally {
            // Remove dependants before parents; never truncate, cascade or touch source dictionary tables.
            if (gameIds.length) {
                await db.delete(racePositionTable).where(inArray(racePositionTable.gameId, gameIds));
                await db.delete(gamePlayerLink).where(inArray(gamePlayerLink.gameId, gameIds));
                await db.delete(gameTable).where(inArray(gameTable.id, gameIds));
            }
            if (evaluationIds.length)
                await db.delete(evaluationTable).where(inArray(evaluationTable.id, evaluationIds));
            await db.delete(playerTable).where(inArray(playerTable.id, [playerId, otherPlayerId]));
            await db.delete(dictionary).where(inArray(dictionary.word, [origin, target]));
            search.stop(true);
            await pool.end();
        }
    }
);
