/** Share a distance calculation across games and positions with the same legal moves. */
import { and, eq } from 'drizzle-orm';
import { SETTINGS } from '@/settings';
import type { db } from './db/data/client';
import { evaluationTable, type ChallengeDefinition } from './db/data/schema';

/**
 * Select the fields that a distance calculation needs.
 *
 * @param game - Current words and rules. A saved game also includes display
 * settings and IDs that must stay out of public challenge descriptions.
 * @param expectedGraphId - Dictionary version saved at the start of this race.
 * New races use the version configured on the server.
 * @returns The public challenge and the dictionary version its answer applies to.
 */
export function challengeForGame(game: ChallengeDefinition, expectedGraphId = SETTINGS.dictionaryGraphId) {
    // Records expose this object to other players. Include only the search inputs.
    const definition: ChallengeDefinition = {
        startWord: game.startWord,
        targetWord: game.targetWord,
        mode: game.mode,
        lemmatise: game.lemmatise,
        exclusiveEntryLexicalFields: game.exclusiveEntryLexicalFields,
        exclusiveSenseLexicalFields: game.exclusiveSenseLexicalFields,
        sharedLexicalFields: game.sharedLexicalFields,
        availablePos: game.availablePos,
    };
    return { definition, expectedGraphId };
}

/**
 * Find the shared evaluation for a race position or queue a new one.
 *
 * @param transaction - The transaction that will attach the ID to the game or position.
 * @param challenge - Words, rules and dictionary version from challengeForGame.
 * @returns The saved ID. Reusing an evaluation leaves its answer and retry schedule intact.
 * @throws Database errors propagate so the caller can roll back both writes.
 */
export async function ensureEvaluation(
    transaction: Pick<typeof db, 'insert' | 'select'>,
    challenge: ReturnType<typeof challengeForGame>
): Promise<string> {
    // The unique constraint also covers two players starting the same race at once.
    const [created] = await transaction
        .insert(evaluationTable)
        .values(challenge)
        .onConflictDoNothing()
        .returning({ id: evaluationTable.id });
    if (created) return created.id;

    // A competing insert may have committed while our insert waited. A separate
    // statement can see the saved row without updating it or disturbing the worker.
    const [existing] = await transaction
        .select({ id: evaluationTable.id })
        .from(evaluationTable)
        .where(
            and(
                eq(evaluationTable.expectedGraphId, challenge.expectedGraphId),
                eq(evaluationTable.definition, challenge.definition)
            )
        );
    return existing.id;
}
