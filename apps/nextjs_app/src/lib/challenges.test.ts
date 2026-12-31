/** Check which changes let two games reuse the same search result. */
import { expect, test } from 'bun:test';
import { challengeForGame } from './challenges';
import type { ChallengeDefinition } from './db/data/schema';

const rules: ChallengeDefinition = {
    startWord: 'dog',
    targetWord: 'cat',
    mode: 'regular',
    lemmatise: true,
    exclusiveEntryLexicalFields: {},
    exclusiveSenseLexicalFields: { glosses: true },
    sharedLexicalFields: { synonyms: true, related: true },
    availablePos: { NOUN: true, VERB: true },
};

test('key order and hint visibility do not change a challenge identity', () => {
    const reordered = {
        ...rules,
        sharedLexicalFields: { related: true, synonyms: true },
        availablePos: { VERB: true, NOUN: true },
        aiHintsEnabled: true,
        id: 'private-game-id',
    } as const;
    expect(challengeForGame(reordered).definition).toEqual(rules);
});

test('word forms, direction, mode and allowed links change which routes are legal', () => {
    const initial = challengeForGame(rules);
    // The same words can have different links after a dictionary update.
    expect(challengeForGame(rules, 'dictionary-one')).not.toEqual(challengeForGame(rules, 'dictionary-two'));

    // Vary one choice at a time, keeping the dictionary version fixed.
    for (const different of [
        { ...rules, lemmatise: false },
        { ...rules, mode: 'collide' as const },
        { ...rules, startWord: rules.targetWord, targetWord: rules.startWord },
        { ...rules, availablePos: { NOUN: true } as const },
        { ...rules, sharedLexicalFields: { synonyms: true } as const },
    ])
        expect(challengeForGame(different)).not.toEqual(initial);
});
