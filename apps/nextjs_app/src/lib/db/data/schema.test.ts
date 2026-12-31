/** Check which parts of an earlier game can be reused when the player starts over. */
import { expect, test } from 'bun:test';
import { getGameSettings, hasSelectedSection, validateDictionarySections, type Game, type GameSettings } from './schema';

const choices = {
    startWord: 'dog',
    targetWord: 'cat',
    mode: 'collide',
    lemmatise: false,
    aiHintsEnabled: true,
    exclusiveEntryLexicalFields: {},
    exclusiveSenseLexicalFields: { glosses: true },
    sharedLexicalFields: { synonyms: true },
} satisfies GameSettings;

test('a replay keeps every choice and discards values assigned to the previous race', () => {
    // The browser can send a full saved row, including calculated sections and the old ID.
    const previousGame: Game = {
        ...choices,
        id: crypto.randomUUID(),
        evaluationId: crypto.randomUUID(),
        createdAt: new Date(0),
        availablePos: { NOUN: true },
        lexicalFields: { glosses: true, synonyms: true },
        entryLexicalFields: { glosses: true, synonyms: true },
        senseLexicalFields: { glosses: true, synonyms: true },
    };

    // An extra property must not turn into a database setting just because it was submitted.
    const submitted = { ...previousGame, unexpected: true };
    expect(getGameSettings(submitted)).toEqual(choices);
    expect(submitted.id).toBe(previousGame.id);
});

test('one section is enough even if it appears only on whole entries', () => {
    const empty = { ...choices, exclusiveSenseLexicalFields: {}, sharedLexicalFields: {} };
    expect(hasSelectedSection(empty)).toBe(false);
    expect(hasSelectedSection({ ...empty, exclusiveEntryLexicalFields: { categories: true } })).toBe(true);
});


test('false and unknown section keys cannot make search follow fields hidden by the page', () => {
    expect(() => validateDictionarySections(choices)).not.toThrow();
    const malformed = JSON.parse('{"exclusiveEntryLexicalFields":{},"exclusiveSenseLexicalFields":{"glosses":true,"examples":false},"sharedLexicalFields":{}}');
    expect(() => validateDictionarySections(malformed)).toThrow('Unselected sections');
    malformed.exclusiveSenseLexicalFields = { unknown: true };
    expect(() => validateDictionarySections(malformed)).toThrow('available checkboxes');
});

test('submitted choices must mean the same thing during word lookup and database storage', () => {
    // A forged text boolean is truthy in JavaScript but would be stored as false by PostgreSQL.
    const submitted = JSON.parse(JSON.stringify({ ...choices, lemmatise: 'false' }));
    expect(() => getGameSettings(submitted)).toThrow('word forms');
    submitted.lemmatise = false;
    submitted.mode = 'unknown';
    expect(() => getGameSettings(submitted)).toThrow('game mode');
});
