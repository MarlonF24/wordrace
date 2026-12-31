/** Check whether the requested move appears in the text the player can see. */
import { expect, test } from 'bun:test';
import { isTokenInRecord } from './legal-move';
import type { RichToken, WordRecord } from './db/dictionary/types';

const token: RichToken = { word: 'eats', lemma: 'eat', pos: 'VERB' };
const record: WordRecord = {
    word: 'animal',
    lexicalEntries: [
        {
            pos: 'noun',
            senses: [{ lexicalFields: {}, children: [{ lexicalFields: { glosses: ['It ', token] }, children: [] }] }],
        },
    ],
};

test('a click must match the spelling, base form and part of speech of one displayed word', () => {
    expect(isTokenInRecord(record, token)).toBe(true);
    expect(isTokenInRecord(record, { ...token, lemma: 'win' })).toBe(false);
    expect(isTokenInRecord(record, { ...token, pos: 'NOUN' })).toBe(false);
    expect(isTokenInRecord(record, { ...token, word: 'cat' })).toBe(false);
});

test('entry sections are clickable but removed sections supply no legal moves', () => {
    const entry: WordRecord = {
        word: 'food',
        lexicalEntries: [{ pos: 'noun', senses: [], synonyms: [{ word: [token] }] }],
    };
    expect(isTokenInRecord(entry, token)).toBe(true);
    expect(isTokenInRecord({ word: 'food', lexicalEntries: [] }, token)).toBe(false);
});
test('a meaning can supply a move through an example even when definitions are hidden', () => {
    // The first item lacks the text property. The player can click the word in the next example.
    const sense = { lexicalFields: { examples: [{}, { text: ['It ', token] }] }, children: [] };
    const examples: WordRecord = { word: 'animal', lexicalEntries: [{ pos: 'noun', senses: [sense] }] };
    expect(isTokenInRecord(examples, token)).toBe(true);
});
