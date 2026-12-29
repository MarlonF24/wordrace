/** Check how dictionary text becomes a tree of meanings that the game can display. */
import { expect, test } from 'bun:test';
import { processRawEntry, processSenses } from './seed';
import type { RawSense, RichText } from './types';

/** Return the text a player sees, including spaces between words. */
function displayedText(text?: RichText) {
    return text?.map((part) => typeof part === 'string' ? part : part.word).join('');
}

test('child meanings show only the definition and synonyms added by the child', () => {
    // The source repeats the parent's words and synonyms in a more specific meaning.
    const parent: RawSense = { id: '1', senseid: [], glosses: ['a tool'], synonyms: [{ word: 'instrument' }] };
    const entry = processRawEntry({
        word: 'blade',
        pos: 'noun',
        senses: [parent, {
            id: '2',
            senseid: [],
            glosses: ['a tool', 'for cutting'],
            synonyms: [{ word: 'instrument' }, { word: 'knife' }],
        }],
    });

    // The game renders both levels, so repeating the parent's text here would show it twice.
    const [root] = entry.senses;
    expect(displayedText(root.lexicalFields.glosses)).toBe('a tool');
    const child = root.children[0].lexicalFields;
    expect(displayedText(child.glosses)).toBe('for cutting');
    expect(child.synonyms?.map((item) => displayedText(item.word))).toEqual(['knife']);
});

test('a meaning may omit its definition list but an explicit empty list is invalid', () => {
    const meaning = { id: '1', senseid: [] };
    expect(processSenses([meaning])[0].lexicalFields.glosses).toBeUndefined();
    expect(() => processSenses([{ ...meaning, glosses: [] }])).toThrow('at least one gloss');
});

test('examples keep the quoted text and leave the citation out of the game', () => {
    // All three source properties are strings, but only the sentence can contain moves.
    const [meaning] = processSenses([{
        examples: [{ text: 'She eats fruit.', ref: 'Source', type: 'quotation' }],
    }]);
    const example = meaning.lexicalFields.examples?.[0];
    expect(Object.keys(example ?? {})).toEqual(['text']);
    expect(displayedText(example?.text)).toBe('She eats fruit.');
    expect(example?.text).toContainEqual({ word: 'eats', lemma: 'eat', pos: 'VERB' });
});
