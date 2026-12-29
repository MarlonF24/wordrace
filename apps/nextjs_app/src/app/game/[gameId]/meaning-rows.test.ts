/** Check which meanings stay visible after a game hides the definitions. */
import { expect, test } from 'bun:test';
import type { GlossNode, RichToken } from '@/lib/db/dictionary/types';
import { meaningRows } from './meaning-rows';

const empty: GlossNode = { lexicalFields: {}, children: [] };
const bat: RichToken = { word: 'bat', lemma: 'bat', pos: 'NOUN' };
const synonym: GlossNode = { lexicalFields: { synonyms: [{ word: [bat] }] }, children: [] };

test('a link at meaning 12 separates two empty ranges and retains its original position', () => {
    const meanings = Array<GlossNode>(15).fill(empty);
    meanings[11] = synonym;

    // Indices start at zero. The page labels these rows 1–11, 12 and 13–15.
    expect(meaningRows(meanings)).toMatchObject([
        { kind: 'empty', index: 0, lastIndex: 10 },
        { kind: 'meaning', index: 11, sections: [{ key: 'synonyms', texts: [[bat]] }] },
        { kind: 'empty', index: 12, lastIndex: 14 },
    ]);
});

test('a child with an example keeps its parent visible even when the parent has no text', () => {
    const example: GlossNode = { lexicalFields: { examples: [{ text: ['A wooden bat.'] }] }, children: [] };
    const parent = { ...empty, children: [empty, empty, example] };

    // An entirely empty branch joins the adjacent gap. The next parent keeps
    // its own children, including the two empty siblings before the example.
    expect(meaningRows([empty, { ...empty, children: [empty] }, parent])).toMatchObject([
        { kind: 'empty', index: 0, lastIndex: 1 },
        { kind: 'meaning', index: 2, children: [
            { kind: 'empty', index: 0, lastIndex: 1 },
            { kind: 'meaning', index: 2, sections: [{ key: 'examples' }] },
        ] },
    ]);
});

test('missing properties and blank text leave no empty badges or expandable sections', () => {
    const blank: GlossNode = { lexicalFields: { glosses: [' '], examples: [{}, { text: [] }] }, children: [] };
    const definition: GlossNode = { lexicalFields: { glosses: ['A flying mammal.'] }, children: [] };
    expect(meaningRows([blank, definition])).toMatchObject([
        { kind: 'empty', index: 0, lastIndex: 0 },
        { kind: 'meaning', index: 1, glosses: ['A flying mammal.'] },
    ]);
});
