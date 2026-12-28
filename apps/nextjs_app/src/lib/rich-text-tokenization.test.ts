/** Verify that whitespace stays literal and never becomes a selectable dictionary link. */
import { expect, test } from 'bun:test';
import { tokenizeToRichText } from './rich-text-tokenization';

test('newlines and tabs preserve display text without SPACE word tokens', () => {
    // Reconstruct the display while checking which elements can become all_links targets.
    const text = 'Apple\nworld\t!';
    const tokens = tokenizeToRichText(text);
    expect(tokens.map((token) => typeof token === 'string' ? token : token.word).join('')).toBe(text);
    expect(tokens.filter((token) => typeof token !== 'string').every((token) => token.pos !== 'SPACE')).toBe(true);

    // Keep the emitted JSON shape aligned with stored dictionary tokens and click handling.
    expect(tokenizeToRichText('eat')).toEqual([{ word: 'eat', lemma: 'eat', pos: 'VERB' }]);
});
