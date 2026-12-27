/** Verify that whitespace stays literal and never becomes a selectable dictionary link. */
import { expect, test } from 'bun:test';
import { tokenizeToRichText } from './lemmatisation';

test('newlines and tabs preserve display text without SPACE word tokens', () => {
    // Reconstruct the display while checking which elements can become all_links targets.
    const text = 'Apple\nworld\t!';
    const tokens = tokenizeToRichText(text);
    expect(tokens.map((token) => typeof token === 'string' ? token : token.w).join('')).toBe(text);
    expect(tokens.filter((token) => typeof token !== 'string').every((token) => token.p !== 'SPACE')).toBe(true);
});
