/** Check that a submitted click appears in the dictionary text available to this player. */
import { SELECTABLE_ENTRY_LEXICAL_KEYS, type RichToken, type RichText, type WordRecord } from './db/dictionary/types';
import { meaningContent, sectionTexts } from './dictionary-text';

/**
 * Find the exact word the browser says the player clicked.
 *
 * @param record - Current entry after removing sections the player left unchecked.
 * @param token - Spelling, base form and part of speech submitted by the browser.
 * @returns True if all three match the same displayed word. The caller still checks
 * which parts of speech are allowed and whether the destination exists.
 */
export function isTokenInRecord(record: WordRecord, token: RichToken): boolean {
    // A server action can receive malformed input even when its callers use TypeScript.
    if (!token || typeof token.word !== 'string' || typeof token.lemma !== 'string' || typeof token.pos !== 'string')
        return false;

    // Two occurrences of "saw" can lead to different words. A noun can lead to
    // "saw" and a verb to "see". A spelling match alone would allow the wrong click.
    const containsToken = (text: RichText) =>
        text.some(
            (saved) =>
                typeof saved !== 'string' &&
                saved.word === token.word &&
                saved.lemma === token.lemma &&
                saved.pos === token.pos
        );

    for (const entry of record.lexicalEntries) {
        // Whole-entry sections have their own tabs and can supply moves even without meanings.
        for (const field of SELECTABLE_ENTRY_LEXICAL_KEYS) {
            if (sectionTexts(field, entry[field]).some(containsToken)) return true;
        }

        // A nested meaning can have visible text even when its parent is empty.
        const pending = [...entry.senses];
        while (pending.length) {
            const sense = pending.pop()!;
            const { glosses, sections } = meaningContent(sense);
            if (glosses && containsToken(glosses)) return true;
            if (sections.some(({ texts }) => texts.some(containsToken))) return true;
            pending.push(...sense.children);
        }
    }
    return false;
}
