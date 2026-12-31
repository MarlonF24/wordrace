/**
 * Choose the dictionary text the page can show and the server can accept a click from.
 * Both callers pass entries with the player's unchecked sections already removed.
 */
import {
    OBJECT_FIELDS_TO_PRINT,
    SELECTABLE_SENSE_LEXICAL_KEYS,
    type FlatObjectSelectableLexicalKey,
    type GlossNode,
    type RichText,
    type SelectableSenseLexicalKey,
} from '@/lib/db/dictionary/types';

/** All printable items for one section of a meaning, such as its example sentences. */
export type MeaningSection = {
    key: Exclude<SelectableSenseLexicalKey, 'glosses'>;
    texts: RichText[];
};

/** Ignore empty token lists and spacing left over when an item has no visible text. */
function hasText(tokens?: RichText): tokens is RichText {
    return !!tokens?.some((token) => (typeof token === 'string' ? token.trim() : token.word.trim()));
}

/**
 * Collect the text to show for each item in a dictionary section.
 *
 * @param section - Determines which properties to read. A synonym supplies
 * `word` and an example sentence supplies `text`.
 * @param items - Items from that section on a whole entry or a single meaning.
 * @returns Nonblank values in dictionary order. Missing properties and
 * missing sections contribute no text.
 */
export function sectionTexts(
    section: FlatObjectSelectableLexicalKey,
    items: readonly Partial<Record<string, RichText>>[] = []
): RichText[] {
    // The importer and the page share this list so that both use the same
    // parts of each item, even if the dictionary supplies other properties.
    const texts: RichText[] = [];
    for (const item of items) {
        for (const property of OBJECT_FIELDS_TO_PRINT[section]) {
            const tokens = item[property];
            if (hasText(tokens)) texts.push(tokens);
        }
    }
    return texts;
}

/** Read one meaning without visiting its more specific child meanings.
 *
 * @param node - A meaning with only the sections selected for this game.
 * @returns Its definition, if visible, and the other sections that have text.
 * A meaning can offer moves through examples or synonyms even with definitions hidden.
 */
export function meaningContent(node: GlossNode) {
    // A definition is a single piece of text. Other sections can each contain many items.
    const fields = node.lexicalFields;
    const glosses = hasText(fields.glosses) ? fields.glosses : undefined;
    const sections: MeaningSection[] = [];
    for (const key of SELECTABLE_SENSE_LEXICAL_KEYS) {
        if (key === 'glosses' || !fields[key]) continue;
        const texts = sectionTexts(key, fields[key]);
        if (texts.length) sections.push({ key, texts });
    }
    return { glosses, sections };
}
