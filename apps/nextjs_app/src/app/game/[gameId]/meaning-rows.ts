/**
 * Prepare the sections a player selected for display. Keep the dictionary's
 * numbering so a synonym on meaning 12 still appears under 12 when the
 * first eleven meanings have no text to show.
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

/**
 * One meaning or a range of empty meanings under the same parent.
 * Both indices count from zero in the original list. An empty range
 * includes `lastIndex`, so indices 0 through 3 appear as “1–4”.
 */
export type MeaningRow =
    | { kind: 'empty'; index: number; lastIndex: number }
    | {
        kind: 'meaning';
        index: number;
        glosses?: RichText;
        sections: MeaningSection[];
        children: MeaningRow[];
    };

/** Ignore empty token lists and spacing left over when an item has no visible text. */
function hasText(tokens?: RichText): tokens is RichText {
    return !!tokens?.some(token => typeof token === 'string' ? token.trim() : token.word.trim());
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
    items: readonly Partial<Record<string, RichText>>[] = [],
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

/**
 * Group consecutive meanings that have no text in the selected sections.
 * A parent stays visible if any child or deeper meaning still has text.
 *
 * @param nodes - Meanings in dictionary order, with unselected sections removed.
 * @returns Rows for this level, with more specific meanings nested under
 * their parents. Each row keeps its original position in `nodes`.
 */
export function meaningRows(nodes: GlossNode[]): MeaningRow[] {
    const rows: MeaningRow[] = [];
    for (const [index, node] of nodes.entries()) {
        // A meaning can offer moves through examples or synonyms alone.
        const glosses = hasText(node.lexicalFields.glosses) ? node.lexicalFields.glosses : undefined;
        const sections: MeaningSection[] = [];
        for (const key of SELECTABLE_SENSE_LEXICAL_KEYS) {
            if (key === 'glosses' || !node.lexicalFields[key]) continue;
            const texts = sectionTexts(key, node.lexicalFields[key]);
            if (texts.length) sections.push({ key, texts });
        }

        // Check the whole branch before including it in an empty range.
        const children = meaningRows(node.children);
        if (glosses || sections.length || children.some(child => child.kind === 'meaning')) {
            rows.push({ kind: 'meaning', index, glosses, sections, children });
            continue;
        }

        // Extend a gap only when the previous meaning was also empty.
        // A visible meaning between two gaps keeps their ranges separate.
        const previous = rows.at(-1);
        if (previous?.kind === 'empty') previous.lastIndex = index;
        else rows.push({ kind: 'empty', index, lastIndex: index });
    }
    return rows;
}
