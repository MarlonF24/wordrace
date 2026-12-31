/**
 * Look up a word for the game and hide dictionary sections the player did
 * not select. Each query loads a fresh copy. Filtering that copy leaves
 * the complete dictionary available to games with different rules.
 */
import type { DictionarySections } from '../data/schema';
import type { EnabledKeySet } from '@/lib/enabled-keys';
import { eq } from 'drizzle-orm';
import { dictionary } from './schema';
import { db } from './client';
import { DictionaryRecordError } from './errors';
import {
    type WordRecord,
    type GlossNode,
    type SelectableSenseLexicalKey,
    SELECTABLE_ENTRY_LEXICAL_KEYS,
} from './types';

/**
 * Load a word record and keep only the dictionary sections selected for a game.
 *
 * A word can have several entries, each with a part of speech and a list of
 * meanings (senses). Filter fields such as synonyms or examples from both
 * levels. Keep the entry metadata and nested meanings in the returned record.
 * The stored record is unchanged.
 *
 * @param word - Dictionary key to look up; matching ignores letter case.
 * @param sections - The sections selected for the whole entry, each
 * individual meaning, or both. A game supplies all three groups.
 * @param options - Controls whether the entry must provide a section to play from.
 * @param options.reader - Defaults to the dictionary client. When a move already
 * holds a connection, pass its transaction to read both entries on that connection.
 * @param options.requireSelectedSection - Set to false for a finish word that
 * needs no further moves. The word must still exist in the dictionary.
 * @returns The word record with unselected sections removed.
 * @throws DictionaryRecordError if the word is missing or a required selection
 * has no matching field. An empty list still counts as a field.
 */
export async function getWordRecord(
    word: string,
    sections: DictionarySections,
    {
        requireSelectedSection = true,
        reader = db,
    }: {
        requireSelectedSection?: boolean;
        reader?: Pick<typeof db, 'select'>;
    } = {}
): Promise<WordRecord> {
    // The importer groups all spellings that have the same lowercase form.
    const queryWord = word.toLowerCase();
    const [result] = await reader
        .select({ word: dictionary.word, lexicalEntries: dictionary.lexicalEntries })
        .from(dictionary)
        .where(eq(dictionary.word, queryWord));

    // A missing dictionary row is an expected public lookup failure.
    if (!result) {
        throw new DictionaryRecordError(`Word "${queryWord}" is not in the dictionary. Choose another word.`);
    }

    // Shared fields, such as synonyms, can appear on an entry or a single meaning.
    // Include them at both levels alongside the fields specific to each level.
    const { sharedLexicalFields, exclusiveEntryLexicalFields, exclusiveSenseLexicalFields } = sections;
    const selectedEntryLexicalFields = { ...sharedLexicalFields, ...exclusiveEntryLexicalFields };
    const selectedSenseLexicalFields = { ...sharedLexicalFields, ...exclusiveSenseLexicalFields };

    // Keep an entry even when its only selected content is on a nested meaning.
    // Once we find a matching field, later entries cannot undo that match.
    let hasSelectedField = false;
    for (const entry of result.lexicalEntries) {
        // Only remove optional sections. The part of speech and meanings stay visible.
        for (const field of SELECTABLE_ENTRY_LEXICAL_KEYS) {
            if (!(field in entry)) continue;
            if (selectedEntryLexicalFields[field]) hasSelectedField = true;
            else delete entry[field];
        }

        // Every entry still needs filtering after the first match.
        if (filterMeanings(entry.senses, selectedSenseLexicalFields)) hasSelectedField = true;
    }

    // A selected field on any entry or nested meaning satisfies the requirement.
    if (requireSelectedSection && !hasSelectedField) {
        throw new DictionaryRecordError(
            `Word "${queryWord}" has no content for the selected dictionary fields. Choose another word or select different fields.`
        );
    }

    return result;
}

/**
 * Remove unselected fields from the loaded meanings in place.
 *
 * Keep a meaning even if all its fields are removed. A more specific meaning
 * below it may have a selected field, such as an example sentence.
 *
 * @param roots - Top-level meanings whose fields and descendants may change.
 * @param selectedFields - Sections to keep on each meaning.
 * @returns Whether any meaning contained a selected field, even an empty list.
 */
function filterMeanings(roots: GlossNode[], selectedFields: EnabledKeySet<SelectableSenseLexicalKey>): boolean {
    // Use a separate stack so visiting a meaning never removes it from the entry.
    const pending = [...roots];
    let hasSelectedField = false;
    while (pending.length) {
        const node = pending.pop()!;

        // Only the fields on this meaning are filtered. Its children remain connected.
        for (const field of Object.keys(node.lexicalFields) as SelectableSenseLexicalKey[]) {
            if (selectedFields[field]) hasSelectedField = true;
            else delete node.lexicalFields[field];
        }
        pending.push(...node.children);
    }
    return hasSelectedField;
}
