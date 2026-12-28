import { db } from './client';
import { DictionaryRecordError } from './errors';

import {
    type SelectableExclusiveEntryLexicalKey,
    type SelectableExclusiveSenseLexicalKey,
    type SelectableSharedLexicalKey,
    type WordRecord,
    type GlossNode,
    type SelectableSenseLexicalKey,
    type SelectableEntryLexicalKey,
    SELECTABLE_ENTRY_LEXICAL_KEYS_SET,
} from './types';

/**
 * Enabled dictionary-section keys serialized as an object, with true for selected
 * keys and no property for unselected keys. Like data/schema.ts EnabledKeySet, this is
 * a JSON representation of a set rather than a map of true/false choices.
 */
type LexicalFieldKeySet<T extends string> = {
    [K in T]?: true;
};

/**
 * Load a word record and keep only the dictionary sections selected for a game.
 *
 * A word can have several entries, each with a part of speech and a list of
 * meanings (senses). Filter fields such as synonyms or examples from both
 * levels. Keep the entry metadata and nested meanings in the returned record.
 * The stored record is unchanged.
 *
 * @param word - Dictionary key to look up; matching ignores letter case.
 * @param sharedLexicalFields - Sections shown on both entries and meanings.
 * @param exclusiveSenseLexicalFields - Sections shown only on meanings.
 * @param exclusiveEntryLexicalFields - Sections shown only on entries.
 * @returns The word record with unselected sections removed.
 * @throws DictionaryRecordError when the word is missing or none of the selected
 * fields are present. This checks field presence, not whether its value is empty.
 */
export async function getWordRecord(
    word: string,
    sharedLexicalFields: LexicalFieldKeySet<SelectableSharedLexicalKey> = {},
    exclusiveSenseLexicalFields: LexicalFieldKeySet<SelectableExclusiveSenseLexicalKey> = {},
    exclusiveEntryLexicalFields: LexicalFieldKeySet<SelectableExclusiveEntryLexicalKey> = {}
): Promise<WordRecord> {
    // The dictionary only contains lowercase words
    const queryWord = word.toLowerCase();

    const result = await db.query.dictionary.findFirst({
        columns: {
            word: true,
            lexicalEntries: true,
        },
        where: {
            word: queryWord,
        },
    });

    // A missing dictionary row is an expected public lookup failure.
    if (!result) {
        throw new DictionaryRecordError(
            `Word "${queryWord}" is not in the dictionary. Choose another word.`
        );
    }

    // Shared fields, such as synonyms, can appear on an entry or a single meaning.
    // Include them at both levels alongside the fields specific to each level.
    const selectedEntryLexicalFields = { ...sharedLexicalFields, ...exclusiveEntryLexicalFields };
    const selectedSenseLexicalFields = { ...sharedLexicalFields, ...exclusiveSenseLexicalFields };

    // Track selected-field presence across both source levels before accepting the record.
    let noEntryLexicalFieldsFound = true;
    let noSenseLexicalFieldsFound = true;

    // Keep metadata such as part of speech even when its entry has no selected fields.
    const filteredEntries = result.lexicalEntries.map((entry) => {
        const { senses, ...entryFields } = entry;

        const filteredEntryFields = Object.fromEntries(
            Object.entries(entryFields).filter(([key]) => {
                if (!(SELECTABLE_ENTRY_LEXICAL_KEYS_SET.has(key as SelectableEntryLexicalKey))) {
                    return true;
                } else if (key in selectedEntryLexicalFields) {
                    noEntryLexicalFieldsFound = false;
                    return true;
                }
                return false;
            })
        ) as typeof entryFields;

        const { rootNodes, foundSenseLexicalFields } = filterGlossNodeLexicalFields(senses, selectedSenseLexicalFields);

        noSenseLexicalFieldsFound = noSenseLexicalFieldsFound && foundSenseLexicalFields.size === 0;

        return {
            senses: rootNodes,
            ...filteredEntryFields,
        };
    });


    // Reject a record if no selected field was found anywhere in its entries or meanings.
    if (noEntryLexicalFieldsFound && noSenseLexicalFieldsFound) {
        throw new DictionaryRecordError(
            `Word "${queryWord}" has no content for the selected dictionary fields. Choose another word.`
        );
    }

    return { word: result.word, lexicalEntries: filteredEntries };
}
/**
 * Remove unselected fields from nested dictionary meanings.
 *
 * Keep the parent-child structure even if a meaning loses all of its fields.
 * A child can still contain a selected field, such as an example sentence.
 *
 * @param rootNodes - Top-level meanings from the freshly loaded record. Their
 * fields and their children's fields are modified in place.
 * @param senseLexicalFields - Fields to keep on each meaning.
 * @returns The same root nodes and the selected field names found anywhere below them.
 */
function filterGlossNodeLexicalFields(
    rootNodes: GlossNode[],
    senseLexicalFields: LexicalFieldKeySet<SelectableSenseLexicalKey>
): { rootNodes: GlossNode[]; foundSenseLexicalFields: Set<SelectableSenseLexicalKey> } {
    const nodesToProcess = [...rootNodes];
    const foundSenseLexicalFields = new Set<SelectableSenseLexicalKey>();

    // Visit every nested meaning; a selected field can occur at any depth.
    while (nodesToProcess.length > 0) {
        const node = nodesToProcess.pop()!;

        const cleanedLexicalFields = Object.fromEntries(
            Object.entries(node.lexicalFields).filter(([key]) => {
                const found = senseLexicalFields[key as SelectableSenseLexicalKey];
                if (found) foundSenseLexicalFields.add(key as SelectableSenseLexicalKey);
                return found;
            })
        );

        node.lexicalFields = cleanedLexicalFields;

        nodesToProcess.push(...node.children);
    }

    return { rootNodes, foundSenseLexicalFields };
}
