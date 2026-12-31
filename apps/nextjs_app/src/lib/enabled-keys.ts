/**
 * Save the choices a player enables and send the same choices to search.
 *
 * The game checks individual keys, for example `fields.glosses`. Search
 * takes a list such as `["glosses"]`. Leave disabled keys out entirely.
 * A key with value false would still appear in the list sent to search.
 */
import type { DictionarySections } from './db/data/schema';

export type EnabledKeySet<Key extends string> = Partial<Record<Key, true>>;

/** Store each selected dictionary section or part of speech once. */
export function makeEnabledKeySet<Key extends string>(keys: readonly Key[]): EnabledKeySet<Key> {
    const selection: EnabledKeySet<Key> = {};
    for (const key of keys) selection[key] = true;
    return selection;
}

/** Collect the sections that can supply links or appear in the summary of a race.
 *
 * @param sections - Selections for whole entries, individual meanings and both.
 * @returns Each enabled section once, regardless of where it can appear.
 */
export function selectedDictionarySections(sections: DictionarySections) {
    return getEnabledKeys({
        ...sections.exclusiveEntryLexicalFields,
        ...sections.exclusiveSenseLexicalFields,
        ...sections.sharedLexicalFields,
    });
}

/** List the choices stored on a game for a route hint. */
export function getEnabledKeys<Key extends string>(selection: EnabledKeySet<Key>): Key[] {
    return Object.keys(selection) as Key[];
}
