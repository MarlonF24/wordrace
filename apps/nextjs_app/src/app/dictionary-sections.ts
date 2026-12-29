/** Use the same names for dictionary sections in the start form and during play. */
import type { SelectableLexicalKey } from '@/lib/db/dictionary/types';

/**
 * Explain each dictionary section beside its checkbox. Use examples
 * when the player may be unfamiliar with the name of the section.
 */
export const LEXICAL_KEY_DISPLAYS: Record<SelectableLexicalKey, { label: string; desc: string }> = {
    glosses: { label: 'Definitions', desc: 'Explanations of what the word means' },
    antonyms: { label: 'Antonyms', desc: 'Words with opposite meanings' },
    synonyms: { label: 'Synonyms', desc: 'Words with similar meanings' },
    hypernyms: { label: 'Hypernyms', desc: 'Words with more general meanings' },
    hyponyms: { label: 'Hyponyms', desc: 'Words with more specific meanings' },
    holonyms: { label: 'Holonyms', desc: 'Larger things that include this part, such as a car for a wheel' },
    meronyms: { label: 'Meronyms', desc: 'Parts of this thing, such as a wheel for a car' },
    derived: { label: 'Derived Words', desc: 'Words that are derived from the base word' },
    related: { label: 'Related Words', desc: 'Words listed as related in the dictionary' },
    categories: { label: 'Categories', desc: 'Categories or domains the word belongs to' },
    examples: { label: 'Examples', desc: 'Example sentences using the word' },
    coordinate_terms: { label: 'Coordinate Terms', desc: 'Other members of the same group, such as pears and apples' },
} as const;
