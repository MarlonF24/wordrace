/**
 * Wiktionary labels the entry as a whole. Wink describes each word in
 * the entry's text. A noun entry can contain verbs in its definition.
 * Only the Wink tag affects whether the player can click a particular word.
 */
export const WIKTIONARY_POS_TAGS = [
    'phrase',
    'adv_phrase',
    'suffix',
    'infix',
    'prep',
    'adv',
    'article',
    'prep_phrase',
    'contraction',
    'intj',
    'name',
    'pron',
    'postp',
    'adj',
    'circumfix',
    'num',
    'verb',
    'proverb',
    'conj',
    'affix',
    'noun',
    'punct',
    'symbol',
    'prefix',
    'character',
    'particle',
    'det',
    'interfix',
] as const;

/** Part of speech of a complete dictionary entry, such as `noun`. */
export type WiktionaryPosTag = (typeof WIKTIONARY_POS_TAGS)[number];

export const WIKTIONARY_POS_TAGS_SET: ReadonlySet<string> = new Set(WIKTIONARY_POS_TAGS);

/**
 * Parts of speech that Wink can assign to a word in context.
 * For example, “singing” can be a verb in “I love singing” and a noun in
 * “Singing is my hobby”. Both uses have the same spelling.
 *
 * Keep the order in sync with PostgreSQL and the Python graph exporter.
 * The search files use the position of each tag as part of a numeric code.
 * See https://winkjs.org/wink-nlp/part-of-speech.html for examples by tag.
 */
export const WINK_POS_TAGS = [
    'ADJ',
    'ADP',
    'ADV',
    'AUX',
    'CCONJ',
    'DET',
    'INTJ',
    'NOUN',
    'NUM',
    'PART',
    'PRON',
    'PROPN',
    'PUNCT',
    'SCONJ',
    'SYM',
    'VERB',
    'X',
    'SPACE',
] as const;

/**
 * Part of speech of one occurrence, such as `NOUN`. Stored in `RichToken.pos`.
 */
export type WinkPosTag = (typeof WINK_POS_TAGS)[number];

/** Names shown when explaining which words a player may click. */
export const WINK_POS_LABELS: Record<WinkPosTag, string> = {
    ADJ: 'Adjectives',
    ADP: 'Prepositions',
    ADV: 'Adverbs',
    AUX: 'Auxiliary verbs',
    CCONJ: 'Coordinating conjunctions',
    DET: 'Determiners',
    INTJ: 'Interjections',
    NOUN: 'Nouns',
    NUM: 'Numbers',
    PART: 'Particles',
    PRON: 'Pronouns',
    PROPN: 'Proper nouns',
    PUNCT: 'Punctuation',
    SCONJ: 'Subordinating conjunctions',
    SYM: 'Symbols',
    VERB: 'Verbs',
    X: 'Other words',
    SPACE: 'Whitespace',
};

export const WINK_POS_TAGS_SET: ReadonlySet<string> = new Set(WINK_POS_TAGS);

/**
 * Check that a tokenizer-produced string belongs to the supported Wink tag list.
 *
 * @param value - POS string to validate before saving or using a RichToken.
 * @returns True only for a WINK_POS_TAGS value, narrowing its TypeScript type.
 */
export function isWinkPosTag(value: string): value is WinkPosTag {
    return WINK_POS_TAGS_SET.has(value);
}
