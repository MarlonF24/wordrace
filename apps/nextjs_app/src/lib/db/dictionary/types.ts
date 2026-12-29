/**
 * Describe a dictionary entry before and after WordRace prepares it for display.
 *
 * One spelling can have several entries. For example, “run” can be a noun or
 * a verb. Each entry has one part of speech and can have several meanings
 * (senses). A dictionary section (lexical field) can belong to a whole entry
 * or just one meaning. Synonyms can occur in either place.
 *
 * `RawEntry` describes the JSON from Kaikki. `WordRecord` groups the converted
 * entries for one lowercase spelling. Its text mixes literal strings with
 * `RichToken` objects so the game can turn eligible words into buttons.
 * The SELECTABLE lists tell the form which sections a player may choose.
 */
import { type WinkPosTag, type WiktionaryPosTag } from '@/lib/part-of-speech';

/** A related term supplied in a source dictionary field such as synonyms. */
export interface Linkage {
    /**
     * Related term exactly as supplied by the source. It may contain spaces;
     * tokenization does not automatically make the entire phrase one playable move.
     */
    word: string;
}

/** Each section of related words can appear on a whole entry or a single
 * meaning. Both positions use lists of the same kind of item. */
type RawSharedLexicalFields = Record<SelectableSharedLexicalKey, Linkage[]>;

/** One usage example. The game keeps the sentence and leaves the citation in the raw entry. */
interface Example {
    /** Example sentence or passage containing the dictionary word. */
    text: string;
    /** Source-provided reference for the quotation; not a playable text field. */
    ref: string;
    /** Source-provided classification of this example, not a game-mode value. */
    type: string;
}

/** Source dictionary sections that occur on individual meanings, not whole entries. */
type RawExclusiveSenseLexicalFields = {
    /**
     * Definition strings ordered from a more general meaning toward a specific one.
     * processSenses groups shared prefixes into the GlossNode tree.
     */
    glosses: string[];
    /** Usage examples associated with this meaning; game rendering uses their text. */
    examples: Example[];
    /**
     * Source-export link pairs retained in the raw shape. This field is not among
     * the selectable game sections; these pairs are not the generated allLinks index.
     */
    links: [string, string][];
};
/** Name of a raw field defined only for one meaning, including unselectable source metadata. */
export type RawExclusiveSenseLexicalKey = keyof RawExclusiveSenseLexicalFields;

/** Source field shapes available on meanings: meaning-only fields plus shared relations. */
export type RawSenseLexicalFields = RawExclusiveSenseLexicalFields & RawSharedLexicalFields;

/**
 * One meaning from the source export, before building the shared-definition tree.
 * Its dictionary fields are optional because a source meaning need not contain
 * examples, synonyms, or every other field.
 */
export type RawSense = {
    /** Source identifier, when the export provides one. The importer groups meanings by their order. */
    id?: string;
    /** Additional meaning identifiers supplied by the source export. */
    senseid?: string[];
} & Partial<RawSenseLexicalFields>;

/** Source metadata naming a subject/category associated with an entry. */
export interface Category {
    /** Source category classification. The game selects name for display instead. */
    kind: string;
    /** Category label whose words can be tokenized for game display. */
    name: string;
}

/**
 * A named source topic; topics are represented in raw data but not enabled by
 * the current SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS list.
 */
export type Topic = {
    /** Topic label supplied by the dictionary export. */
    name: string;
};

/** Source sections attached to an entire entry rather than a single meaning. */
export type RawExclusiveEntryLexicalFields = {
    /** Category metadata shared by the entry's meanings. */
    categories: Category[];
    /** Topic metadata retained in the source shape; not currently selectable. */
    topics: Topic[];
    /** Plain source text describing the word's origin; not currently selectable. */
    etymology_text: string;
};
/** Name of a source section attached to an entire entry, not an individual meaning. */
export type RawExclusiveEntryLexicalKey = keyof RawExclusiveEntryLexicalFields;

/**
 * One source entry: a spelling, its source part of speech, and its meanings.
 * Several entries for the same lowercase spelling become one processed WordRecord.
 */
export type RawEntry = {
    /** Source spelling used to group entries under a lowercase dictionary key. */
    word: string;
    /**
     * Wiktionary's entry-level part of speech. This differs from RichToken.pos,
     * which Wink assigns to a particular occurrence in surrounding text.
     */
    pos: WiktionaryPosTag;
    /** Source meanings processed into nested GlossNode objects during import. */
    senses: RawSense[];
} & Partial<RawExclusiveEntryLexicalFields> &
    Partial<RawSharedLexicalFields>;

/**
 * Union of possible source-section fields across entries and meanings.
 * Use the SELECTABLE_* types when a field must be available as a game option.
 */
export type RawLexicalFields = RawExclusiveEntryLexicalFields & RawExclusiveSenseLexicalFields & RawSharedLexicalFields;

/** Sections the game can show for an individual meaning. */
export const SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS = [
    'glosses',
    'examples',
] as const satisfies ReadonlyArray<RawExclusiveSenseLexicalKey>;

/** Sections that belong to an entire entry, regardless of which meaning is shown. */
export const SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS = [
    'categories',
] as const satisfies ReadonlyArray<RawExclusiveEntryLexicalKey>;

/** Sections that can occur on a whole entry or on one meaning. The order
 * here also determines the first section IDs in the exported graph. */
export const SELECTABLE_SHARED_LEXICAL_KEYS = [
    'antonyms',
    'synonyms',
    'hypernyms',
    'hyponyms',
    'holonyms',
    'meronyms',
    'derived',
    'related',
    'coordinate_terms',
] as const;

/** Meaning-only section name exposed as a game option: glosses or examples. */
export type SelectableExclusiveSenseLexicalKey = (typeof SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS)[number];
/** Entry-only section name exposed as a game option, currently categories. */
export type SelectableExclusiveEntryLexicalKey = (typeof SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS)[number];
/** Related-word section name exposed at both entry and meaning levels. */
export type SelectableSharedLexicalKey = (typeof SELECTABLE_SHARED_LEXICAL_KEYS)[number];

export const SELECTABLE_SENSE_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
] as const;
/** Any section that a game may display on a meaning: shared relations or meaning-only fields. */
export type SelectableSenseLexicalKey = (typeof SELECTABLE_SENSE_LEXICAL_KEYS)[number];

export const SELECTABLE_ENTRY_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
] as const;
/** Any section that a game may display on an entry: shared relations or entry-only fields. */
export type SelectableEntryLexicalKey = (typeof SELECTABLE_ENTRY_LEXICAL_KEYS)[number];

export const SELECTABLE_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
] as const;
/** Section name accepted by game selections and search constraints, across both source levels. */
export type SelectableLexicalKey = (typeof SELECTABLE_LEXICAL_KEYS)[number];

/** A word in display text, with the information used to resolve a click. */
export type RichToken = {
    /** Dictionary form that Wink assigns in this sentence, such as "eat" for "eats". */
    lemma: string;
    /** Part of speech assigned in the surrounding text, such as NOUN or VERB. */
    pos: WinkPosTag;
    /** Word as it appears in the source text, including its letter case. */
    word: string;
};

/** A sequence in reading order. Strings are displayed as written. The game
 * checks each RichToken against its rules before making it a button. */
export type RichText = (RichToken | string)[];

/**
 * The source lists definitions as strings. Each other selectable section
 * contains objects such as `{ word: "pet" }` or `{ text: "She eats fruit." }`.
 * The importer handles definitions separately because they form a tree.
 */
export type FlatObjectSelectableLexicalKey = Exclude<SelectableLexicalKey, 'glosses'>;

/** The type of one source item, such as Example for the examples section. */
export type FlatObjectSelectableLexicalFields = {
    [K in FlatObjectSelectableLexicalKey]: RawLexicalFields[K][number];
};

/**
 * Select property names of T whose values have type V.
 * For example, string-valued properties are eligible for OBJECT_FIELDS_TO_PRINT.
 */
type KeysOfValue<T, V> = {
    [K in keyof T]-?: T[K] extends V ? K : never;
}[keyof T];

/** Each section names the string properties that become clickable text.
 * For example, an example sentence keeps its text and drops the citation.
 * Both the importer and the page read this list. */
export const OBJECT_FIELDS_TO_PRINT = {
    antonyms: ['word'],
    synonyms: ['word'],
    hypernyms: ['word'],
    hyponyms: ['word'],
    holonyms: ['word'],
    meronyms: ['word'],
    derived: ['word'],
    related: ['word'],
    examples: ['text'],
    categories: ['name'],
    coordinate_terms: ['word'],
} as const satisfies {
    [K in FlatObjectSelectableLexicalKey]: readonly KeysOfValue<FlatObjectSelectableLexicalFields[K], string>[];
};

/** A source item after the importer converts its display properties to RichText.
 * A missing property stays absent, even when the item itself is present. */
export type ProcessedFlatObjectLexicalField<K extends FlatObjectSelectableLexicalKey> = {
    [P in (typeof OBJECT_FIELDS_TO_PRINT)[K][number]]?: RichText;
};

/** A definition is one piece of text. Other sections are lists of items. */
export type ProcessedLexicalField<K extends SelectableLexicalKey> = K extends FlatObjectSelectableLexicalKey
    ? ProcessedFlatObjectLexicalField<K>[]
    : RichText;

/**
 * Processed section values that may appear on one meaning.
 * GlossNode uses Partial because a particular meaning can omit any of these fields.
 */
export type SelectableSenseLexicalFields = {
    [K in SelectableSenseLexicalKey]: ProcessedLexicalField<K>;
};

/**
 * One node in the tree of definitions shared by an entry's meanings.
 *
 * The importer attaches meanings using source order and definition-path depth,
 * then retains only the child's text beyond its parent's prefix. For example,
 * source paths ["a tool"], ["a tool", "for cutting"], and ["a tool", "for digging"]
 * produce a parent for "a tool" with two children. Missing parent paths are kept
 * as independent roots rather than inferred from matching text.
 */
export type GlossNode = {
    /**
     * More specific meanings continuing this node's definition. An empty list
     * marks a leaf; children remain present even when selected fields are filtered out.
     */
    children: GlossNode[];
    /**
     * Only the fields stored at this meaning, excluding information kept on its
     * parent. glosses contains one RichText definition segment; other fields follow
     * ProcessedLexicalField. A game lookup removes unselected fields in memory.
     */
    lexicalFields: Partial<SelectableSenseLexicalFields>;
};

/** Processed section values that can be stored on an entry, shared by its meanings. */
export type EntryLexicalFields = {
    [K in SelectableEntryLexicalKey]: ProcessedLexicalField<K>;
};

/**
 * Processed dictionary entry for one source part of speech.
 * Optional entry fields such as synonyms follow EntryLexicalFields; individual
 * meanings may contain their own fields as well.
 */
export type LexicalEntry = {
    /**
     * Part of speech of the source entry, used to label groups of meanings.
     * Click restrictions instead use each displayed RichToken.pos.
     */
    pos: WiktionaryPosTag;
    /**
     * Root nodes of this entry's shared-definition tree. Follow GlossNode.children
     * for nested meanings; the list can be empty.
     */
    senses: GlossNode[];
} & Partial<EntryLexicalFields>;

/**
 * All processed entries for one dictionary lookup key.
 * The same shape is used for complete stored records and for records filtered to
 * a game's selected sections. Filtering does not rewrite the stored dictionary.
 */
export type WordRecord = {
    /** Lowercase dictionary key used for the lookup and display record identity. */
    word: string;
    /**
     * Entries for this spelling, potentially with different source parts of speech.
     * Their selected section values and nested meanings provide the game display.
     */
    lexicalEntries: LexicalEntry[];
};

/**
 * Combined section-value types used by renderers that handle both entry and
 * meaning fields. Actual records still preserve the distinction between those levels.
 */
export type SelectableLexicalFields = {
    [K in SelectableLexicalKey]: ProcessedLexicalField<K>;
};
