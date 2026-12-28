/**
 * Define the dictionary shapes used before import and during game rendering.
 *
 * A word record groups entries for one lowercase lookup key. An entry describes
 * one part of speech; a sense is one meaning within that entry. A lexical field
 * is a dictionary section such as definitions (glosses), examples, or synonyms.
 *
 * Raw types describe source JSON. Processed types replace printable strings with
 * RichText so the renderer can preserve text and decide which words are clickable.
 * The SELECTABLE_* lists identify sections exposed as game rules; they do not imply
 * that every entry contains those sections.
 */
import { type WinkPosTag, type WiktionaryPosTag } from '@/lib/part-of-speech';

/** A related term supplied in a source dictionary field such as synonyms. */
export interface Linkage {
    /**
     * Related term exactly as supplied by the source. It may contain spaces;
     * tokenization does not automatically make the entire phrase one playable move.
     */
    word: string; // may also be multiple words but called "word"
}

export const LINKAGE_TYPES = [
    'synonyms',
    'antonyms',
    'hypernyms',
    'hyponyms',
    'holonyms',
    'meronyms',

    'derived',
    'related',
    'coordinate_terms',
] as const;

/** Name of one source relation, such as synonyms or coordinate_terms. */
export type LinkageType = (typeof LINKAGE_TYPES)[number];

// lexical fields that exist both at entry and sense level
/**
 * Related-word lists that the source can attach to either an entry or a sense.
 * Each key in LinkageType identifies its own list; it is not inherited automatically.
 */
type RawSharedLexicalFields = Record<LinkageType, Linkage[]> & {};
/** Name of a raw relation field permitted on both entries and meanings. */
export type RawSharedLexicalKey = keyof RawSharedLexicalFields;

//----------------------------------------
/**
 * One source usage example. Only text is selected for game display by
 * OBJECT_FIELDS_TO_PRINT; reference and classification remain import metadata.
 */
interface Example {
    /** Example sentence or passage containing the dictionary word. */
    text: string;
    /** Source-provided reference for the quotation; not a playable text field. */
    ref: string;
    /** Source-provided classification of this example, not a game-mode value. */
    type: string;
}

// lexical fields that only exist at sense level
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

// all lexical fields on a sense
/** Source field shapes available on meanings: meaning-only fields plus shared relations. */
export type RawSenseLexicalFields = RawExclusiveSenseLexicalFields & RawSharedLexicalFields;
/** Name of any raw meaning field; broader than the selectable game field names. */
export type SenseLexicalKey = keyof RawSenseLexicalFields;

// Sense = default fields + exclusive sense lexical fields + shared lexical fields
/**
 * One meaning from the source export, before building the shared-definition tree.
 * Its dictionary fields are optional because a source meaning need not contain
 * examples, synonyms, or every other field.
 */
export type RawSense = {
    /** Meaning identifier supplied by the source export; not a game or player ID. */
    id: string;
    /** Additional meaning identifiers supplied by the source export. */
    senseid: string[];
} & Partial<RawSenseLexicalFields>;

// ----------------------------------------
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

// lexical fields that only exist at entry level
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

// ----------------------------
// ----------------------------

export const SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS = [
    'glosses',
    'examples',
] as const satisfies ReadonlyArray<RawExclusiveSenseLexicalKey>;

export const SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS_SET: ReadonlySet<SelectableExclusiveSenseLexicalKey> = new Set(
    SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS
);

export const SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS = [
    'categories',
    // "topics"
] as const satisfies ReadonlyArray<RawExclusiveEntryLexicalKey>;

export const SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS_SET: ReadonlySet<SelectableExclusiveEntryLexicalKey> = new Set(
    SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS
);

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
] as const satisfies ReadonlyArray<RawSharedLexicalKey>;

export const SELECTABLE_SHARED_LEXICAL_KEYS_SET: ReadonlySet<SelectableSharedLexicalKey> = new Set(
    SELECTABLE_SHARED_LEXICAL_KEYS
);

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

export const SELECTABLE_ENTRY_LEXICAL_KEYS_SET: ReadonlySet<SelectableEntryLexicalKey> = new Set(SELECTABLE_ENTRY_LEXICAL_KEYS);

export const SELECTABLE_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
] as const;
/** Section name accepted by game selections and search constraints, across both source levels. */
export type SelectableLexicalKey = (typeof SELECTABLE_LEXICAL_KEYS)[number];

/** A word in display text, with the information used to resolve a click. */
export type RichToken = {
    /** Base form assigned by the language model, such as "eat" for "eats". */
    lemma: string;
    /** Part of speech assigned in the surrounding text, such as NOUN or VERB. */
    pos: WinkPosTag;
    /** Word as it appears in the source text, including its letter case. */
    word: string;
};

/** Display text made of clickable word tokens and literal text such as spaces or punctuation. */
export type RichText = (RichToken | string)[];

/** Remove one array layer so object-valued fields can share one field shape. */
type FlattenOneLevel<T> = T extends (infer Item)[] ? NonNullable<Item> : NonNullable<T>;

/** Source value shapes for only the sections exposed as game options. */
type RawSelectableLexicalFields = Pick<RawLexicalFields, SelectableLexicalKey>;

// Object fields are described once whether the source stores one object or an array of objects.
/**
 * Describe one value of each selectable source field, removing one array layer.
 * For example, examples maps to Example rather than Example[]. No data is transformed here.
 */
type FlatSelectableLexicalFields = {
    [K in keyof RawSelectableLexicalFields]: FlattenOneLevel<RawSelectableLexicalFields[K]>;
};

/** Keys whose selected values are objects or arrays of objects. */
export type FlatObjectSelectableLexicalKey = {
    [K in SelectableLexicalKey]: FlatSelectableLexicalFields[K] extends object ? K : never;
}[SelectableLexicalKey];

/** Object values for the selectable fields that contain displayable strings. */
export type FlatObjectSelectableLexicalFields = Pick<FlatSelectableLexicalFields, FlatObjectSelectableLexicalKey>;

/**
 * Select property names of T whose values have type V.
 * For example, string-valued properties are eligible for OBJECT_FIELDS_TO_PRINT.
 */
type KeysOfValue<T, V> = {
    [K in keyof T]-?: T[K] extends V ? K : never;
}[keyof T];

/** String properties from each object that should appear in the game display. */
export const OBJECT_FIELDS_TO_PRINT: {
    [K in keyof FlatObjectSelectableLexicalFields]: readonly KeysOfValue<
        FlatObjectSelectableLexicalFields[K],
        string
    >[];
} = {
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
} as const;

/** Replace source strings with tokenized display text while preserving the data shape. */
type WithRichText<T> = T extends string
    ? RichText
    : T extends string[]
      ? RichText[]
      : T extends object
        ? { [K in keyof T]: WithRichText<T[K]> }
        : never;

/** Display shape for one configured object-valued dictionary field. */
export type ProcessedFlatObjectLexicalField<K extends FlatObjectSelectableLexicalKey> = {
    [P in (typeof OBJECT_FIELDS_TO_PRINT)[K][number]]: RichText;
};

/** Processed display shape for one selectable dictionary field. */
export type ProcessedLexicalField<K extends SelectableLexicalKey> = K extends FlatObjectSelectableLexicalKey
    ? RawLexicalFields[K] extends unknown[]
        ? ProcessedFlatObjectLexicalField<K>[]
        : ProcessedFlatObjectLexicalField<K>
    : K extends 'glosses'
      ? RichText // A meaning's definition path becomes one text, excluding text kept on its parent.
      : WithRichText<RawLexicalFields[K]>;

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
export type SelectableLexicalFields = Pick<EntryLexicalFields, SelectableEntryLexicalKey> &
    Pick<SelectableSenseLexicalFields, SelectableExclusiveSenseLexicalKey>;

/** Property name of WordRecord, such as word or lexicalEntries; not a lexical-section name. */
export type EntryKey = keyof WordRecord;
