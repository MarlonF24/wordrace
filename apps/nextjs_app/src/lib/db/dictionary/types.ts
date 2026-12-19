import { type WinkPosTag, type WiktionaryPosTag } from '@/lib/part-of-speech';

export interface Linkage {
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

export type LinkageType = (typeof LINKAGE_TYPES)[number];

// lexical fields that exist both at entry and sense level
type RawSharedLexicalFields = Record<LinkageType, Linkage[]> & {};
export type RawSharedLexicalKey = keyof RawSharedLexicalFields;

//----------------------------------------
interface Example {
    text: string;
    ref: string;
    type: string;
}

// lexical fields that only exist at sense level
type RawExclusiveSenseLexicalFields = {
    glosses: string[];
    examples: Example[];
    links: [string, string][];
};
export type RawExclusiveSenseLexicalKey = keyof RawExclusiveSenseLexicalFields;

// all lexical fields on a sense
export type RawSenseLexicalFields = RawExclusiveSenseLexicalFields & RawSharedLexicalFields;
export type SenseLexicalKey = keyof RawSenseLexicalFields;

// Sense = default fields + exclusive sense lexical fields + shared lexical fields
export type RawSense = {
    id: string;
    senseid: string[];
} & Partial<RawSenseLexicalFields>;

// ----------------------------------------
export interface Category {
    kind: string;
    name: string;
}

export type Topic = {
    name: string;
};

// lexical fields that only exist at entry level
export type RawExclusiveEntryLexicalFields = {
    categories: Category[];
    topics: Topic[];
    etymology_text: string;
};
export type RawExclusiveEntryLexicalKey = keyof RawExclusiveEntryLexicalFields;

export type RawEntry = {
    word: string;
    pos: WiktionaryPosTag;
    senses: RawSense[];
} & Partial<RawExclusiveEntryLexicalFields> &
    Partial<RawSharedLexicalFields>;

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

export type SelectableExclusiveSenseLexicalKey = (typeof SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS)[number];
export type SelectableExclusiveEntryLexicalKey = (typeof SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS)[number];
export type SelectableSharedLexicalKey = (typeof SELECTABLE_SHARED_LEXICAL_KEYS)[number];

export const SELECTABLE_SENSE_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
] as const;
export type SelectableSenseLexicalKey = (typeof SELECTABLE_SENSE_LEXICAL_KEYS)[number];

export const SELECTABLE_ENTRY_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
] as const;
export type SelectableEntryLexicalKey = (typeof SELECTABLE_ENTRY_LEXICAL_KEYS)[number];

export const SELECTABLE_ENTRY_LEXICAL_KEYS_SET: ReadonlySet<SelectableEntryLexicalKey> = new Set(SELECTABLE_ENTRY_LEXICAL_KEYS);

export const SELECTABLE_LEXICAL_KEYS = [
    ...SELECTABLE_SHARED_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
    ...SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
] as const;
export type SelectableLexicalKey = (typeof SELECTABLE_LEXICAL_KEYS)[number];

/** A word in display text, with the information used to resolve a click. */
export type RichToken = {
    /** Base form assigned by the language model, such as "eat" for "eats". */
    l: string;
    /** Part of speech assigned in the surrounding text, such as NOUN or VERB. */
    p: WinkPosTag;
    /** Word as it appears in the source text, including its letter case. */
    w: string;
};

/** Display text made of clickable word tokens and literal text such as spaces or punctuation. */
export type RichText = (RichToken | string)[];

/** Remove one array layer so object-valued fields can share one field shape. */
type FlattenOneLevel<T> = T extends (infer Item)[] ? NonNullable<Item> : NonNullable<T>;

type RawSelectableLexicalFields = Pick<RawLexicalFields, SelectableLexicalKey>;

// Object fields are described once whether the source stores one object or an array of objects.
type FlatSelectableLexicalFields = {
    [K in keyof RawSelectableLexicalFields]: FlattenOneLevel<RawSelectableLexicalFields[K]>;
};

/** Keys whose selected values are objects or arrays of objects. */
export type FlatObjectSelectableLexicalKey = {
    [K in SelectableLexicalKey]: FlatSelectableLexicalFields[K] extends object ? K : never;
}[SelectableLexicalKey];

/** Object values for the selectable fields that contain displayable strings. */
export type FlatObjectSelectableLexicalFields = Pick<FlatSelectableLexicalFields, FlatObjectSelectableLexicalKey>;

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

export type SelectableSenseLexicalFields = {
    [K in SelectableSenseLexicalKey]: ProcessedLexicalField<K>;
};

/** One meaning in the definition tree. Fields shared with its parent are omitted. */
export type GlossNode = {
    children: GlossNode[];
    lexicalFields: Partial<SelectableSenseLexicalFields>;
};

export type EntryLexicalFields = {
    [K in SelectableEntryLexicalKey]: ProcessedLexicalField<K>;
};

/** A source entry for one part of speech, with its meanings and related fields. */
export type LexicalEntry = {
    pos: WiktionaryPosTag;
    senses: GlossNode[];
} & Partial<EntryLexicalFields>;

/** All processed entries grouped under one lowercase dictionary key. */
export type WordRecord = {
    word: string;
    lexicalEntries: LexicalEntry[];
};

export type SelectableLexicalFields = Pick<EntryLexicalFields, SelectableEntryLexicalKey> &
    Pick<SelectableSenseLexicalFields, SelectableExclusiveSenseLexicalKey>;

export type EntryKey = keyof WordRecord;
