/**
 * Store dictionary entries in three stages.
 *
 * The importer saves each line of the source file in `dictionaryRaw`.
 * The rebuild groups entries by spelling in `dictionary`. PostgreSQL
 * extracts the links that search can follow from the text in each row.
 * Finally, `words` lists the spellings used for graph export and word vectors.
 */
import * as pgCore from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';

import {
    type RawEntry,
    type WordRecord,
    SELECTABLE_LEXICAL_KEYS,
} from './types';
import { WIKTIONARY_POS_TAGS, WINK_POS_TAGS } from '@/lib/part-of-speech';
import { SETTINGS } from '@/settings';

// Keep dictionary tables separate from games unless both use the public schema.
const schemaName = SETTINGS.dictSchema;

export const schema = schemaName !== 'public' ? pgCore.snakeCase.schema(schemaName) : undefined;
const defineTable = (schema ? schema.table : pgCore.snakeCase.table) as pgCore.PgTableFn<string | undefined>;

// The Python exporter uses the order of these choices to number dictionary sections.
export const selectableLexicalKeysEnum = schema
    ? schema.enum('selectable_lexical_key', SELECTABLE_LEXICAL_KEYS)
    : pgCore.pgEnum('selectable_lexical_key', SELECTABLE_LEXICAL_KEYS);

export const wiktionaryPosTagsEnum = schema
    ? schema.enum('wiktionary_pos_tag', WIKTIONARY_POS_TAGS)
    : pgCore.pgEnum('wiktionary_pos_tag', WIKTIONARY_POS_TAGS);

export const winkPosTagsEnum = schema
    ? schema.enum('wink_pos_tag', WINK_POS_TAGS)
    : pgCore.pgEnum('wink_pos_tag', WINK_POS_TAGS);

/**
 * The dictionary stores these labels inside JSON. Drizzle needs columns
 * that use the three enum types to include them in generated migrations.
 * The game does not need rows in this table.
 */
export const dummyTable = defineTable(
    'dummy_table',
    {
        /** One dictionary-section enum value, retaining that enum in the migration schema. */
        selectableLexicalKeysDummy: selectableLexicalKeysEnum().notNull(),
        /** One source-entry POS value; separate from contextual Wink token tags. */
        wiktionaryPosTagsDummy: wiktionaryPosTagsEnum().notNull(),
        /** One contextual token POS value used by game click rules and graph filtering. */
        winkPosTagsDummy: winkPosTagsEnum().notNull(),
    },
    (table) => [
        pgCore.primaryKey({
            columns: [
                table.selectableLexicalKeysDummy,
                table.wiktionaryPosTagsDummy,
                table.winkPosTagsDummy,
            ],
        }),
    ]
);

/** Unprocessed source records used by seed.ts to rebuild the playable dictionary. */
export const dictionaryRaw = defineTable('dictionary_raw', {
    /** Generated import-row identifier. It is not a word ID or graph vertex ID. */
    id: pgCore.integer().primaryKey().generatedAlwaysAsIdentity(),
    /** One source RawEntry JSON object, before text tokenization and sense grouping. */
    raw_data: pgCore.jsonb().notNull().$type<RawEntry>(),
});

const dictionaryTableName = 'dictionary';

// Drizzle compares this expression with the migration snapshot as text.
// Reindenting the SQL alone can make it propose rebuilding all_links.
const linksFromEntryText = sql`${sql.identifier(schemaName)}.flatten_lexical_blob_mapped(
            lexical_entries,
            ARRAY[${sql.join(
                SELECTABLE_LEXICAL_KEYS.map((key) => sql.raw(`'${key}'`)),
                sql`, `
            )}]::text[]
        )`;

/**
 * The game looks up one record per lowercase spelling. For example, the
 * record for “run” can include separate entries for the noun and verb.
 */
export const dictionary = defineTable(
    dictionaryTableName,
    {
        /** Lowercase lookup key. The database enforces lowercase spelling. */
        word: pgCore.text().primaryKey().notNull(),
        /**
         * Each entry groups its meanings into a tree. The game filters a copy
         * of these entries before showing the sections selected for a race.
         */
        lexicalEntries: pgCore.jsonb().notNull().$type<WordRecord['lexicalEntries']>(),
        /**
         * PostgreSQL lists the words someone could click in each section.
         * For “She eats fruit.” in a definition, `allLinks.word.glosses.VERB`
         * includes “eats” and `allLinks.lemma.glosses.VERB` includes “eat”.
         * The function in the `expand_token_keys` migration builds both lists
         * without checking for a destination entry.
         */
        allLinks: pgCore.jsonb().generatedAlwaysAs(linksFromEntryText),
    },
    (table) => [pgCore.index('idx_word').on(table.word), pgCore.check('lowercase_word', sql`word = lower(word)`)]
);

/**
 * The graph exporter and `search.embeddings` both use this list of spellings.
 * `sync-vocabulary` adds missing words after a rebuild. Clearing this table
 * with CASCADE can also delete the stored vectors.
 */
export const words = defineTable(
    'words',
    {
        /** A spelling can remain here after its dictionary entry is removed. */
        word: pgCore.text().primaryKey().notNull(),
    },
    (table) => [
        pgCore.check('lowercase_word', sql`${table.word} = lower(${table.word})`),
    ]
);
