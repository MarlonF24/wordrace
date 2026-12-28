/**
 * Define raw dictionary rows, processed game records, and the token-link index.
 *
 * RawEntry and WordRecord in types.ts define the source and processed JSON shapes.
 * The configured dictionary schema is separate from live game data. The allLinks
 * column is generated only from token JSON; it does not verify destination records.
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

// Dictionary tables are schema-qualified so seed data can be isolated from game data.
const schemaName = SETTINGS.dictSchema;

export const schema = schemaName !== 'public' ? pgCore.snakeCase.schema(schemaName) : undefined;
const defineTable = (schema ? schema.table : pgCore.snakeCase.table) as pgCore.PgTableFn<string | undefined>;

export const selectableLexicalKeysEnum = schema // Define the enum in the configured PostgreSQL schema.
? schema.enum('selectable_lexical_key', SELECTABLE_LEXICAL_KEYS)
: pgCore.pgEnum('selectable_lexical_key', SELECTABLE_LEXICAL_KEYS);

export const wiktionaryPosTagsEnum = schema
    ? schema.enum('wiktionary_pos_tag', WIKTIONARY_POS_TAGS)
    : pgCore.pgEnum('wiktionary_pos_tag', WIKTIONARY_POS_TAGS);

export const winkPosTagsEnum = schema
    ? schema.enum('wink_pos_tag', WINK_POS_TAGS)
    : pgCore.pgEnum('wink_pos_tag', WINK_POS_TAGS);

// Dummy table makes Drizzle include the selectable lexical-key enum in generated migrations.
/**
 * Keep the three PostgreSQL enum types reachable by Drizzle migration generation.
 * These columns describe enum values, not playable dictionary entries.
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

// Processed records are keyed by lowercased word; entries inside the JSON keep their own POS.
/**
 * Processed WordRecord data keyed by a lowercase spelling.
 * Different source parts of speech remain separate entries within lexicalEntries.
 */
export const dictionary = defineTable(
    dictionaryTableName,
    {
        /** Lowercase lookup key. The database enforces lowercase spelling. */
        word: pgCore.text().primaryKey().notNull(),
        /**
         * Processed entries containing contextual RichToken values and GlossNode trees.
         * The shape is WordRecord.lexicalEntries; game lookups filter a loaded copy.
         */
        lexicalEntries: pgCore.jsonb().notNull().$type<WordRecord['lexicalEntries']>(),
        /**
         * Generated tokens grouped by form, dictionary field, then contextual POS.
         * For example, allLinks.lemma.glosses.VERB contains distinct base forms from definition
         * text. word keeps displayed forms; lemma keeps base forms. Extraction does not require each
         * target to have its own dictionary row or embedding. The expand_token_keys migration defines the extraction function.
         */
        allLinks: pgCore.jsonb().generatedAlwaysAs(
        sql`${sql.identifier(schemaName)}.flatten_lexical_blob_mapped(
            lexical_entries,
            ARRAY[${sql.join(
                SELECTABLE_LEXICAL_KEYS.map((k) => sql.raw(`'${k}'`)),
                sql`, `
            )}]::text[]
        )`
    ),
    },
    (table) => [pgCore.index('idx_word').on(table.word), pgCore.check('lowercase_word', sql`word = lower(word)`)]
);

/**
 * Standalone lowercase vocabulary keys referenced by dependent stores such as
 * ml.embeddings. Rebuilding this table can clear dependent data through CASCADE.
 */
export const words = defineTable(
    'words',
    {
        /**
         * Lowercase vocabulary key; its existence alone does not provide a processed
         * record's selected dictionary content.
         */
        word: pgCore.text().primaryKey().notNull(), // lowercase
    },
    (table) => [
        pgCore.check('lowercase_word', sql`${table.word} = lower(${table.word})`),
    ]
);
