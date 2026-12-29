/**
 * WordRace gets its dictionary entries from files published by Kaikki.
 * This module groups related meanings and marks the words in definitions
 * and examples that the game can turn into buttons.
 *
 * Call `processRawEntry` to convert one entry or `processSenses` to group
 * its meanings. You can import the module and call either function
 * without writing to the database.
 *
 * To change the database, run `bun run db:dictionary <command>` from
 * `apps/nextjs_app`. Choose the command for the data you need to update.
 *
 * - `import-raw` reads one JSON entry per line from `SEED_DATA_PATH`.
 *   It replaces `dictionary_raw` if the row count is below `minRowsForAbort`.
 * - `rebuild-processed` uses those rows to rebuild the dictionary the game
 *   reads. It logs and skips words it cannot convert.
 * - `sync-vocabulary` adds missing words to the separate `words` table.
 *   Existing words and their stored vectors stay in place.
 */
import pg from 'pg';
import { from as copyFrom, to as copyTo } from 'pg-copy-streams';
import { pipeline } from 'node:stream/promises';
import { createReadStream } from 'node:fs';
import { dictionary, dictionaryRaw, words } from './schema';
import { getTableUniqueName } from 'drizzle-orm';
import { tokenizeToRichText } from '@/lib/rich-text-tokenization';
import { stringify } from 'csv-stringify';
import split2 from 'split2';
import { setFieldValue } from '@/lib/utils';
import { SETTINGS } from '@/settings';

import {
    SELECTABLE_ENTRY_LEXICAL_KEYS,
    SELECTABLE_SENSE_LEXICAL_KEYS,
    OBJECT_FIELDS_TO_PRINT,
    type RawEntry,
    type FlatObjectSelectableLexicalKey,
    type RichText,
    type SelectableLexicalFields,
    type RawLexicalFields,
    type RawSense,
    type GlossNode,
    type RawSenseLexicalFields,
    type SelectableSenseLexicalKey,
    type LexicalEntry,
} from './types';

const databaseConnectionOptions = {
    host: SETTINGS.dbHost,
    port: SETTINGS.dbPort,
    user: SETTINGS.dbUser,
    password: SETTINGS.dbPassword,
    database: SETTINGS.dbName,
};

// A full reference import has this many rows. This guard checks size alone,
// so replacing a file with a newer version does not force another import.
const EXPECTED_DICTIONARY_ROW_COUNT = 1_454_988;
const PROGRESS_INTERVAL_WORDS = 1_000;

// Include the schema so each command updates the configured dictionary tables.
const qualifiedDictionaryTableName = getTableUniqueName(dictionary);
const qualifiedRawDictionaryTableName = getTableUniqueName(dictionaryRaw);
const qualifiedWordsTableName = getTableUniqueName(words);

/**
 * Replace the raw-entry table with entries streamed from a JSONL file.
 *
 * @param jsonlPath - Source file containing one dictionary entry per line.
 * @param minRowsForAbort - Skip the import when the table already has at least
 * this many rows. Otherwise, replace them in one transaction. An empty file
 * replaces them with zero rows. A failed import leaves the old rows intact.
 * @throws Error if no source path is configured or a file/database operation fails.
 */
async function importRawDictionaryEntries(
    jsonlPath: string | undefined = SETTINGS.seedDataPath,
    minRowsForAbort: number = EXPECTED_DICTIONARY_ROW_COUNT
) {
    // Reject a missing setting before opening a database connection.
    if (!jsonlPath) {
        throw new Error('Set SEED_DATA_PATH to the dictionary file containing one JSON entry per line.');
    }

    const client = new pg.Client(databaseConnectionOptions);
    await client.connect();
    try {
        // Avoid replacing a full import on a repeated run. PostgreSQL returns COUNT as a string.
        const { rows } = await client.query<{ count: string }>(
            `SELECT COUNT(*) FROM ${qualifiedRawDictionaryTableName}`
        );
        const existingRows = Number(rows[0].count);
        if (existingRows >= minRowsForAbort) {
            console.log(`Skipping import. ${qualifiedRawDictionaryTableName} already contains ${existingRows} rows.`);
            return;
        }

        // Keep the old rows if opening the file, reading a line or inserting a row fails.
        await client.query('BEGIN');
        await client.query(`TRUNCATE TABLE ${qualifiedRawDictionaryTableName} RESTART IDENTITY`);

        // These control characters cannot appear literally in valid JSON strings.
        // COPY can therefore read a whole line as one column without changing its quotes.
        const copyStream = client.query(
            copyFrom(
                `COPY ${qualifiedRawDictionaryTableName} (${dictionaryRaw.raw_data.name})
                 FROM STDIN WITH (FORMAT csv, QUOTE e'\\x01', DELIMITER e'\\x02')`
            )
        );
        await pipeline(createReadStream(jsonlPath), copyStream);
        await client.query('COMMIT');
        console.log(`Loaded dictionary entries into ${qualifiedRawDictionaryTableName}.`);
    } catch (error) {
        // Report the original error after undoing the replacement.
        await client.query('ROLLBACK');
        throw error;
    } finally {
        await client.end();
    }
}

/**
 * Write one game record for each spelling after conversion to lowercase.
 *
 * A record keeps every entry for the word, including its different parts of
 * speech. If conversion fails, the whole word is skipped. A database or stream
 * failure rolls back the replacement. An empty source table stops the rebuild.
 *
 * The separate vocabulary and word vectors stay unchanged. Run `sync-vocabulary`
 * after the rebuild to add any new words to the vocabulary.
 */
async function rebuildProcessedDictionary() {
    const readerClient = new pg.Client(databaseConnectionOptions);
    const writerClient = new pg.Client(databaseConnectionOptions);

    try {
        await Promise.all([readerClient.connect(), writerClient.connect()]);

        // Require source entries before replacing a dictionary restored from a processed dump.
        const source = await readerClient.query<{ has_entries: boolean }>(
            `SELECT EXISTS (SELECT 1 FROM ${qualifiedRawDictionaryTableName}) AS has_entries`
        );
        if (!source.rows[0].has_entries) {
            throw new Error('Cannot rebuild the processed dictionary: the raw-entry table is empty. Import raw entries first.');
        }

        // Keep the old dictionary if the database cannot finish the replacement.
        await writerClient.query('BEGIN');
        await writerClient.query(`TRUNCATE TABLE ${qualifiedDictionaryTableName}`);

        console.log('Grouping dictionary entries by word...');

        // Group source entries by word so different meanings and parts of speech
        // become one game record. Stream the rows to avoid loading the full dictionary.
        const exportStream = readerClient.query(
            copyTo(
                `COPY (
                    SELECT jsonb_agg(${dictionaryRaw.raw_data.name})
                    FROM ${qualifiedRawDictionaryTableName}
                    GROUP BY LOWER(${dictionaryRaw.raw_data.name}->>'word')
                ) TO STDOUT WITH (FORMAT csv, QUOTE e'\\x01', DELIMITER e'\\x02')`
            )
        );
        const importStream = writerClient.query(
            copyFrom(
                `COPY ${qualifiedDictionaryTableName} FROM STDIN WITH (FORMAT csv)`
            )
        );

        await pipeline(
            exportStream,
            split2(),
            async function* (source) {
                let convertedWords = 0;
                let skippedWords = 0;
                for await (const chunk of source) {
                    const line = chunk.toString().trim();
                    if (!line) continue;

                    // A conversion error affects this word alone. Keep reading the other groups.
                    let word: string | undefined;
                    try {
                        const entries = JSON.parse(line) as RawEntry[];
                        word = entries[0].word.toLowerCase();
                        const data = JSON.stringify(entries.map(processRawEntry));
                        yield { word, data };
                        convertedWords++;

                        // Large imports can take a long time. The transaction is still open here.
                        if (convertedWords % PROGRESS_INTERVAL_WORDS === 0) {
                            console.log(`Converted ${convertedWords} words so far.`);
                        }
                    } catch (error) {
                        skippedWords++;
                        const group = word ?? `group ${convertedWords + skippedWords}`;
                        console.error(`Skipping ${group} during dictionary conversion.`, error);
                    }
                }
                console.log(`Converted ${convertedWords} words and skipped ${skippedWords}.`);
            },
            stringify({
                header: false,
                quoted: true,
            }),
            importStream
        );

        await writerClient.query('COMMIT');
    } catch (error) {
        await writerClient.query('ROLLBACK');
        throw error;
    } finally {
        await Promise.allSettled([readerClient.end(), writerClient.end()]);
    }
}

/**
 * Prepare one dictionary entry for display. Keep the part of speech that
 * Wiktionary gives the entry and group its meanings under shared definitions.
 * The game later chooses which sections to show for a particular race.
 *
 * @param rawEntry - One spelling and part of speech from the Kaikki file.
 * @returns The entry with display text split into words, spacing and punctuation.
 * @throws Error if a meaning contains an empty list of definitions.
 */
export function processRawEntry(rawEntry: RawEntry): LexicalEntry {
    // Tokenize only selectable entry-level object fields; meanings are processed separately.
    const entryLexicalFields = processObjectLexicalFields(rawEntry, SELECTABLE_ENTRY_LEXICAL_KEYS);

    // Build nested meanings while retaining the source entry's own part-of-speech label.
    const processedSenses = processSenses(rawEntry.senses);

    return {
        pos: rawEntry.pos,
        senses: processedSenses,
        ...entryLexicalFields,
    };
}

/**
 * Convert selected fields that contain objects, such as synonyms or examples.
 *
 * For example, a synonym contains a word property and an example contains a text
 * property. Each field's display configuration selects which strings to tokenize.
 *
 * @param sourceFields - Source fields from one entry or meaning.
 * @param lexicalKeys - Fields to copy and convert.
 * @returns The requested sections that were present, with their text converted to RichText.
 */
function processObjectLexicalFields<T extends FlatObjectSelectableLexicalKey>(
    sourceFields: Partial<Pick<RawLexicalFields, T>>,
    lexicalKeys: readonly T[]
) {
    // A section may be absent from this entry even when the game supports it.
    const sections: Partial<Pick<SelectableLexicalFields, T>> = {};
    for (const key of lexicalKeys) {
        const items = sourceFields[key];
        if (items) setFieldValue(sections, key, processObjectLexicalField(items, key));
    }
    return sections;
}

/**
 * Keep the text the game shows for each item in one dictionary section.
 *
 * For example, an example sentence has text and a source reference.
 * `OBJECT_FIELDS_TO_PRINT` selects only the text. Each input item produces
 * one output item in the same order, even if a selected property is absent.
 *
 * @param items - Items from the section named by `section`.
 * @param section - Determines which properties become `RichText`.
 * @throws Error if the section has no display configuration or the value is not text.
 */
function processObjectLexicalField<K extends FlatObjectSelectableLexicalKey>(
    items: RawLexicalFields[K],
    section: K
): SelectableLexicalFields[K] {
    // Every section must declare which text can contain playable words.
    if (!(section in OBJECT_FIELDS_TO_PRINT)) {
        throw new Error(`Specify the properties to display for "${section}" in OBJECT_FIELDS_TO_PRINT.`);
    }

    // Only copy configured properties. Preserve punctuation and spacing within each one.
    const properties = OBJECT_FIELDS_TO_PRINT[section];
    return items.map((item) => {
        const displayed: Record<string, RichText> = {};
        for (const property of properties) {
            if (property in item) {
                const text: unknown = Reflect.get(item, property);
                if (typeof text !== 'string') throw new Error(`Expected text in ${section}.${property}.`);
                displayed[property] = tokenizeToRichText(text);
            }
        }
        return displayed;
    }) as SelectableLexicalFields[K];
}

/**
 * Group more specific meanings under the broader meanings they extend.
 *
 * A gloss is the text of a definition. Wiktionary can repeat the broader
 * definition before each more specific one. For example, ["a tool"] followed
 * by ["a tool", "for cutting"] becomes a parent saying "a tool" and a child
 * saying "for cutting". The game can then show the shared text just once.
 *
 * @param senses - Meanings in source order. The most recent meaning with
 * one fewer gloss is assumed to be the parent. The text is not compared.
 * @returns Top-level meanings with their children. A missing parent or an
 * omitted `glosses` field makes the meaning a top-level item.
 * @throws Error if `glosses` is present but empty.
 */
export function processSenses(senses: RawSense[]): GlossNode[] {
    // Keep the most recent node at each depth so each source meaning attaches
    // to the preceding meaning with one fewer definition in its path.
    const rootNodes: GlossNode[] = [];
    const latestSenseAtDepth: { node: GlossNode; sense: RawSense }[] = [];

    for (const sense of senses) {
        // A gloss path with one item starts at the root; longer paths extend
        // the most recently seen meaning at the preceding depth.
        const pathLength = sense.glosses ? sense.glosses.length : 1;

        if (pathLength === 0) {
            throw new Error(
                'A sense must contain at least one gloss when its gloss list is present.'
            );
        }

        const parentAtPreviousDepth =
            pathLength > 1 ? latestSenseAtDepth[pathLength - 1] : undefined;
        const parentSense = parentAtPreviousDepth?.sense;
        const parentNode = parentAtPreviousDepth?.node;

        const glossNode: GlossNode = {
            children: [],
            lexicalFields: {},
        };

        // Keep only field values and definition text not already shown by the parent.
        const fieldsWithoutParentValues = getSenseFieldsWithoutParentValues(sense, parentSense);

        glossNode.lexicalFields = processObjectLexicalFields(
            fieldsWithoutParentValues,
            Object.keys(fieldsWithoutParentValues) as (keyof typeof fieldsWithoutParentValues)[]
        );

        // Remove the parent's full definition prefix before tokenizing this node's new text.
        const parentGlossLength = parentSense?.glosses?.length ?? 0;
        glossNode.lexicalFields.glosses = sense.glosses
            ? tokenizeToRichText(sense.glosses.slice(parentGlossLength).join(' '))
            : undefined;

        // A missing parent makes this a top-level meaning, even for a longer source path.
        if (parentNode) {
            parentNode.children.push(glossNode);
        } else {
            rootNodes.push(glossNode);
        }

        // Remember this meaning as the possible parent of later, deeper source meanings.
        latestSenseAtDepth[pathLength] = { node: glossNode, sense };
    }

    return rootNodes;
}

/**
 * Keep a meaning's fields without repeating values already stored on its parent.
 *
 * Source arrays are assumed to start with the parent's values in the same order.
 * Remove that prefix by length; do not compare or deduplicate individual items.
 * Definition text (glosses) is handled separately by processSenses.
 *
 * @param sense - Meaning whose field values are being processed.
 * @param parentSense - Parent meaning, if one was found in the source order.
 * @returns Supported fields with inherited array items removed.
 */
function getSenseFieldsWithoutParentValues(sense: RawSense, parentSense?: RawSense) {
    // Definitions form the tree. Other sections contain lists of objects.
    type ExtraSection = Exclude<SelectableSenseLexicalKey, 'glosses'>;
    const fieldsWithoutParentValues: Partial<Pick<RawSenseLexicalFields, ExtraSection>> = {};

    for (const senseLexicalKey of SELECTABLE_SENSE_LEXICAL_KEYS) {
        if (senseLexicalKey === 'glosses') continue;

        const fieldValue = sense[senseLexicalKey];
        if (fieldValue === undefined) continue;

        const parentFieldValue = parentSense?.[senseLexicalKey];

        if (!parentFieldValue) {
            // Without a parent value, the whole field belongs to this meaning.
            setFieldValue(fieldsWithoutParentValues, senseLexicalKey, fieldValue);
            continue;
        }

        // The child's list starts with the parent's items. Preserve the order
        // of the remaining items, including duplicates supplied by the source.
        if (!Array.isArray(fieldValue) || !Array.isArray(parentFieldValue)) {
            throw new Error(`Expected a list of ${senseLexicalKey} on both the meaning and its parent.`);
        }
        const ownValues = fieldValue.slice(parentFieldValue.length);
        if (ownValues.length) setFieldValue(fieldsWithoutParentValues, senseLexicalKey, ownValues);
    }

    return fieldsWithoutParentValues;
}

// Tests and other modules can import the conversion functions without running a command.
if (import.meta.main) {
    const command = process.argv[2];
    if (command === 'rebuild-processed') {
        await rebuildProcessedDictionary();
    } else if (command === 'sync-vocabulary') {
        const client = new pg.Client(databaseConnectionOptions);
        await client.connect();
        try {
            // New words need IDs for graph export. Keep the existing words and their vectors.
            await client.query(`INSERT INTO ${qualifiedWordsTableName} (word) SELECT word FROM ${qualifiedDictionaryTableName} ON CONFLICT DO NOTHING`);
        } finally {
            await client.end();
        }
    } else if (command === 'import-raw') {
        await importRawDictionaryEntries();
    } else {
        throw new Error('Use rebuild-processed, sync-vocabulary, or import-raw. These operations are never run by ordinary deployment.');
    }
}
