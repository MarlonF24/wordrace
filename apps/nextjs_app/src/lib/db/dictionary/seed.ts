/**
 * Import source dictionary entries and rebuild the records used by the game.
 *
 * This file executes database imports at module load; it is a script rather
 * than a library module. The calls at the bottom select which tables to rebuild.
 */
import pg from 'pg';
import { from as copyFrom, to as copyTo } from 'pg-copy-streams';
import { pipeline } from 'node:stream/promises';
import { createReadStream } from 'node:fs';
import { dictionary, dictionaryRaw, words } from './schema';
import { getTableUniqueName } from 'drizzle-orm';
import { tokenizeToRichText } from '@/lib/lemmatisation';
import { stringify } from 'csv-stringify';
import split2 from 'split2';
import { setCorrUnionField } from '@/lib/utils';
import { SETTINGS } from '@/settings';

import {
    SELECTABLE_ENTRY_LEXICAL_KEYS,
    SELECTABLE_SENSE_LEXICAL_KEYS,
    OBJECT_FIELDS_TO_PRINT,
    type RawEntry,
    type ProcessedFlatObjectLexicalField,
    type FlatObjectSelectableLexicalFields,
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

const dbConfig = {
    host: SETTINGS.dbHost,
    port: SETTINGS.dbPort,
    user: SETTINGS.dbUser,
    password: SETTINGS.dbPassword,
    database: SETTINGS.dbName,
};

const EXPECTED_DICTIONARY_ROW_COUNT = 1_454_988;

// include schema: schema.name
const fullDictionaryName = getTableUniqueName(dictionary);
const fullDictionaryRawName = getTableUniqueName(dictionaryRaw);
const fullWordsName = getTableUniqueName(words);

/**
 * Replace the raw-entry table with entries streamed from a JSONL file.
 *
 * @param jsonlPath - Source file containing one dictionary entry per line.
 * @param minRowsForAbort - Skip the import when the table already has at least
 * this many rows. Otherwise, erase the existing raw entries before importing.
 * @throws Error if no source path is configured or a file/database operation fails.
 */
async function loadRawData(
    jsonlPath: string | undefined = SETTINGS.seedDataPath,
    minRowsForAbort: number = EXPECTED_DICTIONARY_ROW_COUNT
) {
    // Require an input file before opening connections or clearing imported rows.
    if (!jsonlPath) throw new Error(`Path ${jsonlPath} is not set.`);

    const client = new pg.Client(dbConfig);
    await client.connect();


    const res = await client.query(`SELECT COUNT(*) FROM ${fullDictionaryRawName}`);
    const count = res.rows[0].count;
    if (count >= minRowsForAbort) {
        console.log(`Found ${count} which is greater than or equal to minRowsForAbort (${minRowsForAbort}) entries in ${fullDictionaryRawName}. Not touching table.`);
        await client.end();
        return;
    }

    console.log(`Found ${count} < minRowsForAbort (${minRowsForAbort}): Truncating ${fullDictionaryRawName}...`);
    await client.query(`TRUNCATE TABLE ${fullDictionaryRawName} RESTART IDENTITY`);


    console.log('Streaming JSONL to Postgres...');
    const copyStream = client.query(
        copyFrom(
            `COPY ${fullDictionaryRawName} (${dictionaryRaw.raw_data.name}) FROM STDIN WITH (FORMAT csv, QUOTE e'\\x01', DELIMITER e'\\x02')`
        )
    );

    await pipeline(createReadStream(jsonlPath), copyStream);

    await client.end();
    console.log('Raw data loaded.');
}

/**
 * Rebuild game dictionary records from raw entries grouped by lowercase word.
 *
 * Convert source text into clickable tokens and nested meanings, then stream
 * the records into PostgreSQL. Log and skip any word that fails conversion.
 *
 * @param reseedWords - Also rebuild the word-key table. Clearing it uses CASCADE,
 * which clears dependent tables such as embeddings.
 * @param minRowsForAbort - Skip the rebuild at this row count or above.
 * Otherwise, erase the processed dictionary before rebuilding it.
 */
async function hydrateWithProcessing(
    reseedWords: boolean = false,
    minRowsForAbort: number = EXPECTED_DICTIONARY_ROW_COUNT
) {
    
    const client = new pg.Client(dbConfig);
    await client.connect();
    const res = await client.query(`SELECT COUNT(*) FROM ${fullDictionaryName}`);
    const count = res.rows[0].count;
    
    if (count >= minRowsForAbort) {
        console.log(`Found ${count} which is greater than or equal to minRowsForAbort (${minRowsForAbort}) entries in ${fullDictionaryName}. Not touching table.`);
        await client.end();
        return;
    }

    console.log(`Found ${count} < minRowsForAbort (${minRowsForAbort}): Truncating ${fullDictionaryName}...`);
    await client.query(`TRUNCATE TABLE ${fullDictionaryName} RESTART IDENTITY`);
    await client.end();

    const readerClient = new pg.Client(dbConfig);
    const writerClient = new pg.Client(dbConfig);

    try {
        await Promise.all([readerClient.connect(), writerClient.connect()]);

        // Clear dependent data when replacing the word keys, and temporarily
        // disable dictionary triggers during the bulk import.
        if (reseedWords) {
            await writerClient.query(`ALTER TABLE ${fullDictionaryName} DISABLE TRIGGER ALL`);
            await writerClient.query(`TRUNCATE TABLE ${fullWordsName} RESTART IDENTITY CASCADE`);
        }

        console.log('Processing and hydrating...');

        // Group source entries by word so different meanings and parts of speech
        // become one game record. Stream the rows to avoid loading the full dictionary.
        const exportStream = readerClient.query(
            copyTo(
                `COPY (
                    SELECT jsonb_agg(${dictionaryRaw.raw_data.name}) 
                    FROM ${fullDictionaryRawName} 
                    GROUP BY LOWER(${dictionaryRaw.raw_data.name}->>'word')
                ) TO STDOUT WITH (FORMAT csv, QUOTE e'\\x01', DELIMITER e'\\x02')`
            )
        );
        const importStream = writerClient.query(
            copyFrom(
                `COPY ${fullDictionaryName} FROM STDIN WITH (FORMAT csv)`
            )
        );

    
        await pipeline(
            exportStream,
            split2(),
            async function* (source) {
                let count = 0;
                for await (const chunk of source) {
                    const chunkStr = chunk.toString().trim();
                    if (!chunkStr) continue;

                    try {
                        const raw = JSON.parse(chunkStr) as RawEntry[]; // all entries for some word
                        
                        const processedEntry = {
                            word: raw[0].word.toLowerCase(),
                            data: JSON.stringify(raw.map((entry) => processRawEntry(entry))),
                        }

                        yield processedEntry;

                        count++;
                        if (count % 1000 === 0) {
                            process.stdout.write(`\rProcessed ${count} entries...\n`);
                        }
                    } catch (err) {
                        console.error(
                            `Error processing entry ${count + 1}: ${err instanceof Error ? err.message : String(err)}. Skipping.`
                        );
                    }
                }
                process.stdout.write(`\nFinished processing ${count} entries.\n`);
            },
            stringify({
                header: false,
                quoted: true,
            }),
            importStream
        );

        if (reseedWords) {
            console.log(`Populating ${fullWordsName} from ${fullDictionaryName}...`);
            await writerClient.query(`
                INSERT INTO ${fullWordsName} (word)
                SELECT DISTINCT word FROM ${fullDictionaryName}
                ON CONFLICT DO NOTHING
            `);
        }

        // Restore dictionary triggers after the bulk import.
        await writerClient.query(`ALTER TABLE ${fullDictionaryName} ENABLE TRIGGER ALL`);

    } finally {
        await Promise.allSettled([readerClient.end(), writerClient.end()]);
    }
}



/**
 * Convert one raw Kaikki entry into the processed entry shape stored by the app.
 *
 * Keep supported fields such as synonyms and examples. Split displayed strings
 * into word tokens and arrange the entry's meanings into parent-child nodes.
 *
 * @param rawEntry - One source entry for a word and part of speech.
 * @returns The entry shape used by the game and dictionary display.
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
 * @param rawObj - Source fields from one entry or meaning.
 * @param lexicalKeys - Fields to copy and convert.
 * @returns The selected fields in their processed display shape.
 */
function processObjectLexicalFields<T extends FlatObjectSelectableLexicalKey>(
    rawObj: Partial<Pick<RawLexicalFields, T>>,
    lexicalKeys: readonly T[]
) {
    return lexicalKeys.reduce(
        (acc, lexicalKey) => {
            const lexVal = rawObj[lexicalKey];
            if (lexVal) {
                setCorrUnionField(acc, lexicalKey, processObjectLexicalField(lexVal, lexicalKey));
            }
            return acc;
        },
        {} as Partial<Pick<SelectableLexicalFields, T>>
    );
}

/**
 * Tokenize printable string properties in one source section's object values.
 *
 * @param lexVal - Source array for lexicalKey, such as related-word objects or examples.
 * @param lexicalKey - Section name used to select OBJECT_FIELDS_TO_PRINT properties.
 * @returns The array of processed objects with those strings replaced by RichText.
 * Unconfigured properties are omitted; each output item corresponds to one input item.
 * @throws Error when the section has no printable-property configuration.
 */
function processObjectLexicalField<K extends FlatObjectSelectableLexicalKey>(
    lexVal: RawLexicalFields[K],
    lexicalKey: K
): SelectableLexicalFields[K] {
    // Reject unsupported section shapes before attempting to tokenize their properties.
    if (!(lexicalKey in OBJECT_FIELDS_TO_PRINT))
        throw new Error(
            `Lexical field "${lexicalKey}" has no display configuration. Add its object fields to OBJECT_FIELDS_TO_PRINT before processing it.`
        );

    // Select configured printable properties; other source metadata is not copied into display values.
    const fieldsToPrint = OBJECT_FIELDS_TO_PRINT[lexicalKey];
    const result = lexVal.map((item) => {
        const processedItem = Object.fromEntries(
            fieldsToPrint.reduce(
                (entries, printKey) => {
                    if (printKey in item) {
                        const val = (item as FlatObjectSelectableLexicalFields[K])[
                            printKey
                        ] as string;
                        entries.push([printKey, tokenizeToRichText(val)]);
                    }
                    return entries;
                },
                [] as [keyof FlatObjectSelectableLexicalFields[K], RichText][]
            )
        ) as ProcessedFlatObjectLexicalField<K>;

        return processedItem;
    });

    return result as SelectableLexicalFields[K];
}

/**
 * Build a gloss tree from the ordered raw Wiktionary sense list.
 *
 * A gloss is the short definition text for one meaning. Each raw sense repeats
 * the full path of definition text from its parent meaning. This function
 * stores shared text once in a parent node and keeps only new text and fields
 * on each child node.
 * For example, paths ["animal"] and ["animal", "dog"] produce an "animal"
 * parent with a child containing only "dog".
 *
 * @param senses - Meanings in source order, each with its full definition path.
 * @returns Top-level meanings with child meanings attached and shared text stored once.
 * @throws Error if a meaning has an empty gloss array.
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
        const diffObjectSenseLexicalFields = getDiffObjectSenseLexicalFields(sense, parentSense);

        glossNode.lexicalFields = processObjectLexicalFields(
            diffObjectSenseLexicalFields,
            Object.keys(diffObjectSenseLexicalFields) as (keyof typeof diffObjectSenseLexicalFields)[]
        );

        // Remove the parent's full definition prefix before tokenizing this node's new text.
        const parentGlossLength = parentSense?.glosses ? parentSense.glosses.length : 0;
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
function getDiffObjectSenseLexicalFields(sense: RawSense, parentSense?: RawSense) {
    const diffObjectSenseLexicalFields: Partial<
        Pick<RawSenseLexicalFields, Extract<SelectableSenseLexicalKey, FlatObjectSelectableLexicalKey>>
    > = {};

    for (const senseLexicalKey of SELECTABLE_SENSE_LEXICAL_KEYS) {
        if (senseLexicalKey === 'glosses') continue;

        const val = sense[senseLexicalKey];
        if (val === undefined) continue;

        const parentVal = parentSense ? parentSense[senseLexicalKey] : undefined;

        if (!parentVal) {
            // Without a parent value, the whole field belongs to this meaning.
            setCorrUnionField(diffObjectSenseLexicalFields, senseLexicalKey, val);
            continue;
        }

        const parentType = typeof parentVal;
        const valType = typeof val;

        // A child and parent must describe the same section using compatible source shapes.
        if (valType !== parentType) {
            throw new Error(
                `Type mismatch between parent and child sense for key ${senseLexicalKey} whilst diffing in processSenses. Parent type: ${parentType}, Child type: ${valType}. This should not happen as the data structure is consistent, but if it does, gotta handle it in the code.`
            );
        }

        if (Array.isArray(val) && Array.isArray(parentVal)) {
            // Source arrays repeat the parent's items before adding child-specific items.
            const diff = val.slice(parentVal.length);

            if (diff.length > 0) setCorrUnionField(diffObjectSenseLexicalFields, senseLexicalKey, diff);
        } else if (JSON.stringify(parentVal) !== JSON.stringify(val)) {
            setCorrUnionField(diffObjectSenseLexicalFields, senseLexicalKey, val);
        }
    }

    return diffObjectSenseLexicalFields;
}
if (process.env.NODE_ENV === 'production') {
    await loadRawData();
    await hydrateWithProcessing(true);
} else {
    // await loadRawData();
    await hydrateWithProcessing(false, 100000000);
}
