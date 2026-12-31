# From a dictionary file to a playable word

WordRace uses English Wiktionary entries distributed by Kaikki. Each line in
the source file is a JSON object for one spelling and part of speech. The
database keeps the original entries separately from the text the game shows.

| Table | What one row represents | What writes it |
| --- | --- | --- |
| `dictionary_raw` | One entry as it appeared in the file | `import-raw` |
| `dictionary` | All entries for one lowercase spelling | `rebuild-processed` |
| `words` | One spelling in the vocabulary used for search exports and word vectors | `sync-vocabulary` adds missing spellings |

## How text becomes a link

[processRawEntry](seed.ts) keeps the part of speech supplied by Wiktionary.
An entry can have several meanings, called **senses**. A **gloss** is the
text of a definition. If the file contains `["a tool"]` followed by
`["a tool", "for cutting"]`, `processSenses` stores “for cutting” under
“a tool”. The page can display both without repeating the shared text.

The importer relies on the order of the file. It looks for the most recent
meaning with one fewer definition and assumes the child repeats its parent's
values first. It removes that many items without comparing them. A missing
`glosses` field is allowed. An empty list causes the word to be skipped.

## Entry-level and meaning-level fields

Each part-of-speech entry can have shared fields such as `synonyms`, and each
meaning can have its own list for the same field. These lists are independent:
when a child meaning repeats its parent's list prefix, the importer removes
that prefix, but it does not compare meaning values with the entry-level list.
The game shows entry-level values in a separate section and meaning-level
values under their numbered meaning, so an exact value can appear in both.

The chart below compares all nine shared relationship fields in the configured
PostgreSQL dictionary on 30 December 2026. A text value matches after
lowercasing and trimming surrounding whitespace. The left panel counts entries
with at least one value repeated in a meaning; the right counts each matching
meaning-level occurrence. For example, 10.6% of entries with standalone
synonyms repeat at least one of them in a meaning, while those repeats make up
0.33% of all meaning-level synonym items. The chart compares entry values with
meaning values, not meaning values with each other. If a matching value appears
under several meanings, each occurrence is counted on the right.

![Entry-level and meaning-level overlap rates for all shared relationship fields. The left panel shows the percentage of entries with at least one repeated value. The right panel shows the percentage of meaning-level item occurrences that also appear on the entry.](../../../../../../docs/images/lexical-field-overlap.png)

[The tokenizer](../../rich-text-tokenization.ts) converts selected text into
`RichText`. In “She eats fruit.” the word “eats” can produce this object.

```json
{"word": "eats", "lemma": "eat", "pos": "VERB"}
```

`word` preserves the spelling on the button. `lemma` is its dictionary form,
sometimes called its base form. Wink
assigns `pos` according to the surrounding sentence. For example, an entry
about a noun can contain a verb in its definition. A game that allows verbs
can still make that verb clickable.

PostgreSQL builds `all_links` from these objects. For the word above, a lookup
in `all_links.lemma.glosses.VERB` finds “eat” and a lookup in
`all_links.word.glosses.VERB` finds “eats”, assuming the sentence is a
definition. A verb in an example sentence belongs under `examples` instead.
The [extraction function](../../../../migrations/20261228121821_expand_token_keys/migration.sql)
does not check whether the destination has a dictionary record.

## What happens on a click

[getWordRecord](service.ts) looks up a spelling in lowercase, filters a fresh
copy of its entries and keeps the tree of meanings intact. A child may still
have an example after the parent loses its definition. A missing word raises
`DictionaryRecordError`. By default, so does a word with no selected field.
An empty list counts as a present field. For the fixed target in Regular,
the game sets `requireSelectedSection` to false because no further move is needed.

## Update the dictionary

**Back up the database before replacing data.** Check the database selected
by your environment. Use the commands below independently from `apps/nextjs_app`
with the root `.env` configured as in [local setup](../../../../README.md).
A database restored from a processed dump may have no raw entries.

1. **Load a file.** Set `SEED_DATA_PATH` to the JSON Lines file. If the table
   already has at least `EXPECTED_DICTIONARY_ROW_COUNT` rows, the command
   skips the import. Otherwise it replaces every raw row in one transaction.
   A failed read or invalid JSON rolls back the replacement. **An empty file
   is a successful import of zero rows.**

   ```bash
   bun --env-file=../../.env run db:dictionary import-raw
   ```

2. **Rebuild the dictionary used by the game.** Schedule downtime because
   the table stays locked during replacement. An empty raw table stops the
   command before it changes the dictionary. Database and stream failures
   roll back the transaction. A word that cannot be converted is logged
   and skipped. Check the skipped count even if the command succeeded.

   ```bash
   bun --env-file=../../.env run db:dictionary rebuild-processed
   ```

   The production image also supplies `bun /app/dist/dictionary.mjs rebuild-processed`.
   Ordinary deployments run migrations without starting a rebuild.

3. **Register new words.** This command inserts missing spellings. Existing
   vocabulary rows and word vectors remain intact, including words no longer
   present in the rebuilt dictionary.

   ```bash
   bun --env-file=../../.env run db:dictionary sync-vocabulary
   ```

4. **Update search if the links or vocabulary changed.** Export the graph again,
   [build the compact files](../../../../../search_agent/search/graph/compact/README.md)
   and [publish the matching release](../../../../../../docs/deployment.md).
   Stored word vectors are separate from these files.

## Changing the stored format

[types.ts](types.ts) defines which sections a game can select.
`OBJECT_FIELDS_TO_PRINT` chooses which properties are displayed, for example
`text` for examples and `word` for synonyms. Check both the renderer and the
SQL extraction function when changing these properties.

The `expand_token_keys` migration rewrites the processed rows in one transaction.
Allow room for the rewritten table and PostgreSQL's write-ahead log. The migration
keeps the original values and links, so it leaves the existing graph and model
inputs valid. On a fresh database the migration runs before any data is loaded.
Restore a dump in the current format.

If performance drops after `drizzle push`, check whether it recreated the
dictionary through a temporary `__new_dictionary` table. Verify the raw data
and backups before considering a rebuild.
