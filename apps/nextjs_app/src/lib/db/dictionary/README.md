# Dictionary Module

This module owns the processed lexical database used by the game UI and by graph/search consumers.

## Files

- `schema.ts`: Drizzle schema for raw dictionary rows, processed dictionary rows, and the generated `allLinks` column.
- `types.ts`: raw Kaikki entry shapes, selectable lexical-field unions, processed `WordRecord` shapes, and `RichText`/`RichToken`.
- `seed.ts`: bulk loader and processor from JSONL into processed dictionary JSONB.
- `service.ts`: query-time filtering of processed records by selected lexical fields.
- `migrations/*_expand_token_keys/migration.sql` at the app root: current SQL for
  `dictionary.flatten_lexical_blob_mapped`, which extracts token links from processed JSONB.
  Earlier migrations retain the format required by their place in migration history.

## Data Shape

Raw Kaikki entries are grouped by lowercased word, then converted into `WordRecord`:

- `WordRecord.word`: lowercased dictionary key.
- `WordRecord.lexicalEntries`: entries grouped under the same word, each with a part of speech, nested senses, and optional selected entry-level lexical fields.
- `GlossNode`: a tree representation of Wiktionary gloss paths. Child nodes store only the lexical data that differs from their parent.
- `RichText`: strings plus clickable `RichToken` objects.
- `LexicalEntry.pos`: the lowercase Wiktionary POS supplied by the dictionary source.
- `RichToken`: `{ word, lemma, pos }`, where `word` is the surface word, `lemma` is its base form, and `pos` is an uppercase Wink NLP tag used by games and search.

## Processing Flow

1. `importRawDictionaryEntries` streams the JSONL source into `dictionary_raw`.
2. `rebuildProcessedDictionary` groups raw rows by lowercased word.
3. `processRawEntry` extracts entry-level fields and delegates senses to `processSenses`.
4. `processSenses` builds a gloss tree and avoids repeating parent gloss text on every child.
5. `processObjectLexicalField` tokenizes printable object fields, such as synonym words or example text, into `RichText`.

## Query Flow

`getWordRecord` fetches a processed record by lowercased word and filters it to
the selected lexical fields for a game. It keeps every matching Wiktionary
entry and throws when the word does not exist or the requested fields contain
nothing displayable for that word.

Filtering happens on already-processed JSONB. It does not mutate the stored dictionary rows.

## Search Contract

The generated `allLinks` field is for graph/search consumers. Its shape is
`word|lemma -> lexical key -> POS -> words`. Consumers select the raw-word or lemma
branch once, then traverse only the admitted lexical fields and target POS
buckets.

`search_agent` traverses the strings in the `word` or `lemma` branch. The uppercase Wink POS attached
to each target is a game/search filter dimension, not a replacement for link
words or the source entry's Wiktionary POS.

## Operational Note

`drizzle push` can sometimes make dictionary performance worse by reinserting rows or changing JSON handling. If performance drops after a push, reseed the dictionary data, especially when Drizzle creates a temporary `__new_dictionary` table and renames it back to `dictionary`.

Changes to token values, POS parsing, or link extraction require rebuilding processed dictionary rows and regenerating `apps/search_agent/search/graph/data/*.parquet`. The `expand_token_keys` migration preserves token values and links while expanding the stored property names. It runs once through the migration ledger and needs no NLP processing, graph regeneration, embedding generation, or model training.

The conversion rewrites every processed dictionary row and regenerates `all_links` in one transaction. Take a database backup and allow space for the rewritten table and PostgreSQL write-ahead log. Deployment stops the web app during migrations so readers and writers use the same token format. Existing games, vocabulary, and embeddings are preserved.

On a fresh database, all migrations run before dictionary seeding or dump restore.
The token-key conversion therefore updates zero rows. The seed code writes the
full property names directly; use a bootstrap dump exported in that same format.

## Explicit maintenance commands

`bun run db:dictionary rebuild-processed` rebuilds processed rows from existing raw
entries while preserving `Words` and embeddings. The production image bundles the
same command as `bun /app/dist/dictionary.mjs rebuild-processed`. It rejects an empty
raw-entry table before changing processed rows. Ordinary deployments never run this
command.

Whitespace tokens are stored as literal strings by the tokenizer and are excluded
from clickable word tokens. Fresh imports and processed dictionary rebuilds produce
this representation directly.

`sync-vocabulary` adds processed keys that are absent from `Words`; it never truncates
vocabulary or dependent stores. `import-raw` explicitly invokes the raw import using
the configured source path. Re-export and rebuild graph assets after processing
changes. Regenerating existing semantic vectors is optional.

The processed rebuild holds a database transaction and table lock until COPY completes.
Run it as a maintenance operation; failures roll back the database replacement.
