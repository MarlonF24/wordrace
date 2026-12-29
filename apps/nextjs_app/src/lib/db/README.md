# What WordRace saves

PostgreSQL holds two kinds of information. The [dictionary](dictionary/README.md)
is shared by all games. The [game tables](data/schema.ts) store which rules
each race uses and how far each player has travelled.

## One game, separate histories

The `players` table records the ID assigned to a browser. Each `games` row
contains the original words, mode and settings. A row in `game_player_link`
connects one player to one game. The pair of IDs is unique.

[createGame](data/service.ts) checks that the player selected a section and that
both starting words are usable. The game uses the first word of each input.
With **Use lemmas** enabled, it saves the dictionary form of each word.
For example, entering “eats” starts the race at “eat”. The server
inserts the game and its creator's two histories in one transaction. If either
write fails, PostgreSQL keeps neither row.

Both histories start at the same time. In a normal game the target stays fixed.
In Collide the player can extend either history. For example, after two clicks
the histories could look like this.

| Column | Words in order | Moves |
| --- | --- | --- |
| `startLinks` | dog → pet | 1 |
| `targetLinks` | cat → pet | 1 |

PostgreSQL compares the last words to calculate `found`. Both end at “pet”,
so the race is complete. `linkCount` is 2. `durationMs` is the larger of the
two elapsed times, each measured from the first to the latest word on that
side. It excludes time spent looking at the finished race.

## Adding a game setting

If the player chooses a value and **Same Settings** should keep it, declare
its column in `gameSettingColumns` in [the game schema](data/schema.ts).
This also adds the field to `GameSettings` and tells `getGameSettings` to
copy it when a player starts over. Supply its value on the
[start form](../../app/start-game-form.tsx), apply the rule wherever it
affects play and follow the migration instructions below.

Keep values assigned to each new race on `gameTable` outside that group.
For example, the browser can send the entire previous game when a player
clicks **Same Settings**. A TypeScript type cannot remove its ID. The server
copies just the chosen settings, then determines which parts of speech the
mode allows. Because the insert leaves out `id` and `createdAt`, PostgreSQL
assigns both values for the new race.

## Which words can be played?

The game stores each selection as a set of keys. For example, `{"glosses": true}`
enables definitions. An unselected key is absent. `getEnabledKeys` reads the
keys, so inserting a key with value `false` would still send it to search.

The form separates sections by where they occur in a dictionary entry.
PostgreSQL combines all three groups in `lexicalFields` for hint requests.
The web application keeps the groups separate when filtering display text.

[addRaceStep](data/service.ts) uses `availablePos` to check how the clicked word
is used in its sentence. The destination must exist in the dictionary.
[getWordRecordForGame](data/service.ts) also requires at least one selected
section on every word the player can move from. For example, in a race
with only synonyms enabled, the Normal target can have no synonyms. In
Collide the player can move from either word, so both need the section.

A successful move appends a word and timestamp to this player's chosen history.
A failed lookup returns a message through [the server action](data/actions.ts).

## Where to make changes

- [Game schema](data/schema.ts) defines saved fields, constraints and calculations.
  [Relations](data/relations.ts) let `getPlayerRace` load the game and player
  progress together.
- [Dictionary schema](dictionary/schema.ts) defines the source rows, processed
  entries and links used to build the search graph.
- [The connection pool](pool.ts) serves both database clients. From
  `apps/nextjs_app`, `bun run db:migrate` applies checked-in migrations and
  closes the pool. Read the [migration guide](../../../../../docs/deployment.md#database-migration-baselines)
  before changing a schema.
