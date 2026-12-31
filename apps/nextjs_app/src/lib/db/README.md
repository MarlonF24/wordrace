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
saves the game, its creator's two histories and the initial position in one
transaction. It also creates or reuses the starting pair's search evaluation.
If a write fails, none of this transaction's writes are committed.

Both histories start at the same time. In a regular game the target stays fixed.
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
copy it when a player starts over. If the new choice changes which moves
are legal, include it in [challengeForGame](../challenges.ts) so the worker
never reuses a distance calculated under different rules. If the setting
only changes the display, exclude it from `ChallengeDefinition` like `aiHintsEnabled`.

Supply its value on the
[start form](../../app/start-game-form.tsx), apply the rule wherever it
affects play and follow the migration instructions below.
Check the submitted value in `getGameSettings` before it influences play.
TypeScript describes callers but cannot validate browser input. For example,
the text `"false"` must be rejected for a boolean choice: JavaScript treats that
text as true, while PostgreSQL can store it as false.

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
The web app keeps these groups separate when choosing what to display.
For a hint or race review, [selectedDictionarySections](../enabled-keys.ts)
combines the groups into one list for search. PostgreSQL also stores the
combined keys in `lexicalFields` so players can filter their saved games by section.

[addRaceStep](data/service.ts) uses `availablePos` to check how the clicked word
is used in its sentence. The submitted spelling, lemma and part of speech must
match a token in the player's current entry after applying the game's section
filters. This checks the single submitted click, without loading future entries
or replaying a solver route. The destination must exist in the dictionary.
[getWordRecordForGame](data/service.ts) also requires at least one selected
section on every word the player can move from. For example, in a race
with only synonyms enabled, the Regular target can have no synonyms. In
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

## Analyze and remove saved games

The word histories remain the source of each player's route and personal graph.
`race_positions` stores indices into those histories so each move's two words
can be recovered in order, even when Collide timestamps tie. Each position can
reference a shared `challenge_evaluations` row containing search results for
those words, rules and dictionary version.

PostgreSQL allows one evaluation per combination of `definition` and
`expected_graph_id`. It compares the contents of the JSON objects, so the
order in which players selected the same fields makes no difference.
[ensureEvaluation](../challenges.ts) returns the existing ID if another
game already requested the same search. Turning hints on or off does not
change which moves are legal, so it leaves the evaluation unchanged.

When someone deletes a game, the server hides that player's attempt immediately.
The worker removes the player's moves and saved positions after the Undo period.
Other players keep their copies of the game. The saved distance is available to
any game that uses the same words, rules and dictionary.

The [exploration guide](../../../../../docs/exploration.md) covers worker setup,
search certification, private route access, deletion deadlines and recovery.
The [deletion service](data/history-deletion.ts) documents its ownership checks
and transaction boundaries.
