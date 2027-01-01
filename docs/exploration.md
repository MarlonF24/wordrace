# Explore records and saved games

Open `/explore` and choose a view.

- **Distance records** ranks starting word pairs by the smallest number of
  moves needed to finish. A long route you happened to take does not make
  a pair a record. The welcome page previews up to five records.
- **Your games** shows the routes saved for this browser. You can reopen
  a race, review individual moves or explore a map of words you visited.

The browser's `playerId` cookie identifies the player. A link to a review
works only with the owner's cookie. Anyone who has that cookie can use it.
There is no account recovery or automatic sync across devices.

## What makes a distance a record?

Suppose you took five moves to reach the target. That tells us five moves
were enough. It tells us nothing about whether you could have done it in
three. The search service tries to find the shortest route and rule out
anything shorter.

A pair can appear as soon as someone **starts a game** and search proves
the minimum for the current dictionary. At least one saved attempt must
still be visible. The game history worker also checks positions along completed routes.
Those checks stay private unless someone starts a separate game with those
words. The public table never loads the moves from a player's route.

### Why do I see only one set of rules?

By default, each pair appears once per game mode. Suppose the shortest
route takes six moves with definitions alone and four when synonyms are
also allowed. The table shows the six-move challenge. If two sets of rules
give the same minimum, the one played first appears.

Open **More filters**, select **Show every rule set** and apply the filters
to compare both. Filters apply before the table chooses a record. If only
the four-move challenge has a finish, **Verified finishes only** shows it
even when the six-move challenge would usually win.

In Regular, dog → cat and cat → dog are separate challenges because links
may work in just one direction. In Collide, either side can move. Starting
with cat on the left or on the right counts toward the same record.

### Has a player reached the minimum?

Compare **Minimum** with **Best player finish**. A minimum of four and a
best finish of six means a four-move route exists and the shortest verified
player finish took six moves. The player count includes everyone who finished
under the displayed rules, even if they took longer. Each player counts once.
Deleted attempts and finishes played across dictionary versions are excluded.

Hints tell you how far you might have to go. They don't change which moves
are legal, so both columns include games with hints on or off. Trying a
public pair starts with hints off. **Your games** shows the hint setting
for each attempt, and replaying that game keeps it.

### Browse a long list

The public records, your saved games and the table of moves in a route review
have controls above the rows. Choose 10, 20 or 50 **Rows per page**.
Changing this setting returns to page one and keeps the filters. Scroll inside
the list to read more rows. Table headings stay visible as you scroll.

## Follow one move through the system

1. **Start a game.** The web server saves the words and rules and requests
   a distance for the starting pair. It does this even when hints are off.
2. **Click a word.** Suppose you click “big” in the entry for “apple” on
   your way to “handy”. The server checks that this use of “big” appears in
   a section you can see and that the rules allow the click. It saves the
   move and position together. Search can be offline throughout the move.
3. **Get a hint.** With hints on, the browser now asks the web server about
   big → handy. The web server asks for a move count. The words of the
   solution stay with the search service.
4. **Finish.** A separate process called the game history worker finds
   completed races and requests distances for their recorded positions.
   When both words match, it saves zero without asking search to find a path.
5. **Review.** Each row shows what you did and how many moves you still
   needed, if known. Only verified distances can show whether a move helped.

If the minimum falls from four moves to three, you can still finish in the
original four moves. The review calls this a *shortest continuation*. Any
click that achieves that reduction qualifies. If the minimum stays at four,
you have spent one move and still need four, so your best possible finish
now takes five moves.

### Why does analysis run after a hint?

The [search service](../apps/search_agent/api/README.md) keeps verified
answers in `search.exact_results`. A hint that found a route without proving
it was shortest leaves work for later. Even a verified hint only answers
the question for that word pair. It says nothing about the next position.

The worker still calls `/distance`. If search has a verified answer for
those words and rules on that graph, it can return it immediately. The web
app checks the dictionary version and stores the outcome for the review.
See [how search reuses results](../apps/search_agent/db/search/README.md).

**Analyze route** requests missing work or renews eligible retries.
**Refresh result** reads the latest saved answers. While the review is
visible, it checks for updates every three seconds, up to twenty times.
Refreshing manually or successfully requesting analysis restarts the checks.
A final attempt still in progress counts as pending until its deadline.

## Enable verified distances

The playable PostgreSQL dictionary and the compact search graph must describe
the same dictionary release. Deploy them together using the
[graph and dictionary deployment guide](deployment.md). Do not declare a
matching version just because you can play one route that search found.
If the graph lacks a link, search may miss a shorter route.

1. From the repository root, follow the [web setup](../apps/nextjs_app/README.md)
   and [prepare the compact graph](../apps/search_agent/search/graph/compact/README.md).
   With PostgreSQL running, start the local services with `make dev`. It
   applies the web migrations first, then the search migrations, before
   starting the servers and the game history worker.

2. With the default local port, run `curl http://127.0.0.1:8000/search-info`.
   Check that the loaded graph was exported from the playable dictionary.
   Then put its `graph_id` in `DICTIONARY_GRAPH_ID` in the repository's `.env`
   and restart the web app and worker. If you cannot confirm a match,
   leave the value blank. History and the word map still work. Games created
   with a blank value cannot later be verified by changing that setting.

3. If you started the web and search servers separately, run the worker
   in another terminal from `apps/nextjs_app`. Skip this step under `make dev`.

   ```sh
   # Check saved games, retry unfinished searches and clean up deleted games.
   bun --env-file=../../.env run history:process
   ```

   Production Compose includes `game_history_worker`, built from the web image.
   The deployment script stops this worker before migrations and recreates it
   after the new web process starts. `NEXTJS_RUNTIME_ENV` applies to both the
   web process and worker. Keep credentials in the server configuration.

Start a **new game** to check the configuration. Open its review and
look for a verified minimum once analysis finishes. A result for a different
graph can supply an estimate, but cannot enter the public ranking.

## How long search runs and when the worker retries

See [the four possible answers](../apps/search_agent/api/README.md#read-the-response).
When the default algorithm needs to search, a hint uses `SEARCH_MAX_EXPANSIONS`
and `SEARCH_TIMEOUT_SECONDS`. A background request sends `verify: true` and
uses `VERIFICATION_MAX_EXPANSIONS` (50,000 words by default) and
`VERIFICATION_TIMEOUT_SECONDS` (30 seconds). Both use the same graph.
The learned and igraph options reuse their usual search settings and do
not supply a graph ID for public records.

The game history worker waits up to `VERIFICATION_REQUEST_TIMEOUT_SECONDS`
(default 40 seconds) for an HTTP response. Allow more time than Python
needs for the search. Include time to read the cache and send the response.

When a worker takes a job, it reserves it for 60 seconds. If the worker
stops, another worker can take over after that deadline. The web settings
limit the request to 55 seconds to leave time to save the answer.

The worker checks `/health` before taking a job. A failed health check
costs no attempts. Once the worker takes the job, even a failed request
uses one of its four attempts. A network failure leaves any earlier estimate
in place.

| After this attempt | When the job can run again if unfinished |
| --- | --- |
| First | One minute after the attempt started |
| Second | Two minutes after it started |
| Third | Four minutes after it started |
| Fourth | Automatic retries stop. After eight minutes the player can use **Analyze route** to request four more attempts. |

The delays apply when the worker finishes an attempt and saves its result.
For an interrupted attempt the reservation must expire before another
worker can take the job.

If `stop_reason` is `dictionary_version_unconfirmed`, retrying is blocked.
Check which dictionary the game used and which graph the API loaded.
Clear the reason only after confirming that the two versions match.
If the original version is unknown, leave it unchanged and start a new game
with a known dictionary version.

## Where to find a saved move and its analysis

- `games.evaluation_id` points to the starting pair's row in
  `challenge_evaluations`. Each row describes the two words, rules and
  dictionary version, the last answer and when a worker can try again.
- `game_player_link` stores one player's two word lists and timestamps.
  The server locks that row while it checks and saves a click. Two tabs
  cannot both play from an outdated position. If the dictionary version
  changes during play, the player can finish but the review cannot verify
  the whole race under one version.
- `race_positions` records how far along each list the player was after
  each move. Both indices start at zero. After two clicks on the left and
  one on the right, the indices are 2 and 1, so this is move 3. This works
  even if two clicks share a timestamp. Each position can refer to its own
  `challenge_evaluations` row.

### Which moves appear on the graph?

The server first filters the player's history, then reads up to 100 recent
matching games and includes up to 500 distinct words. The graph tells the
player when it leaves out older games or more words.

Each arrow represents a click between consecutive words on the same side.
For example, if dog and cat both led to pet in Collide, both arrows point
toward pet. The graph never draws an arrow from pet back to cat unless the
player actually made that move. Hiding a word also hides the moves through
it, without drawing a shortcut.

The browser receives the graph and each game's ID and starting words.
Selecting a game highlights its moves. Selecting a word or arrow shows
details from the current filtered results. A sequence of arrows from
different games can use different rules, so it may be impossible to play
the whole sequence in one game.

## Checks and recovery

From `apps/nextjs_app`, run `bun test`, `bunx tsc --noEmit` and `bun run lint`.
For the optional integration test, use a separate test database with both sets
of migrations applied. Run it on its own so it can configure its database
connection and local search service before loading the app.

```sh
# The test creates its own games and words and removes them when it finishes.
WORDRACE_DATABASE_TESTS=1 bun --env-file=../../.env test src/lib/db/data/records.integration.test.ts
```

If a job stops halfway through, restart the worker. Once the reservation
expires, it can pick up the unfinished position. For a single local pass,
run `bun --env-file=../../.env run history:process --once` from
`apps/nextjs_app`. It processes jobs that are due now and exits without
waiting for future retries.

## Delete a saved game

Choose **Delete** in Your games or on a route review and confirm the choice.
The attempt immediately disappears from your history, graph and route pages.
You have **15 seconds** to choose **Undo**. The notification stays available
when you navigate between pages in the app. If a request fails, try again
before the countdown ends.

The server checks the player cookie, the token for this deletion and the
deadline. Deleting the same game again after restoring it creates a new token.
The first token can no longer restore the game.

Closing the tab does not cancel deletion. Once the deadline passes, the
worker removes that player’s moves and saved positions on a later cleanup
pass. Cleanup works even if search is offline. If the worker is stopped,
the hidden rows remain in PostgreSQL until it resumes.

Other players keep their copies of a shared game. The worker keeps the
distance calculated for those words and rules because other games can use it.
