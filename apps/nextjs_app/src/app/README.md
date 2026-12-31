# How a race works in the browser

[Run the web application](../../README.md) to try these steps. The browser
shows the current position. PostgreSQL keeps each player's progress, so a
page refresh loads the same race.

## Starting a game

1. [The proxy](../proxy.ts) assigns an anonymous `playerId` cookie on a page
   visit. [The root layout](layout.tsx) makes sure that player exists.
2. [The start form](start-game-form.tsx) collects two words, a mode, the
   dictionary sections to show, and the settings for lemmatization and hints.
   [The server action](start-game-action.ts) reads the cookie, calls
   `createGame` and redirects to `/game/[gameId]` on success.
3. [The game page](game/%5BgameId%5D/page.tsx) loads the rules and this
   player's moves together. If the ID is malformed or the game is outside
   this player's history, the page returns 404. Opening another player's
   link does not enroll you in their game.
4. The page shares those rules with the word buttons. [The game layout](game/%5BgameId%5D/layout.tsx)
   lets both sides show the same error and wait for a move to finish before
   accepting another click.

## From dictionary text to a move

A **lane** shows the entry for the current word. On wide screens it also
shows the words the player visited to get there.
[RaceLane](game/%5BgameId%5D/race-lane.tsx) renders one lane for Regular
and two for Collide. On narrow portrait screens the target entry sits below the
start entry. Each entry scrolls independently.

- [WordRecordDisplay](game/%5BgameId%5D/word-record-display.tsx) keeps links
  for a single meaning beside its number. Links for a whole entry, such as
  synonyms, get a separate section. If all meanings are empty, the page opens
  the first section with text.
- [SectionTabs](game/%5BgameId%5D/section-tabs.tsx) measures each lane.
  When the tabs would overflow, a menu shows the current section. Resizing
  the window keeps the same section selected.
- [SensesDisplay](game/%5BgameId%5D/senses.tsx) preserves the dictionary's
  numbering even if the player hides definitions. If only meaning 12 has
  synonyms, the page can show 1–11 on one line and put the synonyms beside
  12. A meaning with a visible definition keeps its other sections behind
  a button. Without a definition, those sections appear immediately.
  A parent stays visible if any child has selected text.
- [RichTextRenderer](game/%5BgameId%5D/rich-text-renderer.tsx) leaves spaces,
  punctuation and disallowed words in the text. A button carries the word
  as displayed, its lemma and its part of speech in that sentence.
  Regular allows every tag. Collide disables some common words such as
  pronouns. The [game service](../lib/db/data/service.ts) defines the list.
- [The move action](../lib/db/data/actions.ts) reads the player ID from the
  cookie. Both lanes wait while a move is being saved. A word can be clickable
  even if it has no dictionary entry of its own. If the lookup fails, the
  page displays the reason and the history stays unchanged.
- [RaceHistory](game/%5BgameId%5D/race-history.tsx) counts displayed words,
  including the initial word. On smaller screens, use **History** beside
  the current word (a clock icon in narrow lanes). Each side of Collide
  has its own list. The newest word appears first, with the time since
  the previous word.
  [The completion dialog](game/%5BgameId%5D/game-completion-dialog.tsx)
  reports moves and total race time. **Same Settings** starts a fresh game.

## Interpreting a hint

[RouteHintPanel](game/%5BgameId%5D/route-hint-panel.tsx) asks
[the hint route](api/search-difficulty/route.ts) for a new estimate when the
words change. The browser supplies the game ID. The server retrieves the
player's latest words and sends them with the saved rules to the
[search service](../../../search_agent/README.md#try-both-game-modes).

The web server asks [POST /distance](../../../search_agent/api/README.md)
for a move count. In Collide, search adds the moves from both sides.
[The hint calculation](../lib/route-hint.ts) gives shorter distances
warmer labels. The browser never receives a list of future words.

If search finds a path of three moves, there may still be a two-move path.
The web server accepts three as the minimum only when search has ruled out
shorter paths and the graph matches the playable dictionary. Without that
match, the server treats a length as an estimate and a missing route as
inconclusive.

| What the player sees | What happened |
| --- | --- |
| Hot, Warm, Cool or Cold | The panel shows the move count. Hot covers 0–2 moves, Warm 3–4, Cool 5–7 and Cold 8 or more. |
| No route | Search exhausted the legal possibilities and proved that no route exists. |
| Search incomplete | Search reached a time or work limit without a route, or a backend returned no proof. |
| Offline | The panel could not obtain a usable answer. This includes a web request with a missing cookie or an unknown game. |

The web route returns HTTP 200 for a completed lookup, even for **No route**
or **Offline**. A 404 from the web route itself means it could not find this
player's game. It says nothing about whether a path exists.

## Review saved games

The completion dialog links to the private route review under `/explore/race/…`.
The server uses the browser cookie to find the player's own moves. Sharing
the URL alone does not give another browser access. The review shows one timeline with
elapsed times and any available per-position analysis. Histories without saved
position order use their original lane lists instead.

**Analyze route** queues missing work. The review refreshes eligible pending
results every three seconds while visible, for at most twenty refreshes per
pending period. It explains a missing dictionary match instead of polling a
result that retries cannot certify. The [exploration guide](../../../../docs/exploration.md)
explains the search outcomes, worker setup and Undo behavior.
