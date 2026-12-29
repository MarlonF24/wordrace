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
3. [The game layout](game/%5BgameId%5D/layout.tsx) shares the game settings,
   errors and pending move state among the buttons. [The page](game/%5BgameId%5D/page.tsx)
   loads this player's progress. Opening the URL alone does not enroll
   another player.

## From dictionary text to a move

A **lane** shows the entry for the current word. On wide screens it also
shows the words the player visited to get there.
[RaceLane](game/%5BgameId%5D/race-lane.tsx) renders one lane for Normal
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
  Normal allows every tag. Collide disables some common words such as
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

[The hint calculation](../lib/route-hint.ts) counts moves in the returned
route. In Collide it adds the moves from both sides. A shorter route gets a
warmer label. The search can stop before it finds the shortest route.

| What the player sees | What happened |
| --- | --- |
| Hot, Warm, Cool or Cold | The search returned a route and the panel shows its length. |
| No route | The search service returned 404. It may have run out of time or work before finding a route. |
| Offline | The panel could not obtain a usable answer. This includes a web request with a missing cookie or an unknown game. |

The web route returns HTTP 200 for a completed lookup, even for **No route**
or **Offline**. A 404 from the web route itself means it could not find this
player's game. It says nothing about whether a path exists.
