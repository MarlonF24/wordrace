# Ask how many moves remain

A player at **dog** wants to reach **cat**. Suppose “pet” appears in the
definition of dog, and “cat” appears in the definition of pet. Search can
find the path dog → pet → cat. The hint needs just the number **2**.

Use `POST /distance` for hints and saved race reviews. Send the words the
player has reached, even if they differ from the words that began the game.
This example allows nouns in definitions and follows the displayed spelling.

```json
{
  "start": "dog",
  "target": "cat",
  "mode": "regular",
  "constraints": {
    "lemmatized": false,
    "available_lexical_fields": ["glosses"],
    "available_pos": ["NOUN"]
  }
}
```

In `collide` mode each side can move. If dog and cat both lead to pet,
the distance is still two moves. Each side took one move. The starting
words cost nothing. Send `"verify": true` to request the limits for
background analysis. The default is false.

## Read the response

A completed request returns HTTP 200 even if search found no path.
Read `status` before interpreting `distance`.

| Status | Distance | What search established on this graph |
| --- | --- | --- |
| `exact` | 2 in the example | Two moves suffice and no shorter route exists. |
| `route_found` | 2 in the example | A two-move route exists. A shorter one may exist too. |
| `unreachable` | `null` | No route satisfies these rules. |
| `incomplete` | `null` | Search found no route and could not rule one out. |

`stop_reason` explains why search stopped. For example, a timeout can leave
either a route of unknown quality or no route at all. `graph_id` identifies
the saved dictionary links used for search. The web app checks that ID
before claiming a minimum or telling a player there is no route.

For internal diagnostics, `POST /search` returns `start_path` in place of
`distance`. `POST /collide-search` returns both `start_path` and `target_path`
in click order. These endpoints choose the mode by URL. Keep them private.
[Try both modes locally](../README.md#try-both-game-modes).

## Follow a request through the code

1. [The HTTP handlers](controller.py) load the configured search at startup.
   [The request models](models.py) lowercase the two words and read the rules.
2. [SearchService](search_service.py) looks for a confirmed answer for this
   graph, mode, ordered word pair and rules. On a miss it runs the search.
   The default algorithm allows more work for verification. The learned and
   igraph options use the same search settings for both kinds of request.
3. [The result types](../search/contracts.py) check that paths agree with the
   status and that Collide paths meet. The service checks that the paths
   belong to the requested words. If a saved result fails these checks, the
   service searches again. [The cache](../db/search/README.md) keeps confirmed answers.
4. `DistanceResponse.from_result` reads the move count from the result.
   It leaves the path words out of the web response. Internal logs can
   contain the paths and say whether the answer came from search or storage.
