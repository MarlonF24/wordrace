/** Draw an arrow for each move a player made in their saved games. */
import type { RaceStep } from './db/data/schema';

/** One saved game with a separate list of words for each side.
 * Each history starts with its initial word and follows outgoing clicks in order.
 * In Regular, targetLinks contains only the fixed target. id identifies the game
 * when the player selects a connection. The order of the words determines the moves.
 */
export interface GraphRace {
    id: string;
    startWord: string;
    targetWord: string;
    startLinks: RaceStep[];
    targetLinks: RaceStep[];
}
/** The game selector needs only the ID and the two words the race started with. */
export type GraphGameSummary = Pick<GraphRace, 'id' | 'startWord' | 'targetWord'>;

/** One distinct spelling retained from the supplied histories. */
export interface WordGraphNode {
    /** Word used both as the displayed label and the link endpoint identifier. */
    id: string;
    /** Occurrences across both lanes and all games, including initial words and revisits.
     * Two Collide lanes ending at “pet” contribute two visits to “pet”.
     */
    visits: number;
}
/** An arrow represents a move the player made in one or more games, possibly under different rules. */
export interface WordGraphLink {
    /** Word the player clicked from. */
    source: string;
    /** Word the player reached. A move in the opposite direction has its own arrow. */
    target: string;
    /** Times the player made this move, including repeated uses within the same game. */
    count: number;
    /** Games where this move occurred, listed once each in the order we read them. */
    gameIds: string[];
}
/** Words and moves to draw. Both words of every move appear in nodes. */
export interface WordGraphData {
    nodes: WordGraphNode[];
    links: WordGraphLink[];
    /** True when the node limit omitted a word, not when the caller limited game history. */
    truncated: boolean;
}
/** Maximum distinct words retained for one graph render. */
export const GRAPH_NODE_LIMIT = 500;
/** How many recent games the graph view reads before counting visits and moves. */
export const GRAPH_GAME_LIMIT = 100;

/** Count visits to words and moves between them on each side of a race.
 * A Collide game with dog → pet and cat → pet adds two visits to pet.
 * It never adds a move from pet to cat.
 *
 * @param races - Saved games in display order. The caller chooses how many to include.
 * Each side contributes its initial word even if the player made no moves.
 * @param nodeLimit - Maximum distinct words to display. Keep the first words
 * encountered, reading the start side before the target side of each game.
 * @returns Counts and game IDs for moves between displayed words. If a word is
 * omitted, both moves touching it disappear. The input histories stay unchanged.
 */
export function buildWordGraph(races: GraphRace[], nodeLimit = GRAPH_NODE_LIMIT): WordGraphData {
    const nodes = new Map<string, WordGraphNode>();
    const links = new Map<string, WordGraphLink>();
    let truncated = false;

    // Each lane contains outgoing clicks. Reversing the target lane would invent moves.
    for (const race of races) {
        for (const history of [race.startLinks, race.targetLinks]) {
            for (const [index, step] of history.entries()) {
                // After reaching the limit, still count visits to words already on the graph.
                let node = nodes.get(step.word);
                if (!node) {
                    if (nodes.size >= nodeLimit) {
                        truncated = true;
                        continue;
                    }
                    node = { id: step.word, visits: 0 };
                    nodes.set(step.word, node);
                }
                node.visits++;

                // Read the previous word from the original history. Skipping a hidden
                // word must never turn two separate moves into a single arrow.
                const previous = history[index - 1];
                if (!previous || !nodes.has(previous.word)) continue;

                // A repeated move adds to the count but lists the game only once.
                const key = JSON.stringify([previous.word, step.word]);
                const link = links.get(key) ?? { source: previous.word, target: step.word, count: 0, gameIds: [] };
                link.count++;
                if (!link.gameIds.includes(race.id)) link.gameIds.push(race.id);
                links.set(key, link);
            }
        }
    }
    return { nodes: [...nodes.values()], links: [...links.values()], truncated };
}
