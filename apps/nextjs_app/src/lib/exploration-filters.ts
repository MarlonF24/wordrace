/** Interpret links to Explore and keep filters when players switch views or pages. */
import { isGameMode, type GameMode } from './game-modes';
import { SELECTABLE_LEXICAL_KEYS, type SelectableLexicalKey } from './db/dictionary/types';

/** Limit how many rows a request can ask PostgreSQL to skip. */
export const MAX_HISTORY_PAGE = 1000;

/** Next.js supplies an array when a URL contains the same parameter more than once. */
export type ExplorationParams = Record<string, string | string[] | undefined>;

/** Filters shared by public records, personal history and the graph view.
 * Construct these with readExplorationFilters before passing external URL values
 * to a query. Each view uses the sort options it offers on the form.
 */
export interface ExplorationFilters {
    /** Find this text in either starting word, ignoring case. Use at most 100 characters. */
    word: string;
    /** Omit to include both Regular and Collide. */
    mode?: GameMode;
    /** Match how a game handles clicks, regardless of how the player typed the starting words. */
    form: 'all' | 'lemma' | 'displayed';
    /** Include games where this section is enabled, even alongside other sections. */
    field?: SelectableLexicalKey;
    /** Require a verified finish for public records. In personal history any finish counts. */
    completed: boolean;
    /** Keep public records this player has tried. Personal history already includes only their games. */
    mine: boolean;
    /** Both lists can show recent games first. Records also sort by distance and history by moves. */
    sort: 'distance' | 'recent' | 'moves';
    /** Page numbers start at 1. The graph always uses the most recent matching games. */
    page: number;
}

/** Read the choices a player made on the Explore form.
 *
 * @param params - URL parameters, including any repeated or unrecognized values.
 * @returns Filters ready for the history or records query. Only "1" enables a
 * checkbox. Missing, invalid and repeated values use the form defaults.
 */
export function readExplorationFilters(params: ExplorationParams): ExplorationFilters {
    // Ignore arrays instead of guessing which repeated query value the player intended.
    const value = (key: string) => (typeof params[key] === 'string' ? params[key] : undefined);
    const mode = value('mode');
    const form = value('form');
    const field = value('field');
    const sort = value('sort');

    // Reject partial numbers like "3x" and keep the offset within the query limit.
    const pageText = value('page') ?? '';
    const page = /^\d+$/.test(pageText) ? Number(pageText) : 1;

    // Check names against the same choices used by the game and dictionary.
    return {
        word: (value('word') ?? '').trim().slice(0, 100),
        mode: isGameMode(mode) ? mode : undefined,
        form: form === 'lemma' || form === 'displayed' ? form : 'all',
        field: SELECTABLE_LEXICAL_KEYS.find((key) => key === field),
        completed: value('completed') === '1',
        mine: value('mine') === '1',
        sort: sort === 'recent' || sort === 'moves' ? sort : 'distance',
        page: Math.min(MAX_HISTORY_PAGE, Math.max(1, page)),
    };
}

/**
 * Keep the current filters when linking to another page or view of Explore.
 *
 * @param params - Current URL parameters. Ignore repeated keys, just as the filters do.
 * @param destination - A page in the current view, or a new view starting at page one.
 * @returns A Next.js link that keeps any selected game available when switching back to the graph.
 */
export function explorationLink(
    params: ExplorationParams,
    destination: { page: number } | { scope: 'global' | 'mine'; view: 'list' | 'map' }
) {
    // Drop the previous page even when we switch to the graph, which has no pages.
    const query: Record<string, string> = {};
    for (const [key, value] of Object.entries(params)) {
        if (key !== 'page' && typeof value === 'string') query[key] = value;
    }

    // Keep the link values in the same string form Next.js supplies when reading the URL.
    if ('page' in destination) query.page = String(destination.page);
    else {
        query.scope = destination.scope;
        query.view = destination.view;
    }
    return { pathname: '/explore', query };
}
