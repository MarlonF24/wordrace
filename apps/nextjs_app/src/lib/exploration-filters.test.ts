/** Check what the Explore page will query after a player follows a link. */
import { expect, test } from 'bun:test';
import { explorationLink, MAX_HISTORY_PAGE, readExplorationFilters } from './exploration-filters';

test('a page number must be a whole number within the range the history query can read', () => {
    // Invalid or ambiguous input starts at the first page. Oversized requests stop at the last allowed page.
    for (const page of ['3x', '2.5', '0', '-1', ['2', '3']]) {
        expect(readExplorationFilters({ page }).page).toBe(1);
    }
    expect(readExplorationFilters({ page: String(MAX_HISTORY_PAGE + 1) }).page).toBe(MAX_HISTORY_PAGE);
});

test('paging keeps filters and switching views starts over at the first page', () => {
    const params = { scope: 'mine', word: 'dog', page: '3', mode: ['regular', 'collide'] };

    // Both links drop a repeated mode, as the URL parser does on the original page.
    const next = explorationLink(params, { page: 4 });
    expect(next.query).toEqual({ scope: 'mine', word: 'dog', page: '4' });
    const graph = explorationLink(params, { scope: 'mine', view: 'map' });
    expect(graph.query).toEqual({ scope: 'mine', word: 'dog', view: 'map' });
});

test('changing page size keeps the rule filter and starts over at page one', () => {
    const params = { page: '3', pageSize: '10', allRules: '1', word: 'dog' };
    const { query } = explorationLink(params, { pageSize: 50 });
    expect(readExplorationFilters(query)).toMatchObject({ page: 1, pageSize: 50, allRules: true, word: 'dog' });

    // A hand-edited URL cannot request an unlimited page or choose two sizes.
    for (const pageSize of ['0', '10000', '10x', ['10', '50']]) {
        expect(readExplorationFilters({ pageSize }).pageSize).toBe(20);
    }
});
