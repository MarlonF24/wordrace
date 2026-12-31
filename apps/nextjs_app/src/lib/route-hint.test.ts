/** Protect proof labels and distance categories without relying on solver paths. */
import { expect, test } from 'bun:test';
import { hintForDistance } from './route-hint';

const metadata = { graph_id: 'snapshot', stop_reason: 'proved' };

test('zero moves is a real minimum and an upper bound remains explicitly approximate', () => {
    expect(hintForDistance({ ...metadata, status: 'exact', distance: 0 })).toEqual({
        category: 'Hot',
        steps: 0,
        exact: true,
    });
    expect(hintForDistance({ ...metadata, status: 'route_found', distance: 3 })).toEqual({
        category: 'Warm',
        steps: 3,
        exact: false,
    });
});

test('category boundaries are independent of proof status', () => {
    for (const [distance, category] of [
        [2, 'Hot'],
        [4, 'Warm'],
        [7, 'Cool'],
        [8, 'Cold'],
    ] as const) {
        expect(hintForDistance({ ...metadata, status: 'exact', distance }).category).toBe(category);
    }
});

test('an interrupted search is distinct from proved unreachability', () => {
    expect(hintForDistance({ ...metadata, status: 'incomplete', distance: null })).toEqual({
        category: 'Search incomplete',
        steps: null,
    });
    expect(hintForDistance({ ...metadata, status: 'unreachable', distance: null })).toEqual({
        category: 'No route',
        steps: null,
    });
});
