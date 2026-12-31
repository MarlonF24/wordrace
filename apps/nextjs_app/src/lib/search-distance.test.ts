/** Protect the external distance boundary from malformed proof metadata and accidental route disclosure. */
import { expect, test } from 'bun:test';
import { distanceForDictionary, parseDistanceResponse } from './search-distance';

const exact = { status: 'exact', distance: 0, graph_id: 'snapshot', stop_reason: 'proved' } as const;

test('accept a zero-distance proof and select only the distance contract fields', () => {
    expect(parseDistanceResponse({ ...exact, start_path: ['private'] })).toEqual(exact);
    expect(parseDistanceResponse({ ...exact, status: 'unreachable', distance: null }).distance).toBeNull();
});

test('only a matching dictionary can confirm a minimum or rule out every route', () => {
    const noRoute = { ...exact, status: 'unreachable', distance: null } as const;
    expect(distanceForDictionary(exact, 'snapshot')).toEqual(exact);
    expect(distanceForDictionary(noRoute, 'snapshot')).toEqual(noRoute);

    // Keep an estimate, including zero, but never claim certainty for another version.
    for (const version of ['', 'older']) {
        expect(distanceForDictionary(exact, version)).toMatchObject({ status: 'route_found', distance: 0 });
        expect(distanceForDictionary(noRoute, version)).toMatchObject({ status: 'incomplete', distance: null });
    }
});

test('reject missing metadata, unknown outcomes and invalid move counts', () => {
    for (const value of [
        null,
        {},
        { ...exact, graph_id: undefined },
        { ...exact, status: 'success' },
        { ...exact, distance: -1 },
        { ...exact, distance: 1.5 },
        { ...exact, distance: Infinity },
        { ...exact, distance: null },
        { ...exact, status: 'incomplete' },
    ]) {
        expect(() => parseDistanceResponse(value)).toThrow();
    }
});
