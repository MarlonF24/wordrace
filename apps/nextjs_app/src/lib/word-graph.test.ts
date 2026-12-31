/** Check which moves and games a player sees when exploring their word graph. */
import { expect, test } from 'bun:test';
import { buildWordGraph, type GraphRace } from './word-graph';

const race: GraphRace = {
    id: 'one',
    startWord: 'dog',
    targetWord: 'cat',
    startLinks: [
        { word: 'dog', timestamp: 0 },
        { word: 'pet', timestamp: 1 },
    ],
    targetLinks: [
        { word: 'cat', timestamp: 0 },
        { word: 'pet', timestamp: 1 },
    ],
};

test('Collide arrows point toward the meeting word and list every game that used the move', () => {
    const map = buildWordGraph([race, { ...race, id: 'two' }]);
    expect(map.links).toEqual([
        { source: 'dog', target: 'pet', count: 2, gameIds: ['one', 'two'] },
        { source: 'cat', target: 'pet', count: 2, gameIds: ['one', 'two'] },
    ]);
    expect(map.nodes.find((node) => node.id === 'pet')?.visits).toBe(4);
});

test('the word limit drops moves through a hidden word and keeps later visits', () => {
    // The limit hides "home" between two visible words. Drawing pet → dog would invent a move.
    const startLinks = [...race.startLinks, { word: 'home', timestamp: 2 }, { word: 'dog', timestamp: 3 }];
    const map = buildWordGraph([{ ...race, startLinks }], 2);
    expect(map.truncated).toBe(true);
    expect(map.nodes).toEqual([
        { id: 'dog', visits: 2 },
        { id: 'pet', visits: 2 },
    ]);
    expect(map.links).toEqual([{ source: 'dog', target: 'pet', count: 1, gameIds: ['one'] }]);
});

test('before the first move both words appear without an arrow', () => {
    const initial = buildWordGraph([
        { ...race, startLinks: race.startLinks.slice(0, 1), targetLinks: race.targetLinks.slice(0, 1) },
    ]);
    expect(initial.nodes).toHaveLength(2);
    expect(initial.links).toHaveLength(0);
});
