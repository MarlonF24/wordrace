/** Check the move counts and labels shown beside a race. */
import { expect, test } from 'bun:test';
import { hintForPaths } from './route-hint';

test('a regular route counts clicks, including zero when the player is already there', () => {
    expect(hintForPaths(['dog'])).toEqual({ category: 'Hot', steps: 0 });
    expect(hintForPaths(['dog', 'pet', 'cat'])).toEqual({ category: 'Hot', steps: 2 });
});

test('Collide adds the clicks on both sides and excludes both initial words', () => {
    // Two moves from dog and one from plant meet at life.
    expect(hintForPaths(['dog', 'animal', 'life'], ['plant', 'life'])).toEqual({ category: 'Warm', steps: 3 });
});

test('an empty path or two paths that never meet cannot supply a distance', () => {
    const offline = { category: 'Offline', steps: null } as const;
    expect(hintForPaths([])).toEqual(offline);
    expect(hintForPaths(['dog'], [])).toEqual(offline);
    expect(hintForPaths(['dog', 'pet'], ['cat', 'animal'])).toEqual(offline);
});
