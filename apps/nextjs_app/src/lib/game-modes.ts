/**
 * Define the game modes in the order PostgreSQL uses for the game_mode enum.
 * The Python schema generator reads those values from PostgreSQL. The search
 * API then includes them in its generated TypeScript client.
 */

export const GAME_MODE_VALUES = ['regular', 'collide'] as const;

/** In Regular the target stays fixed. In Collide the player can move on either side. */
export type GameMode = (typeof GAME_MODE_VALUES)[number];

/** Use the same initial choice on the start form and when a database insert omits the mode. */
export const DEFAULT_GAME_MODE: GameMode = 'regular';

/** The start form explains the goal. The race history uses the arrow to show which sides can move. */
export const GAME_MODES: Record<GameMode, { label: string; description: string; arrow: string }> = {
    regular: {
        label: 'Regular',
        arrow: '→',
        description: 'Follow links to the target word.',
    },
    collide: {
        label: 'Collide',
        arrow: '↔',
        description: 'Move either side until both words match.',
    },
};

/** Accept a value from a form or URL only if it names a mode we can start. */
export function isGameMode(value: unknown): value is GameMode {
    return typeof value === 'string' && Object.hasOwn(GAME_MODES, value);
}
