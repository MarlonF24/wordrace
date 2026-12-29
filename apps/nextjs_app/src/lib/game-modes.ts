/** The start form and the database use these names to identify each way to play. */

export const GAME_MODE_VALUES = ['normal', 'collide'] as const;

/** In Normal the target stays fixed. In Collide the player can move on either side. */
export type GameMode = (typeof GAME_MODE_VALUES)[number];

/** Explain the goal of each mode next to its button on the start form. */
export const GAME_MODES: Record<GameMode, { label: string; description: string }> = {
    normal: {
        label: 'Normal',
        description: 'Follow links from the start word to the target word.',
    },
    collide: {
        label: 'Collide',
        description: 'Follow links from both sides until the words match. Some words, such as pronouns, are disabled.',
    },
};
