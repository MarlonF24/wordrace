/** Browser-safe game-mode values and labels shared with the database schema. */

export const GAME_MODE_VALUES = ['normal', 'collide'] as const;

/**
 * One supported mode name persisted on gameTable: normal follows a route to the
 * fixed target; collide extends both outgoing histories toward a shared word.
 */
export type GameMode = (typeof GAME_MODE_VALUES)[number];

/**
 * Player-facing names and explanations indexed by GameMode. Each label is a short
 * radio-option title, and description explains its goal or click restrictions.
 */
export const GAME_MODES: Record<GameMode, { label: string; description: string }> = {
    normal: {
        label: 'Normal',
        description: 'Race from Start to Target',
    },
    collide: {
        label: 'Collide',
        description: 'Meet in the middle; filler words are not clickable',
    },
};
