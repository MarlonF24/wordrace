'use client';

import { createContext, useContext } from 'react';
import type { Game } from '@/lib/db/data/schema';

/**
 * The game page gives every word button the same rules. Outside the
 * page there is no current game, so the context starts as null.
 */
export const GameContext = createContext<Game | null>(null);

/**
 * Share the game loaded for this URL with the controls in both lanes.
 *
 * @param props.value - Saved game with the rules both sides must follow.
 * @param props.children - Controls that need to read these rules.
 * @returns The controls with the current game available through useGame().
 */
export function GameProvider({ children, value }: { children: React.ReactNode; value: Game }) {
    return <GameContext.Provider value={value}>{children}</GameContext.Provider>;
}

/**
 * Read the game's ID, initial words and rules. Each player's progress
 * is stored separately.
 *
 * @returns The game supplied by the nearest GameProvider.
 * @throws Error if the component is outside GameProvider.
 */
export function useGame() {
    const game = useContext(GameContext);

    if (!game) throw new Error('useGame must be used within a GameProvider');

    return game;
}
