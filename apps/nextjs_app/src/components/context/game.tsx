"use client";

import { createContext, useContext } from "react";
import { gameTable } from "@/lib/db/data";
import { type InferSelectModel } from "drizzle-orm";

/**
 * Full selected game row, including its UUID and rules, shared with client components.
 * Field meanings are defined on gameTable; the value is null outside a provider.
 */
export const GameContext = createContext<InferSelectModel<typeof gameTable> | null>(null);


/**
 * Make the loaded game's rules and endpoints available to client descendants.
 *
 * @param props - Game row and content that uses it.
 * @param props.value - Full selected gameTable row, not just its UUID.
 * @param props.children - Components allowed to read this game through useGame.
 */
export function GameProvider({ children, value }: { children: React.ReactNode; value: InferSelectModel<typeof gameTable> }) {
    return (
        <GameContext.Provider value={value}>
            {children}
        </GameContext.Provider>
    )
}

/**
 * Read the loaded game row from the nearest GameProvider.
 *
 * @returns Full game settings and generated field unions from gameTable.
 * @throws Error when the component has no GameProvider ancestor.
 */
export function useGame() {
    const game = useContext(GameContext);

    if (!game) throw new Error("useGame must be used within a GameProvider");

    return game;
}