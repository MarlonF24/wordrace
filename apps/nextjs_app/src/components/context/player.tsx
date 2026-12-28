"use client";

import { createContext, useContext } from "react";
import { type InferSelectModel } from "drizzle-orm";
import { playerTable } from "@/lib/db/data";


/**
 * Full selected playerTable row for the current browser identity, or null outside
 * a provider. This context does not contain game membership or move histories.
 */
export const PlayerContext = createContext<InferSelectModel<typeof playerTable> | null>(null);

/**
 * Make the cookie-identified player row available to client components.
 *
 * @param props - Player row and application content that uses it.
 * @param props.value - Selected playerTable row, including its UUID and creation time.
 * @param props.children - Descendants that can obtain the player through usePlayer.
 */
export function PlayerProvider({ children, value }: { children: React.ReactNode; value: InferSelectModel<typeof playerTable> }) {
    return (
        <PlayerContext.Provider value={value}>
            {children}
        </PlayerContext.Provider>
    )
}

/**
 * Read the player row loaded for this browser identity.
 *
 * @returns The nearest PlayerProvider's playerTable row, not just its ID string.
 * @throws Error when the component is not wrapped by PlayerProvider.
 */
export function usePlayer() {
    const player = useContext(PlayerContext);

    if (!player) throw new Error("usePlayer must be used within a PlayerProvider");

    return player;
}