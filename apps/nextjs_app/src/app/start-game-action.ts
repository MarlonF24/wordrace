"use server";

import { redirect } from "next/navigation";
import { DATA_DB } from "@/lib/db";
import { getPlayerIdFromCookie } from "@/lib/server/player-cookie";

/**
 * Create a game from the submitted form state and redirect into the game route.
 *
 * `redirect` throws internally in Next.js, so game creation is isolated from the
 * redirect call. Creation errors are returned to the client form as plain state.
 *
 * @param gameData - Validated game options submitted by the client form.
 * @returns An error message when creation fails; successful creation redirects
 * to the new game page.
 */
export const startGameAction = async (
    gameData: DATA_DB.GameInsert,
) => {
    const playerId = await getPlayerIdFromCookie();
    
    let gameId: string;
    
    try {
        const game = await DATA_DB.createGame(playerId, gameData);
        gameId = game.id;
    } catch (error) {
        console.error("Error creating game:", error);
        return {
            error: error instanceof Error
                ? error.message
                : "An error occurred while creating the game",
        };
    }

    redirect(`/game/${gameId}`);
} 
