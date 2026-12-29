"use server";

import { redirect } from "next/navigation";
import { DATA_DB } from "@/lib/db";
import { getPlayerIdFromCookie } from "@/lib/server/player-cookie";

/**
 * Start a new race with the submitted words and rules. The player ID
 * comes from this request's cookie, including when replaying a game.
 *
 * Return a message when creation fails. On success, redirect the browser
 * straight to the new game.
 */
export const startGameAction = async (
    gameData: DATA_DB.GameSettings,
) => {
    // Ignore any player details supplied alongside the form.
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

    // Next.js implements a redirect by throwing. Keep it outside the catch above.
    redirect(`/game/${gameId}`);
}
