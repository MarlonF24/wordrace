
import { GameProvider } from "@/components/context/game";
import { ErrorProvider, PendingProvider } from "@/components/context";
import { DATA_DB } from "@/lib/db";
import type { Metadata } from "next";


/** Keep player-specific race pages out of search results. */
export const metadata: Metadata = {
    robots: {
        index: false,
        follow: true,
    }
};


/**
 * Load the game's rules and provide shared client state to its page.
 *
 * @param props - Nested route content and dynamic-route parameters.
 * @param props.children - Game content that needs game, error, and pending contexts.
 * @param props.params - Promise resolving to the requested gameId.
 * @returns GameProvider, ErrorProvider, and PendingProvider around the children.
 * @throws Error when the game ID has no saved game. Player membership is checked
 * by GamePage rather than by this shared layout.
 */
export default async function Layout({
    children,
    params,
}: {
    children: React.ReactNode;
    params: Promise<{ gameId: string }>
}) {
    // Load rules for the requested game; player-specific progress is loaded by the page.
    const { gameId } = await params;

    const game = await DATA_DB.db.query.gameTable.findFirst({
        where: { id: gameId }
    });

    // Do not mount game contexts with missing rule data.
    if (!game) {
        throw new Error("Game not found");
    }

    return (
        <GameProvider value={game}>
            <ErrorProvider>
                <PendingProvider>
                    {children}
                </PendingProvider>
            </ErrorProvider>
        </GameProvider>
    )
}
