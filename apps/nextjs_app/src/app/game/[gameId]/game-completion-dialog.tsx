"use client";

import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { redirect } from "next/navigation";
import { type InferSelectModel } from "drizzle-orm";
import { type gameTable } from "@/lib/db/data/schema";
import { startGameAction } from "@/app/start-game-action";

/**
 * Show completion statistics and actions for starting another race.
 *
 * The parent decides when the player's race is complete. This component always
 * opens its dialog and disables its close button.
 *
 * @param props - Game setup and the completed player's derived statistics.
 * @param props.game - Original endpoints, mode, and rule selections. Same Settings
 * passes these values to startGameAction while omitting the previous game ID.
 * @param props.gamePlayerLink - PostgreSQL-derived result fields for this player.
 * @param props.gamePlayerLink.durationMs - Elapsed race duration in milliseconds;
 * the dialog displays the whole-second portion.
 * @param props.gamePlayerLink.linkCount - Moves across both histories, excluding roots.
 * @returns The completion dialog; it does not calculate whether the race is won.
 */
export function GameCompletionDialog({ game, gamePlayerLink }: { game: InferSelectModel<typeof gameTable>; gamePlayerLink: { durationMs: number; linkCount: number } }) {

    // Convert the database's millisecond duration to whole seconds for display.
    const seconds = Math.floor(gamePlayerLink.durationMs / 1000);

    return (
        <Dialog open={true}>
            <DialogContent showCloseButton={false}>
                <DialogHeader>
                    <DialogTitle>Found!</DialogTitle>
                </DialogHeader>

                <div className="found-popup">
                    {game.mode === "collide" ? (
                        <p>
                            Congratulations! You found a common word from <b>{game.targetWord.toUpperCase()}</b> and <b>{game.startWord.toUpperCase()}</b> in <b>{seconds}</b> seconds using <b>{gamePlayerLink.linkCount}</b> links!
                        </p>
                    ) : (
                        <p>
                            Congratulations! You found <b>{game.targetWord.toUpperCase()}</b> from <b>{game.startWord.toUpperCase()}</b> in <b>{seconds}</b> seconds using <b>{gamePlayerLink.linkCount}</b> links!
                        </p>
                    )}

                    <br/>
                    
                    <div className="flex flex-row  gap-5">
                        <Button onClick={() => {
                            // Omit the id for the new game to get a new one
                            const { id, ...settings } = game;
                            startGameAction(settings);
                            }
                        }>Same Settings</Button>
                        <Button onClick={() => redirect("/")} >Welcome Page</Button>
                    </div>


                </div>
            </DialogContent>
        </Dialog>
    );
}