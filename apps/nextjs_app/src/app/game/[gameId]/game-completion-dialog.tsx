"use client";

import Link from 'next/link';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { redirect } from "next/navigation";
import type { Game } from "@/lib/db/data/schema";
import { startGameAction } from "@/app/start-game-action";

/**
 * Show the result once both sides of the race end at the same word.
 *
 * The game page checks for a win before it renders this dialog. “Same Settings”
 * starts a fresh race with the original words and rules and no moves.
 *
 * @param props - The race and this player’s result.
 * @param props.game - The original race, including which word each side started from.
 * @param props.gamePlayerLink - Time in milliseconds and total moves across both sides.
 * The initial words do not count as moves.
 */
export function GameCompletionDialog({ game, gamePlayerLink }: {
    game: Game;
    gamePlayerLink: { durationMs: number; linkCount: number };
}) {
    // Drop the fraction of a second only for display. The saved time keeps it.
    const seconds = Math.floor(gamePlayerLink.durationMs / 1000);
    const moves = gamePlayerLink.linkCount;

    return (
        <Dialog open={true}>
            <DialogContent showCloseButton={false} className="max-h-[90dvh] overflow-y-auto wrap-anywhere bg-card text-card-foreground">
                <DialogHeader>
                    <DialogTitle><Badge variant="success" className="text-base">Found!</Badge></DialogTitle>
                </DialogHeader>

                <div className="min-w-0">
                    <DialogDescription className="text-base text-card-foreground">
                        Congratulations! You found {game.mode === "collide" ? (
                            <>a common word from <b>{game.startWord.toUpperCase()}</b> and <b>{game.targetWord.toUpperCase()}</b></>
                        ) : (
                            <><b>{game.targetWord.toUpperCase()}</b> from <b>{game.startWord.toUpperCase()}</b></>
                        )} in <b>{seconds}</b> {seconds === 1 ? "second" : "seconds"} using{" "}
                        <b>{moves}</b> {moves === 1 ? "link" : "links"}!
                    </DialogDescription>

                    <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:justify-center">
                        <Button onClick={() => startGameAction(game)}>Same Settings</Button>
                        <Button asChild variant="outline"><Link href={`/explore/race/${game.id}`}>Review your route</Link></Button>
                        <Button onClick={() => redirect("/")} variant="outline">New words</Button>
                    </div>
                </div>
            </DialogContent>
        </Dialog>
    );
}
