"use client";

import { addRaceStepAction } from "@/lib/db/data/actions";
import { useGame, usePlayer, useError, usePending } from "@/components/context";
import { type RichText, type RichToken } from "@/lib/db/dictionary/types";

/**
 * Show stored dictionary text and make words clickable when their parts of speech are allowed.
 *
 * Literal strings preserve punctuation and spacing. Tokens carry the part of
 * speech assigned by Wink NLP; the same game rule applies in definitions,
 * examples, and related-word fields. Dictionary availability is checked after
 * a click. The side prop selects which move history receives the word.
 */
export function RichTextRenderer({
    tokens,
    side,
}: {
    tokens: RichText;
    side: "start" | "target";
}) {
    const game = useGame();

    return (
        <>
            {tokens.map((token, index) => {
                const displayString = typeof token === "string" ? token : token.w;

                if (typeof token === "string" || !game.availablePos[token.p]) {
                    return (
                        <span key={index} className="whitespace-pre-wrap">
                            {displayString}
                        </span>
                    );
                }

                return (
                    <WordButton key={index} token={token} side={side}>
                        {displayString}
                    </WordButton>
                );
            })}
        </>
    );
}

/**
 * Submit a displayed word as the next move on the specified side of the race.
 *
 * Send the displayed form, base form, and part of speech so the server can apply
 * the game's rules. Show returned dictionary lookup errors without saving a move.
 * The shared pending state disables clicks while the action is running.
 */
export function WordButton({
    token,
    children,
    side,
}: {
    token: RichToken;
    children: React.ReactNode;
    side: "start" | "target";
}) {
    const game = useGame();
    const player = usePlayer();
    const { isPending, startTransition } = usePending();
    const { setError } = useError();

    return (
        <button
            disabled={isPending}
            onClick={() => {
                setError(null);
                startTransition(async () => {
                    try {
                        const result = await addRaceStepAction(game.id, player.id, token, side);
                        if (!result.success) {
                            setError(result.error);
                        }
                    } catch (e) {
                        console.error("Could not add race step:", e);
                        setError("An unexpected error occurred. Please try again.");
                    }
                });
            }}
            className="hover:underline hover:text-primary transition-colors cursor-pointer text-left inline-block disabled:opacity-50"
        >
            {children}
        </button>
    );
}
