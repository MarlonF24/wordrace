"use client";

import { addRaceStepAction } from "@/lib/db/data/actions";
import { useGame, useError, usePending } from "@/components/context";
import { type RichText, type RichToken } from "@/lib/db/dictionary/types";

/**
 * Render dictionary text and enable clicks only for allowed token parts of speech.
 *
 * The player always sees the original spelling, such as “eats”. The button
 * sends both “eats” and its base form “eat”. After the click the server uses
 * the saved game rule to choose which word to look up in the dictionary.
 *
 * @param props - Text and the history that should receive its word clicks.
 * @param props.tokens - RichText items in source order; see {@link RichToken} for token fields.
 * @param props.side - start extends the start history; target extends the second
 * history in collide mode. Every nested word button receives the same side.
 * @returns Text spans and enabled word buttons in their original order.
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
                // Use original token spelling for display regardless of the game's lookup form.
                const displayString = typeof token === "string" ? token : token.word;

                // Keep literal text and disabled POS tokens visible without turning them into moves.
                if (typeof token === "string" || !game.availablePos[token.pos]) {
                    return (
                        <span key={index} className="whitespace-pre-wrap">
                            {displayString}
                        </span>
                    );
                }

                // Pass the original token to the action so the server can apply saved game rules.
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
 * Submit one displayed token as a move for the current player and game.
 *
 * The server chooses the displayed/base form according to the saved game rules.
 * Expected dictionary lookup failures are shown through ErrorProvider. Shared
 * PendingProvider state disables further clicks while the action is running.
 *
 * @param props - Token, visible content, and destination history for the action.
 * @param props.token - RichToken carrying both possible word forms and its POS.
 * @param props.children - Visible button content, normally token.word.
 * @param props.side - Player history to extend: start or target.
 * @returns A button that sends the word to the server for the player identified by the cookie.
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
    // Both sides share the pending state so only one move is submitted at a time.
    const game = useGame();
    const { isPending, startTransition } = usePending();
    const { setError } = useError();

    return (
        <button
            disabled={isPending}
            onClick={() => {
                // Clear the previous lookup message before processing this new move attempt.
                setError(null);
                startTransition(async () => {
                    try {
                        // Wait for server validation and history update before treating the click as successful.
                        const result = await addRaceStepAction(game.id, token, side);
                        // Expected dictionary failures are returned as public data rather than thrown errors.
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
