"use client";

import { addRaceStepAction } from "@/lib/db/data/actions";
import { useGame, usePlayer, useError, usePending } from "@/components/context";
import { type RichText, type RichToken } from "@/lib/db/dictionary/types";

/**
 * Render dictionary text and enable clicks only for allowed token parts of speech.
 *
 * Literal strings preserve spacing and punctuation. RichToken objects supply the
 * spelling, base form, and contextual POS; dictionary existence is checked after
 * a click by addRaceStepAction, not by this renderer.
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
 * @returns A word button using game/player identities from their context providers.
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
    // Read shared identities and action state so both race lanes coordinate clicks.
    const game = useGame();
    const player = usePlayer();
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
                        const result = await addRaceStepAction(game.id, player.id, token, side);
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
