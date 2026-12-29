"use client";

import { addRaceStepAction } from "@/lib/db/data/actions";
import { useGame, useError, usePending } from "@/components/context";
import { type RichText, type RichToken } from "@/lib/db/dictionary/types";

/**
 * Turn a word into a button when the game allows its part of speech.
 *
 * The player always sees the original spelling, such as “eats”. The button
 * sends both “eats” and its lemma “eat”. After the click the server uses
 * the saved game rule to choose which word to look up in the dictionary.
 *
 * @param props - Text and the history that should receive its word clicks.
 * @param props.tokens - Words and literal text in reading order. Only
 * {@link RichToken} objects can become buttons.
 * @param props.side - History to extend. Only Collide allows moves from the target.
 * @returns The original text with buttons for words the player can click.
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

                // Leave spaces, punctuation and words the game excludes in the sentence.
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
 * Ask the server to save a move when the player clicks this word.
 *
 * The server chooses the displayed spelling or lemma using the saved game rules.
 * Both sides disable their word buttons until the request finishes. If the
 * dictionary lookup fails, the page shows the server's message.
 *
 * @param props - The word to show and the side it belongs to.
 * @param props.token - The displayed spelling, its lemma and the word's
 * part of speech in this sentence.
 * @param props.children - Button label, normally `token.word`.
 * @param props.side - History to extend when the move succeeds.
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
                        const result = await addRaceStepAction(game.id, token, side);

                        // The server returns a message the player can act on
                        // when a word has no usable entry for this race.
                        if (!result.success) {
                            setError(result.error);
                        }
                    } catch (e) {
                        console.error("Could not add race step:", e);
                        setError("An unexpected error occurred. Please try again.");
                    }
                });
            }}
            className="text-race-board underline decoration-dotted underline-offset-4 hover:bg-primary hover:text-primary-foreground focus-visible:bg-primary focus-visible:text-primary-foreground transition-colors cursor-pointer text-left inline-block max-w-full wrap-anywhere disabled:opacity-50"
        >
            {children}
        </button>
    );
}
