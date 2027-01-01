'use client';

/** Start a fresh attempt with saved words and rules, showing recoverable setup errors. */
import { useState, useTransition } from 'react';
import { startGameAction } from '@/app/start-game-action';
import { Button } from '@/components/ui/button';
import type { ChallengeDefinition } from '@/lib/db/data/schema';

/** Replay a saved game's choices, or start a public challenge with hints hidden by default.
 *
 * @param props.rules - Challenge rules with optional hint visibility. Private games supply
 * their saved visibility; public challenge records omit this player-specific choice.
 * @param props.label - Button label; defaults to “Try this pair”.
 * @returns A replay button with pending state and any recoverable creation error.
 */
export function ReplayButton({
    rules,
    label = 'Try this pair',
}: {
    rules: ChallengeDefinition & { aiHintsEnabled?: boolean };
    label?: string;
}) {
    const [pending, startTransition] = useTransition();
    const [error, setError] = useState<string>();
    return (
        <div>
            <Button
                variant="default"
                size="sm"
                disabled={pending}
                onClick={() =>
                    startTransition(async () => {
                        setError(undefined);
                        const result = await startGameAction({
                            ...rules,
                            aiHintsEnabled: rules.aiHintsEnabled ?? false,
                        });
                        setError(result?.error);
                    })
                }
            >
                {pending ? 'Starting…' : label}
            </Button>
            {error && (
                <p role="alert" className="mt-2 max-w-xs text-xs text-destructive">
                    {error}
                </p>
            )}
        </div>
    );
}
