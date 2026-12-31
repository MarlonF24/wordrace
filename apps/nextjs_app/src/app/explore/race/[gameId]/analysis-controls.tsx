'use client';

/** Let players request a distance calculation and see when the worker saves an answer. */
import { useEffect, useState, useTransition } from 'react';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/ui/button';
import { requestAnalysis } from './analysis-action';

// Check at most twenty times while the page is visible. A player can resume checking later.
const MAX_REFRESHES = 20;
const REFRESH_INTERVAL_MS = 3_000;

/** Check for new results while a player is reading the review.
 * A manual refresh or successful analysis request starts another round of checks.
 *
 * @param props.gameId - Game in the current player's history.
 * @param props.pending - The worker may still save a result without another request.
 * @param props.canRequest - The server can accept a request to check missing distances.
 * @returns Buttons and progress messages while there is work to check, or nothing when finished.
 */
export function AnalysisControls({
    gameId,
    pending,
    canRequest,
}: {
    gameId: string;
    pending: boolean;
    canRequest: boolean;
}) {
    const router = useRouter();
    const [requesting, startRequest] = useTransition();
    const [refreshing, startRefresh] = useTransition();
    const [error, setError] = useState('');
    const [paused, setPaused] = useState(false);
    const [checkCycle, setCheckCycle] = useState(0);

    // Count only visible checks. The effect cleanup prevents overlapping timers after a restart.
    useEffect(() => {
        if (!pending) return;
        let refreshes = 0;
        const interval = setInterval(() => {
            if (document.visibilityState !== 'visible') return;
            router.refresh();
            if (++refreshes >= MAX_REFRESHES) {
                clearInterval(interval);
                setPaused(true);
            }
        }, REFRESH_INTERVAL_MS);
        return () => clearInterval(interval);
    }, [pending, router, checkCycle]);

    /** Show the latest saved result and restart automatic checks. */
    function refreshResults() {
        setError('');
        setPaused(false);
        setCheckCycle((current) => current + 1);
        startRefresh(() => router.refresh());
    }

    if (!pending && !canRequest && !error) return null;
    return (
        <div className="mb-6 space-y-3">
            <div className="flex flex-wrap gap-3">
                {canRequest && (
                    <Button
                        size="sm"
                        variant="outline"
                        disabled={requesting || refreshing}
                        onClick={() =>
                            startRequest(async () => {
                                setError('');
                                try {
                                    await requestAnalysis(gameId);
                                    refreshResults();
                                } catch {
                                    setError('Could not request analysis. Try again.');
                                }
                            })
                        }
                    >
                        {requesting ? 'Requesting…' : 'Analyze route'}
                    </Button>
                )}
                <Button size="sm" variant="outline" disabled={requesting || refreshing} onClick={refreshResults}>
                    {refreshing ? 'Refreshing…' : 'Refresh result'}
                </Button>
            </div>
            {pending && (
                <p role="status" className="text-xs text-muted-foreground">
                    {paused
                        ? 'Automatic checks paused. Refresh to check again.'
                        : 'Analysis is queued or running. Checking for updates…'}
                </p>
            )}
            {error && (
                <p role="alert" className="text-xs text-destructive">
                    {error}
                </p>
            )}
        </div>
    );
}
