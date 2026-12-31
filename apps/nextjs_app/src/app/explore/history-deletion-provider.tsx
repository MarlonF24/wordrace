'use client';

/** Keep undo receipts across navigation using Radix's accessible toast primitives. */
import { createContext, useContext, useEffect, useState } from 'react';
import { Toast } from 'radix-ui';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/ui/button';
import { HISTORY_UNDO_MILLISECONDS, type HistoryDeletionReceipt } from '@/lib/history-deletion';
import { undoGameDeletionAction } from './deletion-actions';

const DeletionContext = createContext<((receipt: HistoryDeletionReceipt) => void) | null>(null);

/** Get the action that displays Undo for a server-issued deletion receipt.
 * Throw when used outside HistoryDeletionProvider. Receipts stay in memory across
 * client navigation; reloading the document discards the notification.
 */
export function useDeletionNotice() {
    const notify = useContext(DeletionContext);
    if (!notify) throw new Error('Saved-game deletion requires HistoryDeletionProvider.');
    return notify;
}

/** Keep Undo notifications alive across client navigation until their server deadlines.
 * The root layout mounts this provider once. Hovering a toast cannot extend Undo.
 * A full reload loses notifications but does not cancel server-side deletion.
 * This component requests restoration only; it never schedules physical removal.
 *
 * @param props.children - Application content that may publish deletion receipts.
 * @returns Content with persistent Undo toasts and recoverable restoration errors.
 */
export function HistoryDeletionProvider({ children }: { children: React.ReactNode }) {
    const [receipts, setReceipts] = useState<(HistoryDeletionReceipt & { durationMs: number })[]>([]);
    const [error, setError] = useState('');
    const [restoring, setRestoring] = useState(false);
    const router = useRouter();
    // Keep the visual notification and server deadline aligned, including while a toast is hovered.
    useEffect(() => {
        if (!receipts.length) return;
        const deadline = Math.min(...receipts.map((receipt) => receipt.expiresAt));
        const timeout = setTimeout(
            () => setReceipts((current) => current.filter((receipt) => receipt.expiresAt > Date.now())),
            Math.max(0, deadline - Date.now())
        );
        return () => clearTimeout(timeout);
    }, [receipts]);

    return (
        <DeletionContext.Provider
            value={(receipt) =>
                setReceipts((current) => [
                    ...current,
                    { ...receipt, durationMs: Math.max(0, receipt.expiresAt - Date.now()) },
                ])
            }
        >
            <Toast.Provider duration={HISTORY_UNDO_MILLISECONDS}>
                {children}
                {receipts.map((receipt) => (
                    <Toast.Root
                        key={receipt.token}
                        className="history-deletion-toast"
                        open
                        onOpenChange={(open) => {
                            if (!open) setReceipts((current) => current.filter((item) => item.token !== receipt.token));
                        }}
                    >
                        <div className="flex items-center justify-between gap-1 p-4">
                            <div>
                                <Toast.Title className="font-bold">Game deleted</Toast.Title>
                            </div>
                            <Toast.Action asChild altText="Undo deletion of this saved game">
                                <Button
                                    variant="outline"
                                    size="sm"
                                    disabled={restoring}
                                    onClick={async (event) => {
                                        // Radix normally closes an Action immediately. Keep the receipt visible
                                        // until restoration succeeds so a temporary failure can still be retried.
                                        event.preventDefault();
                                        setError('');
                                        // Prevent repeated clicks from replaying a receipt during the server request.
                                        setRestoring(true);
                                        try {
                                            await undoGameDeletionAction(receipt.gameId, receipt.token);
                                            setReceipts((current) =>
                                                current.filter((item) => item.token !== receipt.token)
                                            );
                                            router.refresh();
                                        } catch {
                                            setError('Could not undo deletion. The undo window may have expired.');
                                        } finally {
                                            setRestoring(false);
                                        }
                                    }}
                                >
                                    Undo
                                </Button>
                            </Toast.Action>
                        </div>
                        <div
                            aria-hidden="true"
                            className="history-undo-progress"
                            style={{ animationDuration: `${receipt.durationMs}ms` }}
                        />
                    </Toast.Root>
                ))}
                <Toast.Viewport className="history-deletion-viewport" />
                {error && (
                    <div
                        role="alert"
                        className="fixed bottom-4 left-4 z-50 border-2 border-destructive bg-card p-4 text-card-foreground"
                    >
                        <p>{error}</p>
                        <Button variant="outline" size="sm" onClick={() => setError('')}>
                            Dismiss
                        </Button>
                    </div>
                )}
            </Toast.Provider>
        </DeletionContext.Provider>
    );
}
