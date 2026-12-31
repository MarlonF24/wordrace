'use client';

/** Confirm before hiding a saved game and let the player undo the deletion after changing pages. */
import { useState, useTransition } from 'react';
import { useRouter } from 'next/navigation';
import { HISTORY_UNDO_MILLISECONDS } from '@/lib/history-deletion';
import { Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogTitle, DialogDescription, DialogFooter } from '@/components/ui/dialog';
import { deleteGameAction } from './deletion-actions';
import { useDeletionNotice } from './history-deletion-provider';

/** Ask the player to confirm which attempt to delete.
 * The layout's HistoryDeletionProvider keeps Undo visible while changing pages.
 *
 * @param props.gameId - Identifies the saved game to hide for the current player.
 * @param props.words - Starting words shown in the confirmation dialog.
 * @param props.leaveReview - Return to the game list after deleting the open review.
 * By default the player stays on the current page.
 * @returns A Delete button and confirmation dialog. A successful deletion also shows Undo.
 */
export function DeleteSavedGame({
    gameId,
    words,
    leaveReview = false,
}: {
    gameId: string;
    words: string;
    leaveReview?: boolean;
}) {
    const [open, setOpen] = useState(false);
    const [error, setError] = useState('');
    const [pending, startTransition] = useTransition();
    const notify = useDeletionNotice();
    const router = useRouter();
    return (
        <>
            <Button
                size="sm"
                variant="destructive"
                aria-label={`Delete saved game ${words}`}
                onClick={() => {
                    setError('');
                    setOpen(true);
                }}
            >
                <Trash2 />
                Delete
            </Button>
            <Dialog open={open} onOpenChange={setOpen}>
                <DialogContent className="bg-card text-card-foreground">
                    <DialogTitle>Delete this saved game?</DialogTitle>
                    <DialogDescription>
                        Remove {words} from your saved games and graph. Other players’ saved games are unaffected. You
                        will have {HISTORY_UNDO_MILLISECONDS / 1_000} seconds to undo.
                    </DialogDescription>
                    {error && (
                        <p role="alert" className="text-sm text-destructive">
                            {error}
                        </p>
                    )}
                    <DialogFooter>
                        <Button variant="outline" disabled={pending} onClick={() => setOpen(false)}>
                            Cancel
                        </Button>
                        <Button
                            variant="destructive"
                            disabled={pending}
                            onClick={() =>
                                startTransition(async () => {
                                    try {
                                        // Keep Undo outside this page before refreshing or leaving the hidden review.
                                        const receipt = await deleteGameAction(gameId);
                                        notify(receipt);
                                        setOpen(false);
                                        if (leaveReview) router.replace('/explore?scope=mine');
                                        else router.refresh();
                                    } catch {
                                        setError('Could not delete this saved game. Please try again.');
                                    }
                                })
                            }
                        >
                            {pending ? 'Deleting…' : 'Delete saved game'}
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </>
    );
}
