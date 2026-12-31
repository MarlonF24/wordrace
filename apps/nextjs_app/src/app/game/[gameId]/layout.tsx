/** Share feedback about moves between the two sides of a game. */
import { ErrorProvider, PendingProvider } from '@/components/context';
import type { Metadata } from 'next';

/** Keep player-specific race pages out of search results. */
export const metadata: Metadata = {
    robots: { index: false, follow: true },
};

/**
 * Let both sides of a race display the same errors and wait for the same move.
 *
 * @param props.children - Game page, which loads the rules with this player's progress.
 * @returns The page with one error message and one pending state for all word buttons.
 */
export default function Layout({ children }: { children: React.ReactNode }) {
    return (
        <ErrorProvider>
            <PendingProvider>{children}</PendingProvider>
        </ErrorProvider>
    );
}
