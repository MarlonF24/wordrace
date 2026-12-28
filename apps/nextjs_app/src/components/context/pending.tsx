"use client";

import { createContext, useContext, ReactNode, useTransition, TransitionStartFunction } from "react";

/** Shared state for asynchronous game actions started through a React transition. */
type PendingContextValue = {
    /**
     * Whether a transition started by this provider is still pending. Consumers
     * use it to disable moves while the previous action is being processed.
     */
    isPending: boolean;
    /**
     * Run an action inside the provider's React transition. Its pending state is
     * shared across both lanes instead of being tracked by each word button.
     */
    startTransition: TransitionStartFunction;
};

const PendingContext = createContext<PendingContextValue | undefined>(undefined);

/**
 * Share pending-action state and prevent competing game interactions.
 *
 * @param props - Components participating in the same game-action transition.
 * @param props.children - Descendants placed in an inert container while pending.
 * A spinner is shown outside that container until the transition finishes.
 */
export function PendingProvider({ children }: { children: ReactNode }) {
    // Use one React transition state for actions started anywhere under this provider.
    const [isPending, startTransition] = useTransition();

    return (
        <PendingContext.Provider value={{ isPending, startTransition }}>
            <div inert={isPending} className="contents">
                {children}
            </div>
            {isPending && (
                <div className="fixed top-4 right-4 z-50 animate-spin w-5 h-5 border-2 border-primary border-t-transparent rounded-full" />
            )}
        </PendingContext.Provider>
    );
}

/**
 * Obtain the pending flag and transition starter for the current game view.
 *
 * @returns PendingContextValue from the nearest PendingProvider.
 * @throws Error when no PendingProvider wraps this component.
 */
export function usePending() {
    const context = useContext(PendingContext);
    if (context === undefined) {
        throw new Error("usePending must be used within a PendingProvider");
    }
    return context;
}
