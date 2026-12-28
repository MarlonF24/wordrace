"use client";

import { createContext, useContext, useState, ReactNode } from "react";

/** Shared error message for the current game view, independent of saved game state. */
type ErrorContextValue = {
    /** Public message shown by ErrorDisplay, or null when no error should be visible. */
    error: string | null;
    /**
     * Replace the visible message; pass null to dismiss it. The state belongs to
     * ErrorProvider and is not written to PostgreSQL.
     */
    setError: (error: string | null) => void;
};

const ErrorContext = createContext<ErrorContextValue | undefined>(undefined);

/**
 * Provide one client-side error message to the game components below it.
 *
 * @param props - Content sharing the same error display.
 * @param props.children - Descendants that may call useError or display its message.
 */
export function ErrorProvider({ children }: { children: ReactNode }) {
    const [error, setError] = useState<string | null>(null);

    return (
        <ErrorContext.Provider value={{ error, setError }}>
            {children}
        </ErrorContext.Provider>
    );
}

/**
 * Read the current game's error message and setter.
 *
 * @returns ErrorContextValue from the nearest ErrorProvider.
 * @throws Error when no ErrorProvider wraps this component.
 */
export function useError() {
    const context = useContext(ErrorContext);
    if (context === undefined) {
        throw new Error("useError must be used within an ErrorProvider");
    }
    return context;
}


