"use client";

import { useError } from "@/components/context";
import { AlertCircle, X } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { useEffect } from "react";

/**
 * Show the current ErrorProvider message with manual and automatic dismissal.
 *
 * A new nonempty message is cleared after seven seconds. Changing the message or
 * unmounting cancels the previous timer. No message means nothing is rendered.
 * The component takes no props; useError supplies both the message and its setter.
 */
export function ErrorDisplay() {
    const { error, setError } = useError();

    // Replace the dismissal timer when the message changes, and cancel it on cleanup.
    useEffect(() => {
        if (error) {
            const timer = setTimeout(() => setError(null), 7000);
            return () => clearTimeout(timer);
        }
    }, [error, setError]);

    // An empty shared error state should not occupy space or leave an empty alert.
    if (!error) return null;

    return (
        <div className="fixed bottom-4 right-4 z-50 max-w-md animate-in fade-in slide-in-from-bottom-2">
            <Alert variant="destructive" className="bg-destructive text-destructive-foreground shadow-lg border-2 border-destructive-foreground/20">
                <AlertCircle className="h-4 w-4" />
                <AlertTitle className="font-bold">Error</AlertTitle>
                <AlertDescription className="flex items-center justify-between gap-4">
                    <span className="text-white">{error}</span>
                    <button 
                        onClick={() => setError(null)}
                        className="text-white hover:bg-white/10 rounded-full p-1 transition-all hover:scale-110 active:scale-90"
                    >
                        <X className="h-4 w-4" />
                    </button>
                </AlertDescription>
            </Alert>
        </div>
    );
}
