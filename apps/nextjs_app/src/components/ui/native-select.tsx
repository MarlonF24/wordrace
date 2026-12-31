/** Native selects share Input's resting height, border and shadow for aligned form rows. */
import type { ComponentProps } from 'react';
import { cn } from '@/lib/utils';

/** Render a native select with shared form styling; callers supply its label and options. */
export function NativeSelect({ className, ...props }: ComponentProps<'select'>) {
    return (
        <select
            className={cn(
                'h-9 min-w-0 rounded-md border-2 border-border bg-input px-3 text-sm text-card-foreground shadow-sm outline-none focus-visible:border-ring disabled:opacity-50',
                className
            )}
            {...props}
        />
    );
}
