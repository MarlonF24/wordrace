/** Semantic table primitives following shadcn's scrollable table pattern. */
import type { ComponentProps } from 'react';
import { cn } from '@/lib/utils';

export function Table({ className, ...props }: ComponentProps<'table'>) {
    return (
        <div data-slot="table-container" className="relative w-full overflow-x-auto">
            <table data-slot="table" className={cn('w-full caption-bottom text-sm', className)} {...props} />
        </div>
    );
}
export function TableHeader({ className, ...props }: ComponentProps<'thead'>) {
    return (
        <thead
            className={cn('border-b-2 border-border bg-muted/50 text-left text-xs uppercase tracking-wide', className)}
            {...props}
        />
    );
}
export function TableBody({ className, ...props }: ComponentProps<'tbody'>) {
    return <tbody className={cn('[&_tr:last-child]:border-0', className)} {...props} />;
}
export function TableRow({ className, ...props }: ComponentProps<'tr'>) {
    return <tr className={cn('border-b border-border/20 transition-colors hover:bg-muted/40', className)} {...props} />;
}
export function TableHead({ className, ...props }: ComponentProps<'th'>) {
    return <th scope="col" className={cn('px-4 py-3 font-bold', className)} {...props} />;
}
export function TableCell({ className, ...props }: ComponentProps<'td'>) {
    return <td className={cn('px-4 py-4 align-top', className)} {...props} />;
}
