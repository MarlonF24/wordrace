'use client';

/** Keep the page controls visible above the scrolling rows. */
import type { ReactNode } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/ui/button';
import { NativeSelect } from '@/components/ui/native-select';
import {
    explorationLink,
    MAX_HISTORY_PAGE,
    PAGE_SIZES,
    type ExplorationParams,
    type Pagination,
} from '@/lib/exploration-filters';

/**
 * Navigate public records, private games or the moves in one game.
 *
 * @param props.params - Current URL choices. Changing page size keeps the filters and starts on page one.
 * @param props.pagination - Validated page number and number of rows to display.
 * @param props.hasNext - Whether another matching row exists after this page.
 * @param props.children - Just the visible rows, rendered as a table or history list.
 * @returns A single set of controls followed by the scrollable results.
 */
export function PagedResults({
    params,
    pagination: { page, pageSize },
    hasNext,
    children,
}: {
    params: ExplorationParams;
    pagination: Pagination;
    hasNext: boolean;
    children: ReactNode;
}) {
    const router = useRouter();

    // Keep the surrounding page in place. The keyed result area scrolls back
    // to its first row on navigation, but stays put during an analysis refresh.
    return (
        <>
            <nav aria-label="Results pages" className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs">
                <label className="flex items-center gap-2 font-bold">
                    Rows per page
                    <NativeSelect
                        value={pageSize}
                        className="h-8 px-2"
                        onChange={(event) => {
                            const { query } = explorationLink(params, { pageSize: Number(event.target.value) });
                            router.push(`?${new URLSearchParams(query)}`, { scroll: false });
                        }}
                    >
                        {PAGE_SIZES.map((size) => (
                            <option key={size} value={size}>
                                {size}
                            </option>
                        ))}
                    </NativeSelect>
                </label>
                <div className="flex items-center gap-3">
                    {page > 1 ? (
                        <Button asChild variant="outline" size="sm">
                            <Link scroll={false} href={explorationLink(params, { page: page - 1 })}>
                                Previous
                            </Link>
                        </Button>
                    ) : (
                        <Button variant="outline" size="sm" disabled>
                            Previous
                        </Button>
                    )}
                    <span className="font-bold tabular-nums">Page {page}</span>
                    {hasNext && page < MAX_HISTORY_PAGE ? (
                        <Button asChild variant="outline" size="sm">
                            <Link scroll={false} href={explorationLink(params, { page: page + 1 })}>
                                Next
                            </Link>
                        </Button>
                    ) : (
                        <Button variant="outline" size="sm" disabled>
                            Next
                        </Button>
                    )}
                </div>
            </nav>
            <div key={`${page}-${pageSize}`} className="explore-results border-y border-border/20">
                {children}
            </div>
        </>
    );
}
