/** Submit filters as ordinary URL parameters so views are shareable and work without JavaScript. */
import Link from 'next/link';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { NativeSelect } from '@/components/ui/native-select';
import { LEXICAL_KEY_DISPLAYS } from '@/app/dictionary-sections';
import { GAME_MODES } from '@/lib/game-modes';
import { explorationLink, type ExplorationFilters, type ExplorationParams } from '@/lib/exploration-filters';

/** Let players narrow the results and share the filtered URL.
 * Changing the form key after navigation resets the fields to the URL values.
 *
 * @param props.filters - Current choices after validating the URL.
 * @param props.personal - Offer saved game controls instead of public record filters.
 * @param props.showGraph - Keep the graph view and hide sorting because it uses recent games.
 * @returns A form that sends the new choices in the URL and starts on page one.
 */
export function ExplorationFilterForm({
    filters,
    personal,
    showGraph,
}: {
    filters: ExplorationFilters;
    personal: boolean;
    showGraph: boolean;
}) {
    return (
        <form
            key={JSON.stringify(filters)}
            method="get"
            action="/explore"
            className="space-y-4 border-b-2 border-border p-4 sm:p-6"
        >
            <input type="hidden" name="scope" value={personal ? 'mine' : 'global'} />
            {showGraph && <input type="hidden" name="view" value="map" />}
            <div className="flex flex-wrap items-end gap-3">
                <label className="grid min-w-40 flex-1 gap-1 text-xs font-bold">
                    Find a word pair
                    <Input
                        name="word"
                        defaultValue={filters.word}
                        placeholder="Search start or target…"
                        className="bg-input"
                    />
                </label>
                <label className="grid gap-1 text-xs font-bold">
                    Game mode
                    <NativeSelect name="mode" defaultValue={filters.mode ?? ''}>
                        <option value="">All modes</option>
                        {Object.entries(GAME_MODES).map(([mode, { label }]) => (
                            <option key={mode} value={mode}>
                                {label}
                            </option>
                        ))}
                    </NativeSelect>
                </label>
                {!showGraph && (
                    <label className="grid gap-1 text-xs font-bold">
                        Sort by
                        <NativeSelect
                            name="sort"
                            defaultValue={
                                personal
                                    ? filters.sort === 'moves'
                                        ? 'moves'
                                        : 'recent'
                                    : filters.sort === 'recent'
                                      ? 'recent'
                                      : 'distance'
                            }
                        >
                            {personal ? (
                                <>
                                    <option value="recent">Most recent</option>
                                    <option value="moves">Most moves</option>
                                </>
                            ) : (
                                <>
                                    <option value="distance">Furthest apart</option>
                                    <option value="recent">Recently discovered</option>
                                </>
                            )}
                        </NativeSelect>
                    </label>
                )}
                <div className="flex gap-3">
                    <Button type="submit">Apply filters</Button>
                    <Button asChild variant="destructive">
                        <Link href={`/explore?scope=${personal ? 'mine' : 'global'}${showGraph ? '&view=map' : ''}`}>
                            Reset
                        </Link>
                    </Button>
                </div>
            </div>
            <details>
                <summary className="w-fit cursor-pointer text-xs font-bold">More filters</summary>
                <div className="mt-3 flex flex-wrap items-end gap-4">
                    <label className="grid gap-1 text-xs font-bold">
                        Word forms
                        <NativeSelect name="form" defaultValue={filters.form}>
                            <option value="all">All word forms</option>
                            <option value="lemma">Lemmas</option>
                            <option value="displayed">Displayed words</option>
                        </NativeSelect>
                    </label>
                    <label className="grid gap-1 text-xs font-bold">
                        Includes section
                        <NativeSelect name="field" defaultValue={filters.field ?? ''}>
                            <option value="">Any section</option>
                            {Object.entries(LEXICAL_KEY_DISPLAYS).map(([key, display]) => (
                                <option key={key} value={key}>
                                    {display.label}
                                </option>
                            ))}
                        </NativeSelect>
                    </label>
                    <label className="flex min-h-10 items-center gap-2 text-sm">
                        <input type="checkbox" name="completed" value="1" defaultChecked={filters.completed} />
                        {personal ? 'Completed games only' : 'Verified finishes only'}
                    </label>
                    {!personal && (
                        <label className="flex min-h-10 items-center gap-2 text-sm">
                            <input type="checkbox" name="mine" value="1" defaultChecked={filters.mine} />
                            Pairs I have played
                        </label>
                    )}
                </div>
            </details>
        </form>
    );
}

/** Let players move through the results without losing their current filters.
 *
 * @param props.params - Current URL parameters, including the selected view.
 * @param props.page - Current page, starting at one.
 * @param props.hasNext - Whether another page exists within the allowed range.
 * @returns The page number and links to the available adjacent pages.
 */
export function PageNavigation({
    params,
    page,
    hasNext,
}: {
    params: ExplorationParams;
    page: number;
    hasNext: boolean;
}) {
    return (
        <nav
            aria-label="Results pages"
            className="flex items-center justify-between border-t border-border/20 px-4 py-4 text-sm"
        >
            {page > 1 ? (
                <Button asChild variant="outline" size="sm">
                    <Link href={explorationLink(params, { page: page - 1 })}>Previous</Link>
                </Button>
            ) : (
                <Button variant="outline" size="sm" disabled>
                    Previous
                </Button>
            )}
            <span>Page {page}</span>
            {hasNext ? (
                <Button asChild variant="outline" size="sm">
                    <Link href={explorationLink(params, { page: page + 1 })}>Next</Link>
                </Button>
            ) : (
                <Button variant="outline" size="sm" disabled>
                    Next
                </Button>
            )}
        </nav>
    );
}
