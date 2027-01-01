/** Submit filters as ordinary URL parameters so views are shareable and work without JavaScript. */
import Link from 'next/link';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { NativeSelect } from '@/components/ui/native-select';
import { LEXICAL_KEY_DISPLAYS } from '@/app/dictionary-sections';
import { GAME_MODES } from '@/lib/game-modes';
import type { ExplorationFilters } from '@/lib/exploration-filters';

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
    // Keep active choices visible when a player follows a link or applies a filter.
    const hasPublicFilter = !personal && (filters.allRules || filters.mine);
    const showMoreFilters =
        hasPublicFilter || filters.completed || filters.field !== undefined || filters.form !== 'all';

    return (
        <form
            key={JSON.stringify(filters)}
            method="get"
            action="/explore"
            className="space-y-4 border-b-2 border-border p-4 sm:p-6"
        >
            <input type="hidden" name="scope" value={personal ? 'mine' : 'global'} />
            <input type="hidden" name="pageSize" value={filters.pageSize} />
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
            <details open={showMoreFilters}>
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
                        <>
                            <label className="flex min-h-10 items-center gap-2 text-sm">
                                <input type="checkbox" name="mine" value="1" defaultChecked={filters.mine} />
                                Challenges I have played
                            </label>
                            <label className="flex min-h-10 items-center gap-2 text-sm">
                                <input type="checkbox" name="allRules" value="1" defaultChecked={filters.allRules} />
                                Show every rule set
                            </label>
                        </>
                    )}
                </div>
            </details>
        </form>
    );
}
