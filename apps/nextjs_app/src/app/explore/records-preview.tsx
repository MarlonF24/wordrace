/** Add a lightweight, spoiler-free invitation beneath the welcome page's start form. */
import { GAME_MODES } from '@/lib/game-modes';
import Link from 'next/link';
import { ArrowUpRight, Sparkles } from 'lucide-react';
import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import { readExplorationFilters } from '@/lib/exploration-filters';
import { getDistanceRecords } from '@/lib/db/data/exploration';

/** Invite players to browse the word pairs that take the most moves to connect.
 *
 * @returns A link to Explore and up to five records, even if this player has never played.
 */
export async function RecordsPreview() {
    // The records query includes an extra row for pagination. The preview has no next page.
    const previewSize = 5;
    const playerId = await getPlayerIdFromCookie();
    const records = (await getDistanceRecords(readExplorationFilters({}), playerId, previewSize)).slice(0, previewSize);

    return (
        <section aria-label="Discover word connections" className="w-full max-w-5xl border-t border-white/25 pt-5">
            <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                    <p className="flex items-center gap-2 text-xs font-bold uppercase tracking-widest text-primary">
                        <Sparkles className="size-4" />
                        Furthest words discovered
                    </p>
                    <p className="mt-2 text-sm text-foreground/85">
                        {records.length
                            ? 'Surprisingly distant. Shortest routes, verified.'
                            : 'Every race adds to the story. Explore records and your own word graph.'}
                    </p>
                </div>
                <Link
                    href="/explore"
                    className="inline-flex items-center gap-1 text-sm font-bold text-primary underline-offset-4 hover:underline"
                >
                    Explore connections
                    <ArrowUpRight className="size-4" />
                </Link>
            </div>
            {records.length > 0 && (
                <ol className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {records.map((record) => (
                        <li key={record.id}>
                            <Link
                                href={`/explore?word=${encodeURIComponent(record.definition.startWord)}&mode=${record.definition.mode}`}
                                className="flex h-full items-center justify-between gap-3 rounded-lg border border-white/25 bg-white/5 px-3 py-3 transition-colors hover:bg-white/10"
                            >
                                <span className="min-w-0 break-words text-sm font-bold">
                                    {record.definition.startWord} {GAME_MODES[record.definition.mode].arrow}{' '}
                                    {record.definition.targetWord}
                                </span>
                                <span className="shrink-0 font-mono text-lg font-bold text-primary">
                                    {record.distance}
                                    <span className="ml-1 text-[10px]">{record.distance === 1 ? 'move' : 'moves'}</span>
                                </span>
                            </Link>
                        </li>
                    ))}
                </ol>
            )}
        </section>
    );
}
