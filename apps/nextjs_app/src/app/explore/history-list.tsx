/** List this browser's saved attempts and link to private route reviews. */
import { GAME_MODES } from '@/lib/game-modes';
import { DeleteSavedGame } from './delete-saved-game';
import Link from 'next/link';
import { ArrowUpRight, Check, Clock3 } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import type { PersonalRace } from '@/lib/db/data/exploration';
import { RulesSummary } from './rules-summary';

/** Let a player open the review for a saved game or remove it from their history.
 *
 * @param props.races - One page of this player's games, already filtered and sorted.
 * @returns A card for each attempt showing its rules and progress.
 */
export function HistoryList({ races }: { races: PersonalRace[] }) {
    return (
        <ul className="divide-y divide-border/20">
            {races.map((race) => (
                <li key={race.game.id} className="grid gap-4 px-4 py-5 sm:grid-cols-[1fr_auto] sm:px-6">
                    <div>
                        <div className="mb-2 flex flex-wrap items-center gap-2">
                            <Badge variant={race.found ? 'success' : 'outline'}>
                                {race.found ? <Check className="mr-1 size-3" /> : <Clock3 className="mr-1 size-3" />}
                                {race.found ? 'Completed' : 'In progress'}
                            </Badge>
                            <time
                                className="text-xs text-muted-foreground"
                                dateTime={race.game.createdAt.toISOString()}
                            >
                                {race.game.createdAt.toLocaleDateString('en-GB', {
                                    day: 'numeric',
                                    month: 'short',
                                    year: 'numeric',
                                    timeZone: 'UTC',
                                })}
                            </time>
                        </div>
                        <Link
                            href={`/explore/race/${race.game.id}`}
                            className="group inline-flex items-center gap-2 font-(family-name:--font-space-grotesk) text-xl font-bold underline-offset-4 hover:underline"
                        >
                            {race.game.startWord} {GAME_MODES[race.game.mode].arrow} {race.game.targetWord}
                            <ArrowUpRight className="size-4 transition-transform group-hover:translate-x-0.5" />
                        </Link>
                        <div className="mt-2">
                            <RulesSummary rules={race.game} />
                        </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-4 sm:justify-end">
                        <p className="tabular-nums text-2xl font-bold">
                            {race.moves}
                            <span className="ml-1 text-xs font-sans font-normal">
                                {race.moves === 1 ? 'move' : 'moves'}
                            </span>
                        </p>
                        <Link
                            className="text-sm font-bold underline underline-offset-4"
                            href={`/explore/race/${race.game.id}`}
                        >
                            View route
                        </Link>
                        <DeleteSavedGame
                            gameId={race.game.id}
                            words={`${race.game.startWord} / ${race.game.targetWord}`}
                        />
                    </div>
                </li>
            ))}
        </ul>
    );
}
