/** Play a saved race using the latest word on each side of the player's route. */
import { GameProvider } from '@/components/context/game';
import { notFound } from 'next/navigation';
import { DATA_DB } from '@/lib/db';
import { getPlayerIdFromCookie } from '@/lib/server/player-cookie';
import Link from 'next/link';
import { RaceLane } from './race-lane';
import { RaceStep, getWordRecordForGame } from '@/lib/db/data';
import { isDictionaryRecordError, type WordRecord } from '@/lib/db/dictionary';
import { GameCompletionDialog } from './game-completion-dialog';
import { ErrorDisplay } from './error-display';
import { RouteHintPanel } from './route-hint-panel';

/**
 * Show the current words and move history for the player visiting this URL.
 * A regular race has one playable side. In Collide, load both entries together.
 *
 * An existing race can outlive a dictionary entry. If that happens, offer
 * a link to start again. Opening a game URL does not enroll the visitor.
 *
 * @param props.params - Game ID from the URL. The player ID comes from the cookie.
 * @returns The race board, or the missing page if this player has no visible race here.
 * @throws Error if either saved history lacks its initial word.
 */
export default async function GamePage({ params }: { params: Promise<{ gameId: string }> }) {
    // Resolve the route's game ID and the cookie identity independently.
    const { gameId } = await params;
    const playerId = await getPlayerIdFromCookie();

    // Load only this player's membership, together with the game's shared rules.
    const result = await DATA_DB.getPlayerRace(gameId, playerId);

    if (!result?.game) notFound();

    const { game, ...gamePlayerLink } = result;

    // Both sides start with a word. The target stays fixed during a regular race.
    const { startLinks, targetLinks } = gamePlayerLink;
    const currentStartStep = startLinks.at(-1);
    const currentTargetStep = targetLinks.at(-1);
    if (!currentStartStep || !currentTargetStep) {
        throw new Error('Both sides of the race must have an initial word.');
    }

    // Only Collide needs a second dictionary entry. Load it alongside the
    // first so neither side waits for the other's database query.
    let startRecord: WordRecord;
    let targetRecord: WordRecord | undefined;
    try {
        [startRecord, targetRecord] = await Promise.all([
            getWordRecordForGame(game, currentStartStep.word),
            game.mode === 'collide' ? getWordRecordForGame(game, currentTargetStep.word) : undefined,
        ]);
    } catch (error) {
        // A later dictionary import may have removed a word the player reached.
        if (isDictionaryRecordError(error)) {
            return <UnavailableDictionaryRecord message={error.message} />;
        }
        throw error;
    }

    // The target stays visible in the header even when only the start is playable.
    const raceLanes = targetRecord ? (
        <CollideLanes
            startLinks={startLinks}
            targetLinks={targetLinks}
            startRecord={startRecord}
            targetRecord={targetRecord}
        />
    ) : (
        <div className="w-full h-full">
            <RaceLane links={startLinks} record={startRecord} side="start" />
        </div>
    );

    // Give every button the same rules we just used to load this player's entries.
    // The header keeps the original word pair as the player moves.
    return (
        <GameProvider value={game}>
            <div className="flex min-h-0 flex-1 flex-col bg-race-board">
                <ErrorDisplay />
                {gamePlayerLink.found && <GameCompletionDialog game={game} gamePlayerLink={gamePlayerLink} />}
                <header className="race-summary grid grid-cols-[1fr_auto_1fr] items-center gap-2 border-b-2 border-border bg-card px-3 py-2 text-card-foreground sm:gap-6 sm:px-6">
                    <div className="flex min-w-0 flex-col">
                        <span className="text-xs font-bold uppercase tracking-wider">Start word</span>
                        <span className="truncate text-lg font-extrabold uppercase" title={game.startWord}>
                            {game.startWord}
                        </span>
                    </div>

                    {game.aiHintsEnabled ? (
                        <RouteHintPanel
                            key={JSON.stringify([game.id, currentStartStep.word, currentTargetStep.word])}
                            gameId={game.id}
                            startStep={currentStartStep}
                            targetStep={currentTargetStep}
                            mode={game.mode}
                        />
                    ) : (
                        <span className="text-xs font-bold uppercase tracking-wider">
                            {game.mode === 'collide' ? 'Collide' : 'To'}
                        </span>
                    )}

                    <div className="flex min-w-0 flex-col text-right">
                        <span className="text-xs font-bold uppercase tracking-wider">Target word</span>
                        <span className="truncate text-lg font-extrabold uppercase" title={game.targetWord}>
                            {game.targetWord}
                        </span>
                    </div>
                </header>

                <div className="min-h-0 flex-1">{raceLanes}</div>
            </div>
        </GameProvider>
    );
}

/**
 * Explain that a saved game can no longer load its current dictionary word.
 *
 * @param props - Expected lookup failure suitable for display.
 * @param props.message - Public message from DictionaryRecordError.
 * @returns A recovery page linking to the new-game form.
 */
function UnavailableDictionaryRecord({ message }: { message: string }) {
    return (
        <main className="grow grid place-items-center p-6">
            <section className="max-w-lg rounded-lg border bg-card p-6 text-card-foreground text-center shadow-sm">
                <h1 className="text-xl font-bold">Current word unavailable</h1>
                <p className="mt-3 text-muted-foreground">{message}</p>
                <Link
                    href="/"
                    className="mt-6 inline-flex rounded-md bg-primary px-4 py-2 font-semibold text-primary-foreground"
                >
                    Start a new game
                </Link>
            </section>
        </main>
    );
}

/**
 * Give each side of Collide half the play area and its own scrollable entry.
 * On narrow phones in portrait orientation the target entry sits below the
 * start entry. Turning the phone sideways puts them next to each other.
 *
 * @param props - Both histories and the dictionary entries for their latest words.
 * @param props.startLinks - Words visited from the start, including the first word.
 * @param props.targetLinks - Words visited from the target, including the target itself.
 * @param props.startRecord - Selected sections for the last word in `startLinks`.
 * @param props.targetRecord - Selected sections for the last word in `targetLinks`.
 */
const CollideLanes = ({
    startLinks,
    targetLinks,
    startRecord,
    targetRecord,
}: {
    startLinks: RaceStep[];
    targetLinks: RaceStep[];
    startRecord: WordRecord;
    targetRecord: WordRecord;
}) => {
    return (
        <div className="collide-lanes grid h-full gap-0.5 bg-border">
            <RaceLane links={startLinks} record={startRecord} side="start" />
            <RaceLane links={targetLinks} record={targetRecord} side="target" />
        </div>
    );
};
