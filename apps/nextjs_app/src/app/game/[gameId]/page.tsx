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
 * Load one player's saved race and render its current dictionary lanes.
 *
 * Normal mode loads only the current start record. Collide mode loads both current
 * records concurrently. Expected missing-dictionary errors produce a recoverable
 * page; unexpected failures remain exceptions.
 *
 * @param props - Next.js dynamic-route input.
 * @param props.params - Promise resolving to gameId from /game/[gameId]. The player
 * comes from the browser cookie, not from route parameters.
 * @returns The game header, optional hint/completion UI, and one or two lanes.
 * @throws Error when the player has not joined, the game is missing, or a required
 * history is empty. The page does not automatically join unknown players.
 */
export default async function GamePage({ params }: { params: Promise<{ gameId: string }> }) {
    // Resolve the route's game ID and the cookie identity independently.
    const { gameId } = await params;
    const playerId = await getPlayerIdFromCookie();

    // Load only this player's membership, together with the game's shared rules.
    const result = await DATA_DB.db.query.gamePlayerLink.findFirst({
        where: { gameId, playerId },
        with: {
            game: true,
        },
    });

    // A page load must not silently create or join an unknown membership.
    if (!result || !result.game) {
        throw new Error('Game or player link not found');
    }

    const { game, ...gamePlayerLink } = result;

    // Keep the two persisted histories separate; each must contain its initial word.
    const startLinks: DATA_DB.RaceStep[] = gamePlayerLink.startLinks;

    if (startLinks.length === 0) {
        throw new Error('Start links should have been initialized on joinGame, found empty');
    }

    const targetLinks: DATA_DB.RaceStep[] = gamePlayerLink.targetLinks;
    if (targetLinks.length === 0) {
        throw new Error('Target links should have been initialized on joinGame for collide mode, found empty');
    }

    // The latest step on each side determines the current dictionary record and hint.
    const currStartStep = startLinks[startLinks.length - 1];
    const currTargetStep = targetLinks[targetLinks.length - 1];
    const currStartWord = currStartStep.word;

    // Start the mandatory record lookup before optionally loading the collide lane.
    const startRecordPromise = getWordRecordForGame(game, currStartWord);

    let startRecord: WordRecord;
    let targetRecord: WordRecord | undefined;
    try {
        if (game.mode === 'collide') {
            const targetWord = currTargetStep.word;
            const targetRecordPromise = getWordRecordForGame(game, targetWord);
            [startRecord, targetRecord] = await Promise.all([startRecordPromise, targetRecordPromise]);
        } else {
            startRecord = await startRecordPromise;
        }
    } catch (error) {
        // Persisted games can outlive dictionary imports; show a recoverable
        // state for that expected mismatch while preserving real exceptions.
        if (isDictionaryRecordError(error)) {
            return <UnavailableDictionaryRecord message={error.message} />;
        }
        throw error;
    }

    // Choose a single playable history in normal mode or two in collide mode.
    let raceLanes;
    if (game.mode === 'collide') {
        if (!targetRecord) {
            throw new Error('Collide mode requires a loaded target dictionary record');
        }
        raceLanes = (
            <CollideLanes
                startLinks={startLinks}
                targetLinks={targetLinks}
                startRecord={startRecord}
                targetRecord={targetRecord}
            />
        );
    } else {
        raceLanes = (
            <div className="w-full h-full">
                <RaceLane
                    links={startLinks}
                    record={startRecord}
                    side={'start'}
                />
            </div>
        );
    }

    return (
        <div className="flex flex-col h-[calc(100vh-3.5rem)]">
            <ErrorDisplay />
            {gamePlayerLink.found && <GameCompletionDialog game={game} gamePlayerLink={gamePlayerLink} />}
            <header className="flex-none bg-muted/30 border-b-2 border-border p-4 grid grid-cols-2 lg:grid-cols-[minmax(260px,1fr)_minmax(0,2fr)_minmax(260px,1fr)] items-center gap-4 lg:gap-8 h-20">
                <div className="flex flex-col">
                    <span className="text-xs uppercase font-bold text-muted-foreground tracking-widest">
                        Start Word
                    </span>
                    <span
                        className="text-lg font-black uppercase tracking-tight truncate max-w-[200px]"
                        title={game.startWord}
                    >
                        {game.startWord}
                    </span>
                </div>

                <div className="col-start-2 h-px w-full bg-border max-w-md mx-auto relative hidden lg:block">
                    <span className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 bg-background px-2 text-xs text-muted-foreground font-mono uppercase">
                        {game.mode === 'collide' ? 'COLLIDE' : 'TO'}
                    </span>
                </div>

                <div className="col-start-2 lg:col-start-3 flex items-center justify-end gap-4 lg:gap-8 min-w-0">
                    {game.aiHintsEnabled && (
                        <RouteHintPanel
                            key={`${currStartStep.word}:${currTargetStep.word}`}
                            gameId={game.id}
                            startStep={currStartStep}
                            targetStep={currTargetStep}
                            mode={game.mode}
                        />
                    )}

                    <div className="flex flex-col items-end text-right min-w-0">
                        <span className="text-xs uppercase font-bold text-muted-foreground tracking-widest">
                            Target Word
                        </span>
                        <span
                            className="text-lg font-black uppercase tracking-tight truncate max-w-[200px]"
                            title={game.targetWord}
                        >
                            {game.targetWord}
                        </span>
                    </div>
                </div>
            </header>

            <div className="flex-1 min-h-0 flex flex-row overflow-hidden relative">{raceLanes}</div>
        </div>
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
        <main className="min-h-[calc(100vh-3.5rem)] grid place-items-center p-6">
            <section className="max-w-lg rounded-lg border bg-card p-6 text-center shadow-sm">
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
 * Render the two outward-moving histories of a collide game side by side.
 *
 * @param props - Both histories and their currently selected dictionary records.
 * @param props.startLinks - Nonempty RaceStep history from the game's start word.
 * @param props.targetLinks - Nonempty RaceStep history from its target word.
 * @param props.startRecord - Filtered WordRecord for the latest start-side word.
 * @param props.targetRecord - Filtered WordRecord for the latest target-side word.
 * @returns Two RaceLane views. Completion is calculated from persisted histories,
 * not by this layout component.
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
        <>
            <div className="flex-1 min-w-0 border-r-2 border-border relative">
                <div className="absolute inset-0">
                    <RaceLane
                        links={startLinks}
                        record={startRecord}
                        side="start"
                    />
                </div>
            </div>
            <div className="flex-1 min-w-0 relative">
                <div className="absolute inset-0">
                    <RaceLane
                        links={targetLinks}
                        record={targetRecord}
                        side="target"
                    />
                </div>
            </div>

            {/* Mobile Collide Indicator/Separator */}
            <div className="absolute left-1/2 top-0 bottom-0 w-0.5 bg-border z-10 md:hidden pointer-events-none"></div>
        </>
    );
};
