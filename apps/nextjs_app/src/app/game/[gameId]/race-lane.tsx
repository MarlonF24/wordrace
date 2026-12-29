import { type RaceStep } from "@/lib/db/data";
import { HistoryDialog, RaceHistory } from "./race-history";
import { WordRecordDisplay } from "./word-record-display";
import { type WordRecord } from "@/lib/db/dictionary/types";

/**
 * Show the current dictionary entry on one side of the race. Wide screens
 * also show the words the player visited to get here.
 *
 * @param props - The moves and dictionary entry for the same side.
 * @param props.links - The initial word followed by each word the player clicked, in order.
 * @param props.record - The parts of the latest entry that the game allows the player to see.
 * @param props.side - Clicks extend the start path or, in Collide, the target path.
 * @throws Error if the history has no current word to display.
 */
export function RaceLane({
    links,
    record,
    side,
}: {
    links: RaceStep[];
    record: WordRecord;
    side: "start" | "target";
}) {
    // After a move, the last saved word determines which entry the player sees.
    const lastWord = links.at(-1)?.word;

    if (!lastWord) throw new Error("Links should always have at least one step with a word");

    // Keep the current entries next to each other in Collide. The histories
    // sit on the outer edges and disappear when the screen gets narrower.
    const historyComponent = (
        <aside className="hidden xl:block w-48 h-full overflow-hidden flex-none">
            <RaceHistory
                currentLinks={links}
                className={side === "target" ? "border-l-2 border-r-0 rounded-none h-full" : "border-r-2 border-l-0 rounded-none h-full"}
            />
        </aside>
    );

    // Keep the heading and history button mounted as the player moves.
    // Only the dictionary sections need to reset for a new word.
    const entry = (
        <main className="race-entry flex h-full min-w-0 flex-1 flex-col items-center gap-2 overflow-hidden bg-race-board p-3 md:gap-4 md:p-4">
            <div className="word-heading @container flex w-full shrink-0 items-center justify-between gap-2 xl:flex-col xl:justify-center xl:gap-1">
                <h2 className="sr-only text-[10px] font-bold uppercase tracking-widest xl:not-sr-only">Current word</h2>
                <h1 className="min-w-0 max-w-full truncate text-xl font-black uppercase tracking-tight md:text-3xl lg:text-4xl" title={lastWord}>
                    {lastWord}
                </h1>
                <HistoryDialog currentLinks={links} />
            </div>
            <WordRecordDisplay key={lastWord} record={record} side={side} />
        </main>
    );

    return (
        <div className="flex h-full w-full overflow-hidden">
            {side === "start" && historyComponent}
            {entry}
            {side === "target" && historyComponent}
        </div>
    );
}
