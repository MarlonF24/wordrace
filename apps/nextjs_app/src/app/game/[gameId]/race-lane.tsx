import { type RaceStep } from "@/lib/db/data";
import { RaceHistory } from "./race-history";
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

    // Key the record panel by word so a move creates a fresh dictionary view.
    const definitionComponent = (
        <div key={lastWord} className="flex-1 min-w-0 bg-race-board relative overflow-hidden flex flex-col h-full">
             <WordRecordDisplay
                word={lastWord}
                record={record}
                side={side}
             />
        </div>
    );

    return (
        <div className="flex flex-row h-full w-full overflow-hidden">
            {side === "start" ? (
                <>
                    {historyComponent}
                    {definitionComponent}
                </>
            ) : (
                 <>
                    {definitionComponent}
                    {historyComponent}
                </>
            )}
        </div>
    );
}
