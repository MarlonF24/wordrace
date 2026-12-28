import { type RaceStep } from "@/lib/db/data";
import { RaceHistory } from "./race-history";
import { WordRecordDisplay } from "./word-record-display";
import { type WordRecord } from "@/lib/db/dictionary/types";

/**
 * Render the history and current dictionary record for one side of the race.
 *
 * @param props - Persisted history, its current record, and the side being played.
 * @param props.links - Nonempty RaceStep history in move order, including the root.
 * @param props.record - Filtered WordRecord for the last history word.
 * @param props.side - start places history on the left; target places it on the right
 * and directs word clicks to the second history. Collide mode supplies both lanes.
 * @returns RaceHistory and dictionary panels for this lane.
 * @throws Error when no last history word is available.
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
    // Display the final saved step rather than the game's original endpoint.
    const lastWord = links.at(-1)?.word;

    if (!lastWord) throw new Error("Links should always have at least one step with a word");

    // Place the history on its lane's outer edge to keep the current records adjacent.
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
        <div key={lastWord} className="flex-1 min-w-0 bg-background relative overflow-hidden flex flex-col h-full">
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
