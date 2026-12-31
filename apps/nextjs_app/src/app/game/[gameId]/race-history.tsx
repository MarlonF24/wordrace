/** Show how long the player took between clicks on one side of the race. */
import { History } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Card, CardHeader, CardTitle } from "@/components/ui/card"
import { type RaceStep } from "@/lib/db/data"
import { cn } from "@/lib/utils"

/**
 * Format the elapsed time between two consecutive saved history entries.
 *
 * @param current - Later RaceStep, with a Unix-epoch timestamp in milliseconds.
 * @param previous - Immediately preceding RaceStep in the same lane.
 * @returns Truncated seconds with one decimal below a minute, otherwise minutes
 * and whole seconds. This measures the gap between moves, not total race time.
 */
function formatMoveDuration(current: RaceStep, previous: RaceStep) {
    // Compare consecutive saved timestamps, not the current browser clock.
    const elapsedMilliseconds = current.timestamp - previous.timestamp
    const elapsedWholeSeconds = Math.floor(elapsedMilliseconds / 1000)

    // Use tenths for short gaps and whole minutes/seconds for longer gaps.
    if (elapsedWholeSeconds < 60) {
        const tenths = Math.floor((elapsedMilliseconds % 1000) / 100)
        return `${elapsedWholeSeconds}.${tenths}s`
    }

    const minutes = Math.floor(elapsedWholeSeconds / 60)
    const seconds = elapsedWholeSeconds % 60
    return `${minutes}m ${seconds}s`
}

/** One side of a race, starting with the word the player chose. */
type HistoryProps = {
    /** The initial word followed by every saved move in order. */
    currentLinks: RaceStep[]
}

/**
 * Open one side's history without replacing the dictionary or losing its scroll position.
 * The button appears only when the permanent sidebar is hidden.
 *
 * @param props - History for this side of the race.
 * @param props.currentLinks - The initial word followed by the moves made from it.
 */
export function HistoryDialog({ currentLinks }: HistoryProps) {
    // Identify the path by its starting word so the two Collide buttons are distinct.
    const title = `History from ${currentLinks[0].word}`

    return (
        <Dialog>
            <DialogTrigger asChild>
                <Button type="button" size="sm" aria-label={title} className="h-10 border-border font-bold xl:hidden">
                    <History aria-hidden="true" />
                    <span className="hidden @xs:inline">History</span>
                </Button>
            </DialogTrigger>
            <DialogContent className="flex max-h-[85dvh] flex-col gap-0 overflow-hidden border-2 border-border bg-card p-0 text-card-foreground sm:max-w-sm">
                <div className="max-h-[40dvh] overflow-y-auto border-b-2 border-border py-3 pl-4 pr-12">
                    <DialogTitle className="wrap-anywhere">{title}</DialogTitle>
                    <DialogDescription>Newest first · Time since the previous word</DialogDescription>
                </div>
                <HistoryList currentLinks={currentLinks} />
            </DialogContent>
        </Dialog>
    )
}

/**
 * Show a permanent history beside the dictionary on wide screens.
 * The count includes the starting word, which costs no moves.
 *
 * @param props - The words for this side and the border facing the dictionary.
 * @param props.currentLinks - Saved words in the order the player visited them.
 * @param props.className - Positions the border on the left or right.
 */
export function RaceHistory({ currentLinks, className }: HistoryProps & { className?: string }) {
    return (
        <Card className={cn("h-full w-full border-r-2 bg-card flex flex-col overflow-hidden rounded-none border-l-0 border-y-0", className)}>
            <CardHeader className="flex-none border-b-2 border-border p-3 md:p-4">
                <CardTitle className="text-sm md:text-xl font-bold uppercase tracking-tight px-0 md:px-2 truncate">
                    History <span className="text-muted-foreground ml-1">({currentLinks.length})</span>
                </CardTitle>
            </CardHeader>
            <HistoryList currentLinks={currentLinks} />
        </Card>
    )
}

/** Show the latest word first while measuring time between consecutive clicks.
 *
 * @param props.currentLinks - One side’s saved words, starting with its initial word.
 * @returns A list of words and elapsed times. The initial word is marked “Start”.
 */
function HistoryList({ currentLinks }: HistoryProps) {
    // Pair each word with its time before reversing the rows for display.
    // Reversing the saved steps themselves would change the current word.
    const rows = currentLinks.map((step, index) => {
        const previous = currentLinks[index - 1]
        const duration = previous ? formatMoveDuration(step, previous) : "Start"

        return (
            <li
                key={index}
                className={cn(
                    "flex items-center justify-between gap-2 border-b border-border px-4 py-3",
                    !previous && "bg-muted/30"
                )}
            >
                <span className="min-w-0 font-bold uppercase wrap-anywhere">{step.word}</span>
                <span className="shrink-0 rounded border border-border bg-secondary px-1.5 py-0.5 font-mono text-xs font-bold text-secondary-foreground">
                    {duration}
                </span>
            </li>
        )
    })

    return (
        <ol className="min-h-0 overflow-y-auto overscroll-contain">
            {rows.reverse()}
        </ol>
    )
}
