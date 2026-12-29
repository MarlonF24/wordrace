import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

/**
 * Display an entry-level part-of-speech label without changing click rules.
 *
 * @param props - Source entry label and optional styling.
 * @param props.pos - POS text from LexicalEntry.pos, such as noun. Click eligibility
 * instead uses the contextual Wink tag on each RichToken.
 * @param props.className - Optional classes merged into the badge.
 */
export function PosBadge({ pos, className }: { pos: string; className?: string }) {
    return (
        <Badge
            variant="outline"
            className={cn(
                "text-xs font-bold uppercase border-2 shadow-[2px_2px_0px_0px_var(--shadow-color)] px-2 py-0.5 bg-race-board text-secondary-foreground",
                className
            )}
        >
            {pos}
        </Badge>
    );
}
