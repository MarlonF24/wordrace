/** Display selected links on a whole dictionary entry or inside one meaning. */
import { Badge } from "@/components/ui/badge";
import type { RichText } from "@/lib/db/dictionary/types";
import { PosBadge } from "./pos-badge";
import { RichTextRenderer } from "./rich-text-renderer";

/**
 * Show each synonym, example or other item in its own badge. The words
 * inside a badge follow the same click rules as words in a definition.
 *
 * @param props - The items to show on one side of the race.
 * @param props.texts - One list of words and literal text per badge.
 * @param props.side - History to extend when the player follows a link.
 */
export function SectionItems({ texts, side }: { texts: RichText[]; side: "start" | "target" }) {
    return (
        <div className="flex flex-wrap gap-2">
            {texts.map((tokens, index) => (
                <Badge
                    key={index}
                    variant="secondary"
                    className="h-auto max-w-full flex-wrap gap-x-0 rounded-none bg-muted px-3 py-1.5 text-base font-semibold whitespace-normal text-card-foreground shadow-sm"
                >
                    <RichTextRenderer tokens={tokens} side={side} />
                </Badge>
            ))}
        </div>
    );
}

/**
 * Show one section across all entries that have text for it. For example,
 * the Synonyms panel can have separate lists for the noun and verb entries.
 *
 * @param props - One section of the current word on one side of the race.
 * @param props.entries - Only entries with text in this section, in dictionary
 * order. Each entry supplies its part of speech and the items to display.
 * @param props.side - History to extend when the player follows a link.
 */
export function LexicalFieldDisplay({
    entries,
    side,
}: {
    entries: { pos: string; texts: RichText[] }[];
    side: "start" | "target";
}) {
    return (
        <div className="space-y-8">
            {entries.map(({ pos, texts }, index) => (
                <div key={index} className="flex flex-col items-start gap-3">
                    <PosBadge pos={pos} />
                    <SectionItems texts={texts} side={side} />
                </div>
            ))}
        </div>
    );
}
