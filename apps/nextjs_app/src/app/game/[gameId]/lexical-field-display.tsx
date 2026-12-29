import { Badge } from "@/components/ui/badge";
import {
    type FlatObjectSelectableLexicalKey,
    type RichText,
    type SelectableEntryLexicalKey,
    type WordRecord,
    OBJECT_FIELDS_TO_PRINT,
} from "@/lib/db/dictionary/types";

import { PosBadge } from "./pos-badge";
import { RichTextRenderer } from "./rich-text-renderer";

/**
 * Show the same parts of an item whether it belongs to a whole entry
 * or a single meaning. For example, a synonym uses `word` in both places.
 * Skip a missing property so an incomplete item cannot break the page.
 */
export function SectionItems({
    section,
    items,
    side,
}: {
    section: FlatObjectSelectableLexicalKey;
    items: readonly Partial<Record<string, RichText>>[];
    side: "start" | "target";
}) {
    // Preserve the dictionary's item order and the configured order of properties.
    const properties = OBJECT_FIELDS_TO_PRINT[section];
    return items.map((item, index) => properties.map((property) => {
        const tokens = item[property];
        if (!tokens) return null;

        return (
            <Badge
                key={`${index}-${property}`}
                variant="secondary"
                className="text-base font-semibold py-1.5 px-3 border-2 border-border bg-primary text-secondary-foreground transition-all shadow-sm flex flex-wrap gap-x-0 h-auto whitespace-normal max-w-full rounded-none"
            >
                <RichTextRenderer tokens={tokens} side={side} />
            </Badge>
        );
    }));
}

/**
 * Render one selected entry-level section across all entries for a word.
 *
 * OBJECT_FIELDS_TO_PRINT selects the printable properties, such as a synonym's
 * word or a category's name. Entries without the section contribute no content.
 *
 * @param props - Section, filtered dictionary record, and lane.
 * @param props.lexicalKey - Name of an entry-level section such as synonyms.
 * @param props.record - WordRecord already filtered to the current game's fields.
 * @param props.side - RaceHistory receiving clicks in all rendered values.
 * @returns Values grouped under the source entries' part-of-speech labels.
 */
export function LexicalFieldDisplay({
    lexicalKey,
    record,
    side
}: {
    lexicalKey: SelectableEntryLexicalKey;
    record: WordRecord;
    side: "start" | "target";
}) {

    // Only entries with this section should contribute a part-of-speech heading.
    return (
        <div className="flex flex-col space-y-8">
            {record.lexicalEntries.map((entry, entryIdx) => {
                const items = entry[lexicalKey];
                if (!items) return null;

                return (
                    <div key={entryIdx} className="flex flex-col gap-3">
                        <div className="flex items-center">
                            <PosBadge pos={entry.pos} />
                        </div>
                        <div className="flex flex-wrap gap-2">
                            <SectionItems section={lexicalKey} items={items} side={side} />
                        </div>
                    </div>
                );
            })}
        </div>
    );
}
