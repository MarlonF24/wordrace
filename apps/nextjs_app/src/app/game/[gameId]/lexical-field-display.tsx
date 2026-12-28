import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { 
    type SelectableEntryLexicalKey, 
    OBJECT_FIELDS_TO_PRINT, 
    type WordRecord,
    type RichText
} from "@/lib/db/dictionary/types";

import { PosBadge } from "./pos-badge";
import { RichTextRenderer } from "./rich-text-renderer";


/**
 * Wrap one dictionary field's printable text in a badge.
 *
 * @param props - Text value and lane behavior for the badge.
 * @param props.tokens - RichText from a configured property such as synonym.word.
 * @param props.side - RaceHistory receiving clicks on enabled word tokens.
 * @param props.className - Optional additional classes merged with badge styling.
 * @returns A styled badge containing RichTextRenderer; the badge itself adds no move.
 */
export function LexicalFieldBadge({
    tokens, 
    side,
    className 
}: { 
    tokens: RichText; 
    side: "start" | "target";
    className?: string;
}) {
    
    return (
        <Badge 
            variant="secondary" 
            className={cn(
                "text-base font-semibold py-1.5 px-3 border-2 border-border bg-primary text-secondary-foreground transition-all shadow-sm flex flex-wrap gap-x-0 h-auto whitespace-normal max-w-full rounded-none",
                className
            )}
        >
            <RichTextRenderer tokens={tokens} side={side} />
        </Badge>
    );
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
    

    const printKeys = (OBJECT_FIELDS_TO_PRINT)[lexicalKey] || [];
    
    return (
        <div className="flex flex-col space-y-8">
            {record.lexicalEntries.map((entry, entryIdx) => {
                const val = entry[lexicalKey];
                if (!val) return null;

                const items = Array.isArray(val) ? val : [val];
                
                return (
                    <div key={entryIdx} className="flex flex-col gap-3">
                        <div className="flex items-center">
                            <PosBadge pos={entry.pos} />
                        </div>
                        <div className="flex flex-wrap gap-2">
                            {items.map((item, idx) => {
                                return (printKeys as (keyof typeof item)[]).map((pk) => (
                                    <LexicalFieldBadge 
                                        key={`${idx}-${pk}`}
                                        tokens={item[pk]}
                                        side={side}
                                    />
                                ));
                            })}
                        </div>
                    </div>
                );
            })}
        </div>
    );
}
