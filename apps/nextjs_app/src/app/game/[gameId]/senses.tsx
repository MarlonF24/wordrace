/** Show numbered meanings, including gaps left by the player's section choices. */
import { ChevronDown } from 'lucide-react';
import { LEXICAL_KEY_DISPLAYS } from '@/app/dictionary-sections';
import { Collapsible, CollapsibleTrigger, CollapsibleContent } from '@/components/ui/collapsible';
import { SectionItems } from './lexical-field-display';
import type { MeaningSection } from '@/lib/dictionary-text';
import type { MeaningRow } from './meaning-rows';
import { PosBadge } from './pos-badge';
import { RichTextRenderer } from './rich-text-renderer';

type Side = 'start' | 'target';

/**
 * Show the numbered meanings (senses) for each dictionary entry.
 * Each entry keeps its part of speech and starts numbering at one.
 *
 * @param props - The entries for the current word on one side of the race.
 * @param props.entries - Each entry's part of speech and the rows returned by
 * `meaningRows`, including ranges with no text in the selected sections.
 * @param props.side - History to extend when the player follows a link.
 * @returns One list per entry, or a message if the word has no entries.
 */
export function SensesDisplay({ entries, side }: {
    entries: { pos: string; rows: MeaningRow[] }[];
    side: Side;
}) {
    if (!entries.length) return <p>No meanings found.</p>;

    return (
        <div className="space-y-4">
            {entries.map(({ pos, rows }, index) => {
                // Put a single empty range beside the part of speech when space allows.
                const empty = rows.length === 1 && rows[0].kind === 'empty';
                return (
                    <div key={index} className={empty ? 'flex flex-wrap items-center gap-3' : 'space-y-3'}>
                        <PosBadge pos={pos} />
                        <MeaningList rows={rows} depth={0} side={side} />
                    </div>
                );
            })}
        </div>
    );
}

/**
 * Label a meaning according to its level in the dictionary.
 *
 * @param index - Position among meanings with the same parent, starting at zero.
 * @param depth - Zero for a main meaning, one for its children and so on.
 * @returns A number for main meanings, letters for children (a through z, then aa, ab)
 * and a bullet for deeper meanings.
 */
function marker(index: number, depth: number): string {
    if (depth === 0) return String(index + 1);
    if (depth > 1) return '•';

    // Build the label from right to left. Subtract one because a represents 1.
    let letters = '';
    for (let n = index + 1; n > 0; n = Math.floor((n - 1) / 26)) {
        letters = String.fromCharCode(97 + (n - 1) % 26) + letters;
    }
    return letters;
}

/**
 * Label a gap using its first and last indices, both inclusive. Below the
 * lettered level, bullets have no number, so show how many meanings are empty.
 */
function emptyRange(first: number, last: number, depth: number) {
    if (depth > 1) return last === first ? '•' : `• × ${last - first + 1}`;
    if (first === last) return marker(first, depth);
    return `${marker(first, depth)}–${marker(last, depth)}`;
}

/**
 * Show each meaning under its original parent. A child can continue the
 * parent's sentence, so the dictionary stores only the part it adds.
 *
 * @param props - One level of the list of meanings.
 * @param props.rows - Meanings and empty ranges that share a parent.
 * @param props.depth - Number of parents above this list. Zero starts a numbered list.
 * @param props.side - History to extend for links at this level and below.
 */
function MeaningList({ rows, depth, side }: { rows: MeaningRow[]; depth: number; side: Side }) {
    if (!rows.length) return null;

    return (
        <ul className={depth === 0 ? "space-y-3 pl-3" : "space-y-3"}>
            {rows.map(row => {
                if (row.kind === 'empty') {
                    return (
                        <li key={row.index} className="text-sm text-muted-foreground">
                            <span className="font-bold">{emptyRange(row.index, row.lastIndex, depth)}</span>
                            {' · No text in selected sections'}
                        </li>
                    );
                }

                // When a meaning has no visible definition, its other sections
                // are the main content. Keep those links in view.
                const { glosses, sections, children } = row;
                return (
                    <li key={row.index} className="flex items-start gap-2">
                        <span className="min-w-5 shrink-0 font-bold leading-relaxed">
                            {marker(row.index, depth)}{depth < 2 && '.'}
                        </span>
                        <div className="min-w-0 flex-1 space-y-2">
                            {glosses && (
                                <div className={depth ? 'leading-relaxed text-muted-foreground' : 'leading-relaxed md:text-lg'}>
                                    <RichTextRenderer tokens={glosses} side={side} />
                                </div>
                            )}
                            {sections.length > 0 && (
                                <MeaningSections sections={sections} side={side} collapsible={!!glosses} />
                            )}
                            <MeaningList rows={children} depth={depth + 1} side={side} />
                        </div>
                    </li>
                );
            })}
        </ul>
    );
}

/**
 * Show a meaning's examples and related words directly or under a single button.
 *
 * @param props - Additional text for a single meaning.
 * @param props.sections - Nonempty sections in dictionary order.
 * @param props.side - History to extend when the player follows a link.
 * @param props.collapsible - Let the player expand the sections below a visible definition.
 */
function MeaningSections({ sections, side, collapsible }: {
    sections: MeaningSection[];
    side: Side;
    collapsible: boolean;
}) {
    // A button naming a single section already serves as its heading.
    const showHeadings = !collapsible || sections.length > 1;
    const headingSize = collapsible ? 'text-xs' : 'text-sm md:text-base';
    const items = sections.map(({ key, texts }) => (
        <div key={key} className="space-y-1">
            {showHeadings && <h3 className={`font-bold ${headingSize}`}>{LEXICAL_KEY_DISPLAYS[key].label}</h3>}
            <SectionItems texts={texts} side={side} />
        </div>
    ));
    if (!collapsible) return items;

    // Name the available sections before the player opens them.
    const labels = sections.map(({ key }) => LEXICAL_KEY_DISPLAYS[key].label);
    return (
        <Collapsible className="group rounded-md border border-border/50 bg-muted/20">
            <CollapsibleTrigger className="flex w-full items-center justify-between gap-2 p-2 text-left text-sm font-bold hover:bg-muted">
                {labels.join(', ')}
                <ChevronDown className="size-4 shrink-0 group-data-[state=open]:rotate-180" />
            </CollapsibleTrigger>
            <CollapsibleContent className="space-y-3 border-t border-border/50 p-3">
                {items}
            </CollapsibleContent>
        </Collapsible>
    );
}
