/**
 * Prepare the sections a player selected for display. Keep the dictionary's
 * numbering so a synonym on meaning 12 still appears under 12 when the
 * first eleven meanings have no text to show.
 */
import type { GlossNode, RichText } from '@/lib/db/dictionary/types';
import { meaningContent, type MeaningSection } from '@/lib/dictionary-text';

/**
 * One meaning or a range of empty meanings under the same parent.
 * Both indices count from zero in the original list. An empty range
 * includes `lastIndex`, so indices 0 through 3 appear as “1–4”.
 */
export type MeaningRow =
    | { kind: 'empty'; index: number; lastIndex: number }
    | {
          kind: 'meaning';
          index: number;
          glosses?: RichText;
          sections: MeaningSection[];
          children: MeaningRow[];
      };

/**
 * Group consecutive meanings that have no text in the selected sections.
 * A parent stays visible if any child or deeper meaning still has text.
 *
 * @param nodes - Meanings in dictionary order, with unselected sections removed.
 * @returns Rows for this level, with more specific meanings nested under
 * their parents. Each row keeps its original position in `nodes`.
 */
export function meaningRows(nodes: GlossNode[]): MeaningRow[] {
    const rows: MeaningRow[] = [];
    for (const [index, node] of nodes.entries()) {
        // Use the same text the server checks when a player clicks a word.
        const { glosses, sections } = meaningContent(node);

        // Check the whole branch before including it in an empty range.
        const children = meaningRows(node.children);
        if (glosses || sections.length || children.some((child) => child.kind === 'meaning')) {
            rows.push({ kind: 'meaning', index, glosses, sections, children });
            continue;
        }

        // Extend a gap only when the previous meaning was also empty.
        // A visible meaning between two gaps keeps their ranges separate.
        const previous = rows.at(-1);
        if (previous?.kind === 'empty') previous.lastIndex = index;
        else rows.push({ kind: 'empty', index, lastIndex: index });
    }
    return rows;
}
