'use client';

/** Load the canvas graph only when requested, leaving table browsing lightweight. */
import dynamic from 'next/dynamic';
import type { WordGraphProps } from './word-graph-canvas';

const WordGraphCanvas = dynamic(() => import('./word-graph-canvas'), {
    ssr: false,
    loading: () => (
        <div className="grid h-96 place-items-center text-sm text-muted-foreground" role="status">
            Arranging your words…
        </div>
    ),
});

/** Render a graph from buildWordGraph output and the matching games for selection.
 * The renderer is browser-only because it reads theme tokens and uses canvas.
 *
 * @param props.data - Moves and visit counts, including whether the graph omitted words.
 * @param props.races - Starting words and IDs for the games shown on the graph.
 * @param props.historyLimited - Whether the query omitted older games.
 * @param props.initialRaceId - Game to highlight initially, if any.
 * @returns A lazy-loaded canvas with selection controls, or its loading status.
 */
export function WordGraph(props: WordGraphProps) {
    return <WordGraphCanvas {...props} />;
}
