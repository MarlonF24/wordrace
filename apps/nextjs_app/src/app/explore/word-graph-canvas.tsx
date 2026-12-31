'use client';

/** Explore moves from saved games by selecting words on the graph or in the list. */
import { useEffect, useMemo, useRef, useState } from 'react';
import Link from 'next/link';
import ForceGraph2D, { type ForceGraphMethods, type NodeObject, type LinkObject } from 'react-force-graph-2d';
import { Focus, Minus, Plus, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { NativeSelect } from '@/components/ui/native-select';
import {
    GRAPH_GAME_LIMIT,
    GRAPH_NODE_LIMIT,
    type GraphGameSummary,
    type WordGraphData,
    type WordGraphNode,
    type WordGraphLink,
} from '@/lib/word-graph';

/** Store only the selection so a refresh can update the counts and list of matching games. */
type GraphSelection = { kind: 'word'; word: string } | { kind: 'hop'; source: string; target: string } | null;

/** Read a word before or after the graph library replaces its spelling with a node object. */
function endpointWord(endpoint: string | number | NodeObject<WordGraphNode> | undefined): string {
    return typeof endpoint === 'object' ? endpoint.id : String(endpoint ?? '');
}

/** The graph uses the same games for the arrows and the game selector. */
export interface WordGraphProps {
    data: WordGraphData;
    races: GraphGameSummary[];
    historyLimited: boolean;
    initialRaceId?: string;
}

/** Show where the player went in one game or across all games on the graph.
 * Players can also select words and explore connections without using the canvas.
 *
 * @param props.data - Visits and moves. The layout works on a copy so it can move words freely.
 * @param props.races - Starting words and game IDs for the games included in the graph.
 * @param props.historyLimited - Whether the query left out older matching games.
 * @param props.initialRaceId - Highlight this game on first display if it is still present.
 * @returns The graph, keyboard controls and links to the selected games.
 */
export default function WordGraphCanvas({ data, races, historyLimited, initialRaceId }: WordGraphProps) {
    // This renderer is loaded only in the browser. Read the actual theme tokens
    // instead of maintaining another palette inside the canvas implementation.
    const [colors] = useState(() => {
        const style = getComputedStyle(document.documentElement);
        const color = (name: string) => style.getPropertyValue(name).trim();
        return {
            background: color('--card'),
            node: color('--secondary'),
            selected: color('--primary'),
            link: color('--muted-foreground'),
            text: color('--card-foreground'),
        };
    });
    const fitted = useRef(false);
    const container = useRef<HTMLDivElement>(null);
    const graph = useRef<ForceGraphMethods<WordGraphNode, WordGraphLink>>(undefined);
    const [width, setWidth] = useState(600);
    const [selection, setSelection] = useState<GraphSelection>(null);
    const [hoveredWord, setHoveredWord] = useState('');
    const [raceId, setRaceId] = useState(initialRaceId ?? '');
    const [reducedMotion, setReducedMotion] = useState(true);

    // The simulation mutates coordinates and endpoints. Keep those changes out of server data.
    const graphData = useMemo(
        () => ({ nodes: data.nodes.map((node) => ({ ...node })), links: data.links.map((link) => ({ ...link })) }),
        [data]
    );
    useEffect(() => {
        // Use the library's forces to keep disconnected routes near the main graph.
        graph.current?.d3Force('charge')?.strength?.(-15);
        graph.current?.d3Force('charge')?.distanceMax?.(180);
        graph.current?.d3Force('link')?.distance?.(25);
    }, [graphData]);

    // Filters can remove a game, word or move. Only show selections that still exist.
    const selectedWord =
        selection?.kind === 'word' && data.nodes.some((node) => node.id === selection.word) ? selection.word : '';
    const selectedEdge =
        selection?.kind === 'hop'
            ? data.links.find((link) => link.source === selection.source && link.target === selection.target)
            : undefined;
    const selectedRace = races.some((race) => race.id === raceId) ? raceId : '';

    // Hover temporarily reveals local labels; clicking keeps a selection after the pointer leaves.
    const focusedWord = data.nodes.some((node) => node.id === hoveredWord) ? hoveredWord : selectedWord;
    const neighbors = useMemo(() => {
        // Reveal labels for moves in either direction without changing the arrows.
        const words = new Set<string>();
        for (const { source, target } of data.links) {
            if (source === focusedWord) words.add(target);
            if (target === focusedWord) words.add(source);
        }
        return words;
    }, [data.links, focusedWord]);

    // A selected arrow belongs to specific games. For a word, show games
    // where the player moved to or from that word.
    const connections = data.links.filter((link) => link.source === selectedWord || link.target === selectedWord);
    const relevantGames =
        selectedEdge?.gameIds ?? (selectedWord ? [...new Set(connections.flatMap((link) => link.gameIds))] : []);

    // New filtered data needs one fresh fit after its simulation settles.
    useEffect(() => {
        fitted.current = false;
    }, [data]);

    useEffect(() => {
        // Follow the real container and the OS motion preference, including later changes.
        const resize = new ResizeObserver((entries) => setWidth(entries[0].contentRect.width));
        if (container.current) resize.observe(container.current);
        const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
        const updateMotion = () => setReducedMotion(preference.matches);
        updateMotion();
        preference.addEventListener('change', updateMotion);
        return () => {
            resize.disconnect();
            preference.removeEventListener('change', updateMotion);
        };
    }, []);

    /** Select a word, clear the edge selection and center the camera on its current position. */
    function focusWord(word: string) {
        setSelection(word ? { kind: 'word', word } : null);
        const node = graphData.nodes.find((node) => node.id === word) as NodeObject<WordGraphNode> | undefined;
        if (node) graph.current?.centerAt(node.x, node.y, reducedMotion ? 0 : 350);
    }

    /** Decide which arrows should stand out when the player selects a game or word.
     *
     * @param link - Arrow drawn by the graph library. Its ends may already be node objects.
     * @returns True for a move in the selected game or a move to or from the focused word.
     */
    function linkHighlighted(link: LinkObject<WordGraphNode, WordGraphLink>): boolean {
        return (
            (selectedRace !== '' && link.gameIds.includes(selectedRace)) ||
            (focusedWord !== '' &&
                (endpointWord(link.source) === focusedWord || endpointWord(link.target) === focusedWord))
        );
    }

    return (
        <div>
            <div className="flex flex-wrap items-end gap-3 p-4 sm:px-6">
                <label className="grid min-w-40 flex-1 gap-1 text-xs font-bold">
                    Find a word
                    <NativeSelect
                        aria-label="Find a word on your graph"
                        value={selectedWord}
                        onChange={(event) => focusWord(event.target.value)}
                    >
                        <option value="">Choose a word…</option>
                        {data.nodes
                            .toSorted((a, b) => a.id.localeCompare(b.id))
                            .map((node) => (
                                <option key={node.id} value={node.id}>
                                    {node.id}
                                </option>
                            ))}
                    </NativeSelect>
                </label>
                <label className="grid min-w-40 flex-1 gap-1 text-xs font-bold">
                    Highlight a race
                    <NativeSelect value={selectedRace} onChange={(event) => setRaceId(event.target.value)}>
                        <option value="">All connections</option>
                        {races.map((race, index) => (
                            <option key={race.id} value={race.id}>
                                {race.startWord} / {race.targetWord} · Race {index + 1}
                            </option>
                        ))}
                    </NativeSelect>
                </label>
                <div className="flex gap-2">
                    <Button
                        size="icon"
                        variant="outline"
                        aria-label="Zoom in"
                        onClick={() => graph.current?.zoom((graph.current.zoom() ?? 1) * 1.4, reducedMotion ? 0 : 200)}
                    >
                        <Plus />
                    </Button>
                    <Button
                        size="icon"
                        variant="outline"
                        aria-label="Zoom out"
                        onClick={() => graph.current?.zoom((graph.current.zoom() ?? 1) / 1.4, reducedMotion ? 0 : 200)}
                    >
                        <Minus />
                    </Button>
                    <Button variant="outline" onClick={() => graph.current?.zoomToFit(reducedMotion ? 0 : 350, 45)}>
                        <Focus />
                        Fit graph
                    </Button>
                </div>
            </div>
            <div ref={container} className="relative overflow-hidden border-y-2 border-border bg-card">
                <div
                    role="img"
                    aria-label={`Personal word graph with ${data.nodes.length} words and ${data.links.length} directed ${data.links.length === 1 ? 'connection' : 'connections'}. Use the word selector and connection list for text access.`}
                >
                    <ForceGraph2D
                        ref={graph}
                        graphData={graphData}
                        width={width}
                        height={460}
                        backgroundColor={colors.background}
                        nodeLabel={() => ''}
                        nodeVal={(node) => Math.min(20, 3 + 3 * Math.log2(node.visits + 1))}
                        nodeColor={(node) => (node.id === focusedWord ? colors.selected : colors.node)}
                        linkColor={(link) => (linkHighlighted(link) ? colors.selected : colors.link)}
                        linkWidth={(link) => (linkHighlighted(link) ? 2.5 : 1)}
                        linkDirectionalArrowLength={4}
                        linkDirectionalArrowRelPos={0.85}
                        linkCurvature={0.12}
                        d3VelocityDecay={0.55}
                        cooldownTicks={reducedMotion ? 0 : 60}
                        warmupTicks={reducedMotion ? 100 : 30}
                        onEngineStop={() => {
                            if (!fitted.current) {
                                graph.current?.zoomToFit(0, 45);
                                fitted.current = true;
                            }
                        }}
                        onNodeClick={(node) => focusWord(node.id)}
                        onNodeHover={(node) => setHoveredWord(node?.id ?? '')}
                        onLinkClick={(link) => {
                            setSelection({
                                kind: 'hop',
                                source: endpointWord(link.source),
                                target: endpointWord(link.target),
                            });
                        }}
                        onBackgroundClick={() => {
                            setSelection(null);
                        }}
                        nodeCanvasObjectMode={() => 'after'}
                        nodeCanvasObject={(node, context, scale) => {
                            // Labels gain detail as the player zooms in; selected words remain readable.
                            if (scale < 0.8 && node.id !== focusedWord && !neighbors.has(node.id)) return;
                            const size = (node.id === focusedWord ? 16 : 11) / scale;
                            context.letterSpacing = '0px';
                            context.font = `${node.id === focusedWord ? 'bold ' : ''}${size}px system-ui`;
                            context.textAlign = 'center';
                            context.textBaseline = 'top';
                            context.fillStyle = colors.text;
                            context.fillText(node.id, node.x ?? 0, (node.y ?? 0) + 7);
                        }}
                    />
                </div>
                <div className="pointer-events-none absolute left-3 top-3 rounded border border-border/20 bg-card/95 px-3 py-2 text-xs text-muted-foreground">
                    {data.nodes.length} words · {data.links.length}{' '}
                    {data.links.length === 1 ? 'connection' : 'connections'}
                    <br />
                    Tap a word or arrow to explore
                </div>
                {(selectedWord || selectedEdge) && (
                    <div className="word-graph-selection absolute bottom-3 left-3 right-3 max-h-56 overflow-y-auto rounded-lg border-2 border-border bg-card p-4 shadow-sm sm:left-auto sm:w-80">
                        <Button
                            aria-label="Clear graph selection"
                            variant="outline"
                            size="icon"
                            className="absolute right-1 top-1"
                            onClick={() => {
                                setSelection(null);
                            }}
                        >
                            <X />
                        </Button>
                        <p className="pr-6 font-(family-name:--font-space-grotesk) text-xl font-bold">
                            {selectedWord || `${selectedEdge?.source} → ${selectedEdge?.target}`}
                        </p>
                        <p className="mt-1 text-xs text-muted-foreground">
                            {selectedEdge
                                ? `You made this move ${selectedEdge.count === 1 ? 'once' : `${selectedEdge.count} times`}.`
                                : `${connections.length} observed ${connections.length === 1 ? 'connection' : 'connections'}`}
                        </p>
                        <ul className="mt-3 space-y-2 text-xs">
                            {races
                                .filter((race) => relevantGames.includes(race.id))
                                .map((race) => (
                                    <li key={race.id}>
                                        <Link
                                            className="font-bold underline underline-offset-2"
                                            href={`/explore/race/${race.id}`}
                                        >
                                            {race.startWord} / {race.targetWord} · View route and rules
                                        </Link>
                                    </li>
                                ))}
                        </ul>
                    </div>
                )}
            </div>
            <div className="space-y-2 p-4 text-xs leading-relaxed text-muted-foreground sm:px-6">
                <p>
                    Each arrow shows a move you made. Games can have different rules, so you might not be able to follow
                    all these arrows in one race. Select a race to highlight its recorded route.
                </p>
                {(historyLimited || data.truncated) && (
                    <p>
                        Showing up to {GRAPH_GAME_LIMIT} recent matching games and {GRAPH_NODE_LIMIT} words. Narrow the
                        filters to explore a smaller part of your history.
                    </p>
                )}
                {selectedWord && (
                    <details>
                        <summary className="cursor-pointer font-bold text-card-foreground">
                            Connections for {selectedWord}
                        </summary>
                        <ul className="mt-2 space-y-1">
                            {connections.map((link) => (
                                <li key={JSON.stringify([link.source, link.target])}>
                                    {link.source} → {link.target} · {link.count} {link.count === 1 ? 'move' : 'moves'}
                                </li>
                            ))}
                        </ul>
                    </details>
                )}
            </div>
        </div>
    );
}
