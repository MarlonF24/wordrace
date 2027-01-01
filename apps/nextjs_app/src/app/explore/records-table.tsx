'use client';

/** Display server-filtered public summaries; solution paths never enter these props. */
import { GAME_MODES } from '@/lib/game-modes';
import { createColumnHelper, tableFeatures, useTable } from '@tanstack/react-table';
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from '@/components/ui/table';
import type { DistanceRecord } from '@/lib/db/data/exploration';
import { Badge } from '@/components/ui/badge';
import { RulesSummary } from './rules-summary';
import { ReplayButton } from './replay-button';

// Sorting and pagination happen over the complete database result, before these rows arrive.
const features = tableFeatures({});
const column = createColumnHelper<typeof features, DistanceRecord>();
const columns = column.columns([
    column.display({
        id: 'pair',
        header: 'Word pair',
        cell: ({ row }) => (
            <div>
                <div className="font-(family-name:--font-space-grotesk) text-lg font-bold">
                    {row.original.definition.startWord}
                    <span className="mx-2 text-muted-foreground">{GAME_MODES[row.original.definition.mode].arrow}</span>
                    {row.original.definition.targetWord}
                </div>
                {row.original.playedByYou && (
                    <span className="text-xs text-muted-foreground">You tried this challenge</span>
                )}
            </div>
        ),
    }),
    column.accessor('distance', {
        header: 'Minimum',
        cell: ({ getValue }) => (
            <span className="whitespace-nowrap font-mono text-lg font-bold">
                {getValue()} <span className="text-xs font-normal">{getValue() === 1 ? 'move' : 'moves'}</span>
            </span>
        ),
    }),
    column.accessor('bestFinish', {
        header: 'Best player finish',
        cell: ({ row, getValue }) => {
            const moves = getValue();
            if (moves === null) return <span className="text-muted-foreground">No verified finish</span>;

            // Count everyone who finished under these rules, including longer routes.
            const players = row.original.completedPlayers;
            return (
                <div className="space-y-1">
                    <Badge variant="success">
                        {moves} {moves === 1 ? 'move' : 'moves'}
                    </Badge>
                    <p className="text-xs text-muted-foreground">
                        {players} {players === 1 ? 'player' : 'players'} finished
                    </p>
                </div>
            );
        },
    }),
    column.display({
        id: 'rules',
        header: 'Rules',
        cell: ({ row }) => (
            <div className="min-w-52">
                <RulesSummary rules={row.original.definition} />
            </div>
        ),
    }),
    column.display({ id: 'play', header: 'Play', cell: ({ row }) => <ReplayButton rules={row.original.definition} /> }),
]);

/** Let players compare the shortest known distances and try a challenge.
 *
 * @param props.records - One page of public results in the order selected on the server.
 * @returns A table of word pairs, rules, distances and actions to start a new race.
 */
export function RecordsTable({ records }: { records: DistanceRecord[] }) {
    const table = useTable({ features, columns, data: records, getRowId: (row) => row.id });
    return (
        <Table className="max-sm:[&_td]:px-2 max-sm:[&_th]:px-2">
            <TableHeader>
                {table.getHeaderGroups().map((group) => (
                    <TableRow key={group.id}>
                        {group.headers.map((header) => (
                            <TableHead key={header.id}>
                                <table.FlexRender header={header} />
                            </TableHead>
                        ))}
                    </TableRow>
                ))}
            </TableHeader>
            <TableBody>
                {table.getRowModel().rows.map((row) => (
                    <TableRow key={row.id}>
                        {row.getAllCells().map((cell) => (
                            <TableCell key={cell.id}>
                                <table.FlexRender cell={cell} />
                            </TableCell>
                        ))}
                    </TableRow>
                ))}
            </TableBody>
        </Table>
    );
}
