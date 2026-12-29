'use client';

import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { cn } from '@/lib/utils';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';

/**
 * Let players switch dictionary sections on one side of the race.
 * When the tabs no longer fit, a menu keeps the same section selected.
 *
 * @param props - The sections available for one word.
 * @param props.sections - Labels in display order, each with a unique value.
 * @param props.initialSection - Value to select when the component mounts.
 * RaceLane uses the word as a React key so a new word gets a fresh selection.
 * @param props.children - One TabsContent panel per section. Its value must
 * match the corresponding section's value.
 * @returns The selected panel and the controls that fit in this lane.
 */
export function SectionTabs({ sections, initialSection, children }: {
    sections: { value: string; label: string }[];
    initialSection: string;
    children: ReactNode;
}) {
    const [selected, setSelected] = useState(initialSection);

    // Reserve the row's height until we know which control fits. Otherwise
    // a narrow screen can briefly show clipped tabs before React starts.
    const [control, setControl] = useState<'tabs' | 'menu' | null>(sections.length === 1 ? 'tabs' : null);
    const availableSpace = useRef<HTMLDivElement>(null);
    const tabRow = useRef<HTMLDivElement>(null);

    // Choose the control before the browser paints the row. A single
    // section needs no menu because there is nothing to switch to.
    useLayoutEffect(() => {
        const container = availableSpace.current;
        const row = tabRow.current;
        if (!container || !row || sections.length < 2) return;

        // Collide lanes can have different sets of labels. Measure each row
        // at its natural width, including after the page font finishes loading.
        const checkFit = () => setControl(row.offsetWidth > container.clientWidth ? 'menu' : 'tabs');
        checkFit();
        const observer = new ResizeObserver(checkFit);
        observer.observe(container);
        observer.observe(row);
        return () => observer.disconnect();
    }, [sections.length]);

    return (
        <Tabs value={selected} onValueChange={setSelected} className="min-h-0 w-full max-w-4xl flex-1">
            <div
                ref={availableSpace}
                className={cn('relative flex shrink-0 justify-center overflow-clip', sections.length === 1 && 'hidden sm:flex')}
            >
                {/* Keep the row measurable while the menu is visible. Hidden tabs
                    must disappear immediately, so only animate their colors. */}
                <div
                    ref={tabRow}
                    className={cn(
                        'w-max shrink-0 rounded-xl border-2 border-border bg-card p-1',
                        control !== 'tabs' && 'invisible',
                        control === 'menu' && 'absolute',
                    )}
                >
                    <TabsList aria-label="Dictionary section" className="flex border-none bg-transparent p-0">
                        {sections.map(({ value, label }) => (
                            <TabsTrigger
                                key={value}
                                value={value}
                                className="transition-colors px-3 py-2 text-xs font-bold tracking-widest text-card-foreground uppercase group-data-[variant=default]/tabs-list:data-[state=active]:shadow-none data-[state=active]:bg-primary data-[state=active]:text-primary-foreground"
                            >
                                {label}
                            </TabsTrigger>
                        ))}
                    </TabsList>
                </div>
                {control === 'menu' && (
                    <Select value={selected} onValueChange={setSelected}>
                        <SelectTrigger aria-label="Dictionary section" className="w-full max-w-xs border-2 border-border bg-primary font-bold text-primary-foreground data-[size=default]:h-12">
                            <SelectValue />
                        </SelectTrigger>
                        <SelectContent position="popper" collisionPadding={12} className="border-2 border-border">
                            {sections.map(({ value, label }) => (
                                <SelectItem key={value} value={value} className="min-h-10 font-semibold">{label}</SelectItem>
                            ))}
                        </SelectContent>
                    </Select>
                )}
            </div>
            {children}
        </Tabs>
    );
}
