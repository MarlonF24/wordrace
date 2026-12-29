'use client';

import { useActionState, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group';
import { Label } from '@/components/ui/label';
import { startGameAction } from './start-game-action';
import { GAME_MODES, type GameMode } from '@/lib/game-modes';
import { makeEnabledKeySet, type EnabledKeySet } from '@/lib/enabled-keys';
import type { GameSettings } from '@/lib/db/data/schema';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Checkbox } from '@/components/ui/checkbox';

import {
    SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
    SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
    SELECTABLE_SHARED_LEXICAL_KEYS,
    SELECTABLE_LEXICAL_KEYS,
    type SelectableLexicalKey,
} from '@/lib/db/dictionary/types';

/**
 * Explain each dictionary section beside its checkbox. Use examples
 * when the player may be unfamiliar with the name of the section.
 */
const LEXICAL_KEY_DISPLAYS: Record<SelectableLexicalKey, { label: string; desc: string }> = {
    glosses: { label: 'Definitions', desc: 'Explanations of what the word means' },
    antonyms: { label: 'Antonyms', desc: 'Words with opposite meanings' },
    synonyms: { label: 'Synonyms', desc: 'Words with similar meanings' },
    hypernyms: { label: 'Hypernyms', desc: 'Words with more general meanings' },
    hyponyms: { label: 'Hyponyms', desc: 'Words with more specific meanings' },
    holonyms: { label: 'Holonyms', desc: 'Larger things that include this part, such as a car for a wheel' },
    meronyms: { label: 'Meronyms', desc: 'Parts of this thing, such as a wheel for a car' },
    derived: { label: 'Derived Words', desc: 'Words that are derived from the base word' },
    related: { label: 'Related Words', desc: 'Words listed as related in the dictionary' },
    categories: { label: 'Categories', desc: 'Categories or domains the word belongs to' },
    examples: { label: 'Examples', desc: 'Example sentences using the word' },
    coordinate_terms: { label: 'Coordinate Terms', desc: 'Other members of the same group, such as pears and apples' },
} as const;

/**
 * Copy the selected sections that belong in this group. For example,
 * a definition describes one meaning and a category applies to the whole entry.
 * Each selected key has the value true. Leave unselected keys out.
 */
function selectedSections<T extends SelectableLexicalKey>(
    selected: ReadonlySet<SelectableLexicalKey>,
    choices: readonly T[]
): EnabledKeySet<T> {
    return makeEnabledKeySet(choices.filter((section) => selected.has(section)));
}

/**
 * Check that a submitted form value names a configured game mode.
 *
 * @param value - FormData field that may be text, a file, or absent.
 * @returns True if the form supplied the name of a mode the game supports.
 */
function isGameMode(value: FormDataEntryValue | null): value is GameMode {
    return typeof value === 'string' && Object.hasOwn(GAME_MODES, value);
}

/**
 * Start a race with the words, mode and options the player chose.
 * The options live in React state so closing the popover keeps the choices.
 * If the server rejects a word, show its message here.
 */
export default function StartGameForm() {
    // Start with just the definitions selected.
    const [selectedLexicalFields, setSelectedLexicalFields] = useState<ReadonlySet<SelectableLexicalKey>>(
        () => new Set<SelectableLexicalKey>(['glosses'])
    );
    const [lemmatise, setLemmatise] = useState(true);
    const [aiHintsEnabled, setAiHintsEnabled] = useState(true);

    const [error, setError] = useState<string | null>(null);

    // While the server checks the words, disable the button to prevent a second race.
    const [, formAction, isPending] = useActionState(async (_prevState: unknown, formData: FormData) => {
        // Read both words and the mode before collecting the dictionary sections.
        const startWord = formData.get('startWord');
        const targetWord = formData.get('targetWord');
        const mode = formData.get('mode');

        // Check the form here. The server looks up both words in the dictionary.
        if (typeof startWord !== 'string' || typeof targetWord !== 'string' || !isGameMode(mode)) {
            const invalidFormError = 'The submitted game settings are invalid.';
            setError(invalidFormError);
            return { error: invalidFormError };
        }

        // Use the current checkbox values even when the options popover is closed.
        const gameData: GameSettings = {
            startWord,
            targetWord,
            mode,
            lemmatise,
            aiHintsEnabled,
            exclusiveEntryLexicalFields: selectedSections(selectedLexicalFields, SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS),
            exclusiveSenseLexicalFields: selectedSections(selectedLexicalFields, SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS),
            sharedLexicalFields: selectedSections(selectedLexicalFields, SELECTABLE_SHARED_LEXICAL_KEYS),
        };

        // On success the server opens the race. Otherwise show its message here.
        const result = await startGameAction(gameData);
        if (result?.error) {
            setError(result.error);
        }
        return result;
    }, null);

    // Each section appears once, including sections shared by entries and meanings.
    const lexicalFieldsControl = (
        <div className="grid gap-4" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' }}>
            {SELECTABLE_LEXICAL_KEYS.map((field) => {
                const { label, desc } = LEXICAL_KEY_DISPLAYS[field];

                return (
                    <label
                        key={field}
                        htmlFor={field}
                        className="flex flex-row items-start space-x-3 cursor-pointer hover:bg-muted/50 p-2 -m-2 rounded-lg transition-colors"
                    >
                        <Checkbox
                            id={field}
                            className="mt-1"
                            checked={selectedLexicalFields.has(field)}
                            onCheckedChange={(checked) => {
                                setSelectedLexicalFields((currentFields) => {
                                    const nextFields = new Set(currentFields);
                                    if (checked) {
                                        nextFields.add(field);
                                    } else {
                                        nextFields.delete(field);
                                    }
                                    return nextFields;
                                });
                            }}
                        />
                        <div className="space-y-1 leading-none">
                            <span className="font-semibold text-sm">{label}</span>
                            <p className="text-xs text-muted-foreground max-w-[160px]">{desc}</p>
                        </div>
                    </label>
                );
            })}
        </div>
    );

    // Toggle the complete field set without changing endpoints or other game options.
    const selectAllButton = (
        <Button
            type="button"
            size="sm"
            className="self-start text-xs text-muted-foreground"
            onClick={() => {
                const selectAll = selectedLexicalFields.size < SELECTABLE_LEXICAL_KEYS.length;
                setSelectedLexicalFields(
                    new Set<SelectableLexicalKey>(selectAll ? SELECTABLE_LEXICAL_KEYS : [])
                );
            }}
        >
            {selectedLexicalFields.size === SELECTABLE_LEXICAL_KEYS.length
                ? 'Deselect All'
                : 'Select All'}
        </Button>
    );

    return (
        <form
            className="flex flex-col gap-6"
            action={formAction}
            onChange={() => {
                setError(null);
            }}
        >
            {error && (
                <span className="bg-destructive/15 text-destructive text-sm font-medium p-2 rounded-lg border border-destructive/20">
                    {error}
                </span>
            )}
            <div className="flex flex-col gap-1.5">
                <label
                    htmlFor="start-word"
                    className="text-xs font-bold uppercase tracking-wider text-muted-foreground"
                >
                    Start Word
                </label>
                <Input
                    id="start-word"
                    name="startWord"
                    placeholder="e.g. apple"
                    required
                    className="h-10 text-base border-2"
                />
            </div>
            <div className="flex flex-col gap-1.5">
                <label
                    htmlFor="target-word"
                    className="text-xs font-bold uppercase tracking-wider text-muted-foreground"
                >
                    Target Word
                </label>
                <Input
                    id="target-word"
                    name="targetWord"
                    placeholder="e.g. banana"
                    required
                    className="h-10 text-base border-2"
                />
            </div>

            <div className="flex flex-col gap-3">
                <span className="text-xs font-bold uppercase tracking-wider text-muted-foreground">Game Mode</span>
                <RadioGroup defaultValue="normal" name="mode" className="flex gap-4">
                    {Object.entries(GAME_MODES).map(([mode, { label, description }]) => (
                        <div
                            key={mode}
                            className="relative flex items-center space-x-2 border-2 rounded-lg p-3 flex-1 has-data-[state=checked]:border-primary transition-colors hover:bg-muted/30"
                        >
                            <RadioGroupItem value={mode} id={`mode-${mode}`} />
                            <Label htmlFor={`mode-${mode}`} className="absolute inset-0 cursor-pointer" />
                            <div className="flex flex-col gap-1">
                                <Label
                                    htmlFor={`mode-${mode}`}
                                    className="font-bold uppercase tracking-tight cursor-pointer"
                                >
                                    {label}
                                </Label>
                                <span className="text-xs text-muted-foreground">{description}</span>
                            </div>
                        </div>
                    ))}
                </RadioGroup>

                <Popover>
                    <PopoverTrigger asChild>
                        <Button variant="secondary" className="w-full justify-between" type="button">
                            Modifiers & Extra Options
                        </Button>
                    </PopoverTrigger>

                    <PopoverContent className="w-[min(72rem,calc(100vw-2rem))] p-4 flex flex-col gap-5" align="start">
                        <div className="flex flex-col gap-3 pb-2 border-b">
                            <span className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
                                Rules
                            </span>
                            <div className="grid gap-3 md:grid-cols-3">
                                <label
                                    htmlFor="lemmatisation-checkbox"
                                    className="flex flex-row items-start space-x-3 cursor-pointer hover:bg-muted/50 p-2 -m-2 rounded-lg transition-colors"
                                >
                                    <Checkbox
                                        id="lemmatisation-checkbox"
                                        className="mt-1"
                                        checked={lemmatise}
                                        onCheckedChange={(checked) => setLemmatise(!!checked)}
                                    />
                                    <div className="space-y-1 leading-none">
                                        <span className="font-semibold text-sm">Lemmatisation</span>
                                        <p className="text-xs text-muted-foreground max-w-[220px]">
                                            Clicking a word matches its base dictionary form (e.g. &quot;running&quot;
                                            matches &quot;run&quot;).
                                        </p>
                                    </div>
                                </label>
                                <label
                                    htmlFor="ai-hints-checkbox"
                                    className="flex flex-row items-start space-x-3 cursor-pointer hover:bg-muted/50 p-2 -m-2 rounded-lg transition-colors"
                                >
                                    <Checkbox
                                        id="ai-hints-checkbox"
                                        className="mt-1"
                                        checked={aiHintsEnabled}
                                        onCheckedChange={(checked) => setAiHintsEnabled(!!checked)}
                                    />
                                    <div className="space-y-1 leading-none">
                                        <span className="font-semibold text-sm">Route Hints</span>
                                        <p className="text-xs text-muted-foreground max-w-[220px]">
                                            Show a route-distance hint after each move.
                                        </p>
                                    </div>
                                </label>
                            </div>
                        </div>

                        <div className="flex flex-col gap-3">
                            <span className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
                                Lexical Fields
                            </span>
                            {lexicalFieldsControl}
                        </div>

                        {selectAllButton}
                    </PopoverContent>
                </Popover>
            </div>

            <Button
                type="submit"
                className="w-full mt-2 h-10 text-base font-bold border-2 shadow-[4px_4px_0px_0px_var(--shadow-color)] hover:translate-x-[2px] hover:translate-y-[2px] hover:shadow-none transition-all"
                size="lg"
                disabled={isPending}
            >
                Start Game {isPending && <span className="ml-2 animate-pulse">...</span>}
            </Button>
        </form>
    );
}
