'use client';

import { useActionState, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group';
import { ArrowRight, Info, SlidersHorizontal } from 'lucide-react';
import { startGameAction } from './start-game-action';
import { GAME_MODES, type GameMode } from '@/lib/game-modes';
import { makeEnabledKeySet, type EnabledKeySet } from '@/lib/enabled-keys';
import type { GameSettings } from '@/lib/db/data/schema';
import {
    Dialog,
    DialogClose,
    DialogContent,
    DialogDescription,
    DialogHeader,
    DialogTitle,
    DialogTrigger,
} from '@/components/ui/dialog';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Checkbox } from '@/components/ui/checkbox';

import {
    SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS,
    SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS,
    SELECTABLE_SHARED_LEXICAL_KEYS,
    SELECTABLE_LEXICAL_KEYS,
    type SelectableLexicalKey,
} from '@/lib/db/dictionary/types';
import { LEXICAL_KEY_DISPLAYS } from './dictionary-sections';

/** Explain the Collide rules without selecting the mode or submitting the form. */
function CollideInfo() {
    const [open, setOpen] = useState(false);

    // Mouse users can hover. Leave taps and keyboard activation to the popover.
    return (
        <Popover open={open} onOpenChange={setOpen}>
            <PopoverTrigger
                type="button"
                aria-label="Which words does Collide exclude?"
                className="absolute top-1 right-1 grid size-7 place-items-center rounded-full hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring sm:top-1.5 sm:right-1.5"
                onPointerEnter={(event) => {
                    if (event.pointerType === 'mouse') setOpen(true);
                }}
                onPointerLeave={(event) => {
                    if (event.pointerType === 'mouse') setOpen(false);
                }}
            >
                <Info className="size-4" color="var(--primary)" strokeWidth={3.35} aria-hidden="true" />
            </PopoverTrigger>
            <PopoverContent
                side="top"
                align="end"
                collisionPadding={12}
                className="max-w-[calc(100vw-1.5rem)] space-y-2 border-2 border-border text-sm"
                onOpenAutoFocus={(event) => event.preventDefault()}
                onCloseAutoFocus={(event) => event.preventDefault()}
            >
                <p className="font-bold">Which words can I use?</p>
                <p>
                    Collide skips common words like “the”, “and”, “to” and “it”. You can’t start with them or click them
                    to join the two paths.
                </p>
                <p>It depends on how a word is used. You can click “can” in “a can of soup” but not in “I can swim”.</p>
            </PopoverContent>
        </Popover>
    );
}

/**
 * Copy the selected sections that belong in this group. For example,
 * a definition describes one meaning and a category applies to the whole entry.
 *
 * @param selected - All sections the player checked in Game options.
 * @param choices - Sections that can appear in this group of game settings.
 * @returns Each selected key in this group mapped to true. Unchecked keys are absent.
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
 * The options live in React state so closing the dialog keeps the choices.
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

        // Use the current checkbox values even when the options dialog is closed.
        const gameData: GameSettings = {
            startWord,
            targetWord,
            mode,
            lemmatise,
            aiHintsEnabled,
            exclusiveEntryLexicalFields: selectedSections(
                selectedLexicalFields,
                SELECTABLE_EXCLUSIVE_ENTRY_LEXICAL_KEYS
            ),
            exclusiveSenseLexicalFields: selectedSections(
                selectedLexicalFields,
                SELECTABLE_EXCLUSIVE_SENSE_LEXICAL_KEYS
            ),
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
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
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
                            className="mt-1 border-border"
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
                            <p className="text-xs text-muted-foreground">{desc}</p>
                        </div>
                    </label>
                );
            })}
        </div>
    );

    // Select all dictionary sections at once, or clear them if all are already selected.
    const selectAllButton = (
        <Button
            type="button"
            size="sm"
            className="border-border text-xs"
            onClick={() => {
                const selectAll = selectedLexicalFields.size < SELECTABLE_LEXICAL_KEYS.length;
                setSelectedLexicalFields(new Set<SelectableLexicalKey>(selectAll ? SELECTABLE_LEXICAL_KEYS : []));
            }}
        >
            {selectedLexicalFields.size === SELECTABLE_LEXICAL_KEYS.length ? 'Deselect All' : 'Select All'}
        </Button>
    );

    return (
        <form
            aria-label="New game"
            className="flex flex-col gap-4 sm:gap-5"
            action={formAction}
            onChange={() => {
                setError(null);
            }}
        >
            {error && (
                <span
                    role="alert"
                    className="wrap-anywhere bg-destructive/15 text-destructive text-sm font-medium p-2 rounded-lg border border-destructive/20"
                >
                    {error}
                </span>
            )}
            <div className="race-words grid grid-cols-2 gap-3 md:grid-cols-1 md:gap-4">
                <div className="flex min-w-0 flex-col gap-1.5">
                    <label
                        htmlFor="start-word"
                        className="text-xs font-bold uppercase tracking-wider text-muted-foreground"
                    >
                        Start Word
                    </label>
                    <Input
                        id="start-word"
                        name="startWord"
                        placeholder="e.g. vampire"
                        required
                        className="h-11 placeholder:text-muted-foreground/70 md:text-base"
                    />
                </div>
                <div className="flex min-w-0 flex-col gap-1.5">
                    <label
                        htmlFor="target-word"
                        className="text-xs font-bold uppercase tracking-wider text-muted-foreground"
                    >
                        Target Word
                    </label>
                    <Input
                        id="target-word"
                        name="targetWord"
                        placeholder="e.g. baseball"
                        required
                        className="h-11 placeholder:text-muted-foreground/70 md:text-base"
                    />
                </div>
            </div>

            <div className="mode-options flex flex-col gap-2">
                <span id="mode-label" className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
                    Game mode
                </span>
                <RadioGroup
                    aria-labelledby="mode-label"
                    defaultValue="normal"
                    name="mode"
                    className="grid-cols-2 gap-3"
                >
                    {Object.entries(GAME_MODES).map(([mode, { label, description }]) => (
                        <div key={mode} className="relative">
                            <label
                                htmlFor={`mode-${mode}`}
                                className="flex h-full cursor-pointer flex-col gap-1 rounded-lg border-2 border-border p-2.5 hover:bg-muted/50 has-data-[state=checked]:bg-primary/25 sm:p-3"
                            >
                                <span className="flex items-center gap-1.5 font-bold max-[360px]:text-sm">
                                    <RadioGroupItem
                                        value={mode}
                                        id={`mode-${mode}`}
                                        aria-label={label}
                                        aria-describedby={`mode-${mode}-description`}
                                        className="border-border text-card-foreground"
                                    />
                                    {label}
                                </span>
                                <span
                                    id={`mode-${mode}-description`}
                                    className="mode-description text-xs leading-snug text-muted-foreground sm:text-sm"
                                >
                                    {description}
                                </span>
                            </label>
                            {mode === 'collide' && <CollideInfo />}
                        </div>
                    ))}
                </RadioGroup>
            </div>

            <div className="race-actions grid gap-4 sm:gap-5">
                <Dialog>
                    <DialogTrigger asChild>
                        <Button className="h-12 w-full border-border bg-card hover:bg-muted" type="button">
                            <SlidersHorizontal aria-hidden="true" /> Game options
                        </Button>
                    </DialogTrigger>

                    <DialogContent className="max-h-[90dvh] overflow-y-auto border-2 border-border bg-card p-5 text-card-foreground sm:max-w-2xl lg:max-w-3xl">
                        <DialogHeader className="pr-6 text-left">
                            <DialogTitle>Game options</DialogTitle>
                            <DialogDescription>
                                Choose how links work and which parts of each entry to show.
                            </DialogDescription>
                        </DialogHeader>

                        <div className="grid gap-4 border-b border-border pb-4 sm:grid-cols-2">
                            <label
                                htmlFor="lemmatisation-checkbox"
                                className="flex flex-row items-start space-x-3 cursor-pointer hover:bg-muted/50 p-2 -m-2 rounded-lg transition-colors"
                            >
                                <Checkbox
                                    id="lemmatisation-checkbox"
                                    className="mt-1 border-border"
                                    checked={lemmatise}
                                    onCheckedChange={(checked) => setLemmatise(!!checked)}
                                />
                                <div className="space-y-1 leading-none">
                                    <span className="font-semibold text-sm">Use lemmas</span>
                                    <p className="text-xs text-muted-foreground">
                                        Click “running” to open the entry for “run”.
                                    </p>
                                </div>
                            </label>
                            <label
                                htmlFor="ai-hints-checkbox"
                                className="flex flex-row items-start space-x-3 cursor-pointer hover:bg-muted/50 p-2 -m-2 rounded-lg transition-colors"
                            >
                                <Checkbox
                                    id="ai-hints-checkbox"
                                    className="mt-1 border-border"
                                    checked={aiHintsEnabled}
                                    onCheckedChange={(checked) => setAiHintsEnabled(!!checked)}
                                />
                                <div className="space-y-1 leading-none">
                                    <span className="font-semibold text-sm">Route hints</span>
                                    <p className="text-xs text-muted-foreground">Estimate how many moves are left.</p>
                                </div>
                            </label>
                        </div>

                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <h3 className="font-bold">Dictionary sections</h3>
                            {selectAllButton}
                        </div>
                        {lexicalFieldsControl}
                        <DialogClose asChild>
                            <Button type="button" className="h-11 border-border">
                                Done
                            </Button>
                        </DialogClose>
                    </DialogContent>
                </Dialog>

                <Button
                    type="submit"
                    className="h-12 w-full border-border text-base font-extrabold"
                    disabled={isPending}
                >
                    {isPending ? 'Starting…' : 'Start Game'} <ArrowRight aria-hidden="true" />
                </Button>
            </div>
        </form>
    );
}
