import { LEXICAL_KEY_DISPLAYS } from '@/app/dictionary-sections';
import { Card, CardContent } from '@/components/ui/card';
import { TabsContent } from '@/components/ui/tabs';
import { type WordRecord, SELECTABLE_ENTRY_LEXICAL_KEYS } from '@/lib/db/dictionary/types';
import { LexicalFieldDisplay } from './lexical-field-display';
import { meaningRows, sectionTexts } from './meaning-rows';
import { SectionTabs } from './section-tabs';
import { SensesDisplay } from './senses';

/**
 * Show the current word and the dictionary sections available for this race.
 * Synonyms for a whole entry get their own panel. Synonyms for a single
 * meaning stay beside its number so players can tell which use they describe.
 *
 * @param props - The current word and its entry on one side of the race.
 * @param props.word - Spelling from the player's history. It can keep its
 * original capital letters even though `record.word` is lowercase.
 * @param props.record - Entry returned by `getWordRecordForGame` after it
 * removes the dictionary sections the player left unchecked.
 * @param props.side - History to extend when a move succeeds.
 * @returns The word heading and a scrollable panel. If no meaning has text,
 * the first entry section with text opens instead.
 */
export function WordRecordDisplay({ word, record, side }: {
    word: string;
    record: WordRecord;
    side: 'start' | 'target';
}) {
    // When definitions are hidden, the numbered meanings may still contain
    // examples and related words. Keep their original positions.
    const meanings = record.lexicalEntries.map(entry => ({
        pos: entry.pos,
        rows: meaningRows(entry.senses),
    }));
    const hasMeanings = meanings.some(entry => entry.rows.some(row => row.kind === 'meaning'));
    const hasDefinitions = meanings.some(entry => entry.rows.some(row => row.kind === 'meaning' && row.glosses));
    const meaningSection = {
        value: 'definitions',
        label: hasDefinitions ? LEXICAL_KEY_DISPLAYS.glosses.label : 'Meanings',
        content: <SensesDisplay entries={meanings} side={side} />,
    };

    // Offer a separate section only when some entry has text to display there.
    const entrySections = [];
    for (const key of SELECTABLE_ENTRY_LEXICAL_KEYS) {
        const entries = record.lexicalEntries.flatMap(entry => {
            const texts = sectionTexts(key, entry[key]);
            return texts.length ? [{ pos: entry.pos, texts }] : [];
        });
        if (entries.length) {
            entrySections.push({
                value: key,
                label: LEXICAL_KEY_DISPLAYS[key].label,
                content: <LexicalFieldDisplay entries={entries} side={side} />,
            });
        }
    }

    // Prefer the numbered meanings. If they have no text, open the first
    // entry section with text and keep the numbering available in Meanings.
    const initialSection = hasMeanings ? meaningSection : entrySections[0] ?? meaningSection;
    const sections = [meaningSection, ...entrySections];

    return (
        <main className="race-entry flex h-full w-full flex-col items-center gap-2 p-3 md:gap-4 md:p-4">
            <div className="word-heading flex w-full items-center justify-center gap-2 md:flex-col md:gap-1">
                <h2 className="shrink-0 text-[10px] font-bold uppercase tracking-widest">Current word</h2>
                <h1 className="min-w-0 max-w-full truncate text-xl font-black uppercase tracking-tight md:text-3xl lg:text-4xl" title={word}>{word}</h1>
            </div>

            <SectionTabs sections={sections.map(({ value, label }) => ({ value, label }))} initialSection={initialSection.value}>
                {sections.map(({ value, content }) => (
                    <TabsContent key={value} value={value} className="min-h-0 flex-1 data-[state=inactive]:hidden">
                        <Card className="h-full overflow-hidden p-2 shadow-[4px_4px_0_var(--shadow-color)]">
                            <CardContent className="flex-1 overflow-y-auto p-2 wrap-anywhere md:p-4">
                                {content}
                            </CardContent>
                        </Card>
                    </TabsContent>
                ))}
            </SectionTabs>
        </main>
    );
}
