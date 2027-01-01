/** Describe saved rules consistently on public records, personal history and route reviews. */
import { LEXICAL_KEY_DISPLAYS } from '@/app/dictionary-sections';
import { Badge } from '@/components/ui/badge';
import { getEnabledKeys, selectedDictionarySections } from '@/lib/enabled-keys';
import { GAME_MODES } from '@/lib/game-modes';
import { WINK_POS_LABELS, WINK_POS_TAGS } from '@/lib/part-of-speech';
import type { ChallengeDefinition } from '@/lib/db/data/schema';

/** Show saved mode, word forms and enabled sections beside a game or public record.
 * Expand the list of parts of speech to see which words players can click.
 * A word's use in a sentence determines whether the rule allows that click.
 *
 * @param props.rules - Saved rules. Include aiHintsEnabled for a particular game;
 * shared public challenges omit it because games can choose different hint visibility.
 * @returns Mode and word-form badges, an optional hint badge, section badges and a list of allowed parts of speech.
 */
export function RulesSummary({ rules }: { rules: ChallengeDefinition & { aiHintsEnabled?: boolean } }) {
    // These are the same section groups combined for search and dictionary filtering.
    const fields = selectedDictionarySections(rules);
    const allowedPartsOfSpeech = getEnabledKeys(rules.availablePos);
    return (
        <div className="max-w-sm space-y-3 text-sm">
            <div className="flex flex-wrap gap-2">
                <Badge variant="secondary">{GAME_MODES[rules.mode].label}</Badge>
                <Badge variant="outline">{rules.lemmatise ? 'Lemmas' : 'Displayed words'}</Badge>
                {rules.aiHintsEnabled !== undefined && (
                    <Badge variant="outline">Route hints {rules.aiHintsEnabled ? 'on' : 'off'}</Badge>
                )}
            </div>
            <div>
                <p className="mb-1 text-xs font-bold text-muted-foreground">Dictionary sections</p>
                <ul className="flex flex-wrap gap-1.5" aria-label="Enabled dictionary sections">
                    {fields.map((field) => (
                        <li key={field}>
                            <Badge variant="outline">{LEXICAL_KEY_DISPLAYS[field].label}</Badge>
                        </li>
                    ))}
                </ul>
            </div>
            <details className="text-xs">
                <summary className="w-fit cursor-pointer font-medium text-muted-foreground">
                    Allowed parts of speech ·{' '}
                    {allowedPartsOfSpeech.length === WINK_POS_TAGS.length
                        ? 'All types'
                        : `${allowedPartsOfSpeech.length} of ${WINK_POS_TAGS.length}`}
                </summary>
                <p className="mt-2 leading-relaxed text-muted-foreground">
                    {allowedPartsOfSpeech.map((tag) => WINK_POS_LABELS[tag]).join(', ')}.
                </p>
            </details>
        </div>
    );
}
