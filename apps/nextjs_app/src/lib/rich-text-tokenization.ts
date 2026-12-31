/**
 * Prepare dictionary text for the buttons in a race.
 *
 * In “She eats fruit.” the player sees “eats”. Wink identifies it as a
 * verb and gives its dictionary form (lemma), “eat”. Store all three
 * values so each game can choose which word to open without analyzing
 * the sentence again.
 */
import winkNLP from 'wink-nlp';
import model from 'wink-eng-lite-web-model';

import { type RichText } from './db/dictionary';
import { isWinkPosTag } from './part-of-speech';

// Reuse the English model across all entries in an import.
const nlp = winkNLP(model);
const { its } = nlp;

// See WINK_POS_TAGS and WINK_POS_LABELS in part-of-speech.ts for the tags
// the game recognizes and the names it shows players.

/**
 * Read the text in order and keep punctuation and spacing as plain strings.
 * For other tokens, keep the spelling, lemma and part of speech that
 * Wink assigns in this sentence. The game checks the destination later.
 *
 * @param text - Dictionary text or a phrase entered on the start form.
 * @returns Plain text and words in the order Wink found them. An empty input gives an empty list.
 * @throws Error if Wink reports a tag outside the list in `part-of-speech.ts`.
 */
export function tokenizeToRichText(text: string): RichText {
    // Analyze the whole sentence so nearby words can affect the result.
    const doc = nlp.readDoc(text);
    const tokens = doc.tokens();
    const result: RichText = [];

    // Emit each token after its leading spaces so buttons keep their place in the sentence.
    for (let tokenIndex = 0; tokenIndex < tokens.length(); tokenIndex++) {
        const token = tokens.itemAt(tokenIndex);
        const precedingSpaces = token.out(its.precedingSpaces);
        if (precedingSpaces) {
            result.push(precedingSpaces);
        }

        // The game and the search graph must recognize the same tags.
        const pos = token.out(its.pos);
        if (!isWinkPosTag(pos)) {
            throw new Error(`Wink returned an unrecognized part of speech: ${pos}`);
        }

        // The page can turn a word into a button. It always shows plain
        // strings as text, so punctuation and spaces cannot become moves.
        if (pos === 'PUNCT' || pos === 'SPACE') {
            result.push(token.out(its.value));
        } else {
            result.push({
                word: token.out(its.value),
                // @ts-expect-error wink-nlp returns this value at runtime but omits it from its types.
                lemma: token.out(its.lemma),
                pos,
            });
        }
    }

    return result;
}
