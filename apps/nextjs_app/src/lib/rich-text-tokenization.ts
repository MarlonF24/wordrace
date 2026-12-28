import winkNLP from 'wink-nlp';
import model from 'wink-eng-lite-web-model';

import { type RichText } from './db/dictionary';
import { isWinkPosTag } from './part-of-speech';


const nlp = winkNLP(model);
const { its } = nlp;

/* (https://winkjs.org/wink-nlp/part-of-speech.html) 

POS tag	Description	Example

ADJ	Adjective: Red, unique, rare, huge, happy	That building is huge/ADJ!

ADP	Adposition: There are prepositions and postpositions lik in, of, to etc.	The dog jumped over/ADP the wall.

ADV	Adverb: Very, happyli, briefly, soon	The roads are very/ADV steep.

AUX	Auxiliary: Do, did, is, am, are, should, must, will	I must/AUX get some sleep.

CCONJ	Coordinating conjuction: And, or, but	I like tea and/CCONJ coffee.
DET	Determiner: Words like an article, possessive, demonstrative, or quantifier. For example, my, that, few, etc.	This/DET laptop is mine.

INTJ	Interjection: Alas, oh, wow	Wow/INTJ, what a beautiful day!

NOUN	Noun: Man, dog, table, chair	The woman/NOUN in the picture/NOUN is my mother/NOUN.

NUM	Numeral: A word or number like one, five, 3.14, 100, etc.	All visitors must pay $20/NUM.

PART	Particle: 's, not, n't	I am not/PART feeling well.

PRON	Pronoun: You, I he, she, myself, what, who, something, nobody, mine	I/PRON like coffee. What/PRON about you/PRON?

PROPN	Proper noun: Words that refer to a specific person, place or thing like John Smith, London, UN, etc.	Mary/PROPN lives in Chicago/PROPN.

PUNCT	Punctuation marks: like ‘Period: .’, ‘Comma: ,’, ‘Parentheses: ()’	Hello,/PUNCT world!/PUNCT

SCONJ	Subordinating conjuction: That, if, while	Since/SCONJ he lost his money he couldn't go on the camping trip.

SYM	Symbol: Currency symbols($), Mathematical operators(+,=), emojis and emoticons( :), 😝), etc.	Hello :)/SYM

VERB	Verb: Run, sing, develop	I run/VERB 3 miles every morning.

X	Other: Words that cannot be assigned any POS tag	He is my मित्र/X

SPACE	Space: New line (\n), tab (\t), return (\r) or any combination of these characters is tagged as SPACE. This tag is not based on Universal POS tags.	Hello     /SPACE world!
*/

/**
 * Split source text into literal strings and word tokens for the game display.
 *
 * Whitespace and punctuation remain strings so rendering preserves prose
 * layout. Other tokens carry their displayed word, base form (lemma), and part
 * of speech assigned by Wink NLP. For example, "eats" can carry the lemma "eat".
 * Game rules determine which tokens can be clicked; this function does not
 * check dictionary availability or combine words into selectable phrases.
 *
 * @param text - Source text from a dictionary field or game endpoint.
 * @returns Display strings and word tokens in source order.
 * @throws Error if Wink NLP returns an unrecognized part-of-speech tag.
 */
export function tokenizeToRichText(text: string): RichText {
    // Analyze each token in its surrounding text so POS and lemma remain context-dependent.
    const doc = nlp.readDoc(text);
    const tokens = doc.tokens();
    const result: RichText = [];

    for (let tokenIndex = 0; tokenIndex < tokens.length(); tokenIndex++) {
        const token = tokens.itemAt(tokenIndex);
        // Preserve spacing before the token as literal display text.
        const precedingSpaces = token.out(its.precedingSpaces);
        if (precedingSpaces) {
            result.push(precedingSpaces);
        }
        
        // Validate the tag before storing it in a RichToken or using it in a game mask.
        const pos = token.out(its.pos);
        if (!isWinkPosTag(pos)) {
            throw new Error(`Unknown wink-nlp POS tag: ${pos}`);
        }

        // Punctuation and whitespace are pushed onto the result as literal strings, everything else becomes a RichToken with its lemma and part-of-speech tag.
        if (pos === 'PUNCT' || pos === 'SPACE') {
            result.push(token.out(its.value));
        } else {
            result.push({
                word: token.out(its.value),
                // @ts-expect-error wink-nlp returns this value at runtime but omits it from its types.
                lemma: token.out(its.lemma),
                pos: pos,
            });
        }
    }

    return result;
}
