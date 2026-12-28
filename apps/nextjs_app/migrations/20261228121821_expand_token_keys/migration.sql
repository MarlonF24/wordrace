-- Extract displayed words and lemmas from the explicit RichToken property names.
-- The source is processed LexicalEntry JSON, not the raw dictionary import.
CREATE OR REPLACE FUNCTION dictionary.flatten_lexical_blob_mapped(input_data jsonb, filter_keys text[])
RETURNS jsonb AS $$
DECLARE
    result jsonb := '{"word": {}, "lemma": {}}'::jsonb;
    field_name text;
    token_groups record;
BEGIN
    -- Keep absent fields absent while retaining both word-form roots.
    FOREACH field_name IN ARRAY filter_keys LOOP
        FOR token_groups IN
            SELECT
                token->>'pos' AS pos,
                jsonb_agg(DISTINCT (token->>'word')) AS displayed_words,
                jsonb_agg(DISTINCT (token->>'lemma')) AS lemmas
            FROM jsonb_path_query(
                input_data,
                ('$.**.' || quote_ident(field_name) || '.** ? (exists (@.word) && exists (@.lemma) && exists (@.pos))')::jsonpath
            ) AS token
            WHERE token->>'pos' IS NOT NULL
            GROUP BY token->>'pos'
        LOOP
            IF NOT result->'word' ? field_name THEN
                result := jsonb_set(result, ARRAY['word', field_name], '{}'::jsonb, true);
                result := jsonb_set(result, ARRAY['lemma', field_name], '{}'::jsonb, true);
            END IF;

            -- Preserve the same distinct strings under the same field and contextual POS.
            result := jsonb_set(result, ARRAY['word', field_name, token_groups.pos], token_groups.displayed_words, true);
            result := jsonb_set(result, ARRAY['lemma', field_name, token_groups.pos], token_groups.lemmas, true);
        END LOOP;
    END LOOP;
    RETURN result;
END;
$$ LANGUAGE plpgsql IMMUTABLE;
--> statement-breakpoint
-- In processed LexicalEntry JSON, these three property names belong exclusively
-- to rich tokens. Quoted property names can be replaced without matching text
-- inside JSON strings, where embedded quotes are escaped. Entry-level `word`
-- and `pos` properties already have their full names and remain unchanged.
-- Updating lexical_entries also recomputes the stored generated all_links column
-- with the function above. No tokenization, vocabulary change, or embedding fit
-- is needed. Drizzle applies this conversion and its ledger entry transactionally.
UPDATE dictionary.dictionary
SET lexical_entries = replace(
    replace(
        replace(lexical_entries::text, '"w":', '"word":'),
        '"l":', '"lemma":'
    ),
    '"p":', '"pos":'
)::jsonb;
