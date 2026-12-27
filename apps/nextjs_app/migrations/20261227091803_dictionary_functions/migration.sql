CREATE SCHEMA "dictionary";
--> statement-breakpoint
-- Build all_links from displayed tokens: word form (w/l) -> field -> POS -> words.
-- Read only the supplied JSON; target words are not checked against dictionary rows.
--
-- input_data: processed LexicalEntry array from dictionary.lexical_entries.
-- filter_keys: section names to inspect, such as glosses, synonyms, or examples.
-- Returns distinct strings grouped as form -> section -> contextual POS -> array.
-- "w" reads RichToken.w (display spelling); "l" reads RichToken.l (base form).
-- For a definition token {"w":"eats","l":"eat","p":"VERB"}, the corresponding
-- arrays include w.glosses.VERB = ["eats"] and l.glosses.VERB = ["eat"].
-- Empty sections are omitted, but both form objects always exist. Array order
-- is not a consumer contract. The function reads no vocabulary or target tables.
CREATE OR REPLACE FUNCTION dictionary.flatten_lexical_blob_mapped(input_data jsonb, filter_keys text[])
RETURNS jsonb AS $$
DECLARE
    result jsonb;
    k text;
    pos_vals record;
BEGIN
    -- Keep displayed and base-form links separate even if no selected token exists.
    result := '{"w": {}, "l": {}}'::jsonb;
    
    -- Visit the selected sections at any entry/meaning depth, grouping tokens by POS.
    FOREACH k IN ARRAY filter_keys LOOP
        FOR pos_vals IN
            SELECT
                val->>'p' AS pos,
                jsonb_agg(DISTINCT (val->>'w')) AS w_vals,
                jsonb_agg(DISTINCT (val->>'l')) AS l_vals
            FROM jsonb_path_query(
                input_data,
                ('$.**.' || quote_ident(k) || '.** ? (exists (@.w) && exists (@.l) && exists (@.p))')::jsonpath
            ) AS val
            WHERE val->>'p' IS NOT NULL
            GROUP BY val->>'p'
        LOOP
            -- Create a section only after finding tokens, so absent sections stay absent.
            IF NOT result->'w' ? k THEN
                result := jsonb_set(result, ARRAY['w', k], '{}'::jsonb, true);
                result := jsonb_set(result, ARRAY['l', k], '{}'::jsonb, true);
            END IF;

            -- Store each deduplicated form array under the same section and token POS.
            result := jsonb_set(result, ARRAY['w', k, pos_vals.pos], pos_vals.w_vals, true);
            result := jsonb_set(result, ARRAY['l', k, pos_vals.pos], pos_vals.l_vals, true);
        END LOOP;
    END LOOP;

    RETURN result;
END;
$$ LANGUAGE plpgsql IMMUTABLE;
