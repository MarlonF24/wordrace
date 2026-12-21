"""Encode game rules for model input rows and jointly labeled dictionary links.

Model flags follow the dictionary-field and POS enum order. Stored relation tags
flatten the axes (word form, dictionary field, POS) in NumPy's default row order.
This module owns both conventions so table preparation and lookup agree.
"""

from __future__ import annotations

import numpy as np

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints

# Shape of every joint-label table. Word-form indices are False=raw and True=lemma.
RELATION_TAG_SHAPE = (2, len(SelectableLexicalKey), len(WinkPosTag))


def encode_rule_flags(rules: EdgeConstraints) -> np.ndarray:
    """Encode rules as float32 values in the base feature layout's enum order.

    The first value selects base-form links. Remaining values enable dictionary
    fields and parts of speech. Serving and numerical evaluation use this same row.
    """
    return np.array(
        [
            rules.lemmatized,
            *(
                field in rules.available_lexical_fields
                for field in SelectableLexicalKey
            ),
            *(pos in rules.available_pos for pos in WinkPosTag),
        ],
        dtype=np.float32,
    )


def allowed_tags(rules: EdgeConstraints) -> np.ndarray:
    """Encode joint field/POS conditions without mixing labels from different relations."""
    fields = np.array(
        [field in rules.available_lexical_fields for field in SelectableLexicalKey]
    )
    positions = np.array([pos in rules.available_pos for pos in WinkPosTag])
    # Keep word form as the outer dimension, matching prepare_tagged_edges.
    mask = np.zeros(RELATION_TAG_SHAPE, dtype=bool)
    mask[int(rules.lemmatized)] = fields[:, None] & positions[None, :]
    return mask.ravel()
