"""Encode game rules as numerical model inputs.

Model flags follow dictionary-field and POS enum order. Shared adjacency label
encoding and filtering are defined in search.adjacency.
"""

from __future__ import annotations

import numpy as np

from search_agent.db import SelectableLexicalKey, WinkPosTag
from search_agent.search.contracts import EdgeConstraints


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
