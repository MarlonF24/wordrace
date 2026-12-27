"""Configure the search_agent logger with INFO-level console logging.

Importing this module installs logging's basic configuration if none already
exists, then exposes the named logger used by API and graph-search modules.
"""

from __future__ import annotations

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("search_agent")
"""Logger for messages emitted by this module."""
