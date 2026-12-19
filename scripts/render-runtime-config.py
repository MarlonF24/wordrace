"""Render one application's GitHub runtime settings as a Compose override.

RUNTIME_ENV_JSON contains a JSON object with environment variable names as keys.
String, numeric, and boolean values become environment strings. Missing or empty
input produces an empty override, restoring the base Compose configuration.
Only service environment values are generated; deployment credentials and build
settings remain separate from this application configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

RUNTIME_CONFIG_DIRECTORY = Path(".runtime")
ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def render_runtime_config(service: str, raw_settings: str) -> Path:
    """Validate settings, write a service-specific override, and return its path.

    Args:
        service: Compose service selected by the deployment workflow.
        raw_settings: JSON object supplied by a GitHub environment variable.

    Returns:
        Relative path to the generated UTF-8 Compose JSON file.

    Raises:
        ValueError: Input is not an object, a key is not an environment variable
            name, or a value is null, structured, or a nonfinite number.

    Dollar signs are escaped for Compose interpolation. Values are never
    interpreted as shell commands. Every invocation replaces the complete
    service override, so deleting a GitHub key removes its previous override.
    """
    settings = json.loads(raw_settings.strip() or "{}")
    if not isinstance(settings, dict):
        raise ValueError("Runtime settings must be a JSON object.")

    # Normalize JSON scalars while preserving literal strings and dollar signs.
    environment: dict[str, str] = {}
    for name, value in settings.items():
        if ENVIRONMENT_VARIABLE_NAME.fullmatch(name) is None:
            raise ValueError(f"Invalid environment variable name: {name!r}")
        if isinstance(value, str):
            text = value
        elif isinstance(value, (int, float, bool)):
            text = json.dumps(value, allow_nan=False)
        else:
            raise ValueError(
                f"Runtime setting {name!r} must be a string, number, or boolean."
            )
        environment[name] = text.replace("$", "$$")

    # JSON is a Compose-compatible YAML document and avoids shell/dotenv quoting.
    output = RUNTIME_CONFIG_DIRECTORY / f"{service}.compose.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"services": {service: {"environment": environment}}}, indent=2)
        + "\n"
    )
    return output


if __name__ == "__main__":
    # Workflows consume only the resulting path through a GitHub step output.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("nextjs_app", "search_agent_app"))
    arguments = parser.parse_args()
    print(
        render_runtime_config(arguments.service, os.environ.get("RUNTIME_ENV_JSON", ""))
    )
