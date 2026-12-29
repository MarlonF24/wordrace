"""Write the settings that Docker Compose should apply to one WordRace service.

Pass nextjs_app or search_agent_app and set RUNTIME_ENV_JSON to a JSON
object. The command replaces that service's file in .runtime and prints
its path. Empty input clears previous overrides. The deployment script
applies the file when it recreates the service.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

# Importing this module creates no files. The caller's working directory
# determines where a call to `render_runtime_config` writes the override.
RUNTIME_CONFIG_DIRECTORY = Path(".runtime")
ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _parse_settings(raw_settings: str) -> dict[str, object]:
    """Read the entire map. A blank workflow setting clears earlier overrides."""
    settings = json.loads(raw_settings.strip() or "{}")
    if isinstance(settings, dict):
        return settings
    raise ValueError("Runtime settings must be a JSON object.")


def _environment_text(name: str, value: object) -> str:
    """Keep strings as supplied and use JSON spelling for numbers and booleans."""
    if isinstance(value, str):
        return value

    # JSON spells booleans true and false. Reject numbers such as NaN.
    if isinstance(value, (int, float, bool)):
        return json.dumps(value, allow_nan=False)
    raise ValueError(f"Runtime setting {name!r} must be a string, number, or boolean.")


def render_runtime_config(service: str, raw_settings: str) -> Path:
    """Replace one Compose service's environment override with the supplied settings.

    The file contains only the settings from this call. Omitting a key removes
    its previous override. Blank input writes an empty environment mapping.
    The caller must pass the file to Compose to apply the settings.

    Args:
        service: Trusted Compose service name. The function uses it directly
            as a file name prefix. Only the command line checks the service
            against the list of supported applications.
        raw_settings: JSON object mapping environment variable names to
            strings, finite numbers or booleans. Names must match
            `[A-Za-z_][A-Za-z0-9_]*`. Values become strings and each dollar
            sign is doubled so Compose treats it literally. The function
            does not run values as shell commands.

    Returns:
        Path to `.runtime/<service>.compose.json` relative to the current
        working directory.

    Raises:
        ValueError: Invalid JSON, object shape, variable name or value.
            Validation finishes before the function opens the output file.
        OSError: Directory creation or writing failed. A failed write can
            leave an incomplete file.
    """
    # Validate all names and values before opening the file so a bad setting
    # leaves the previous override intact.
    environment: dict[str, str] = {}
    for name, value in _parse_settings(raw_settings).items():
        if ENVIRONMENT_VARIABLE_NAME.fullmatch(name) is None:
            raise ValueError(f"Invalid environment variable name: {name!r}")

        # A literal $HOME must reach the application even if Compose knows HOME.
        environment[name] = _environment_text(name, value).replace("$", "$$")

    # Write a complete Compose document in JSON to avoid shell or dotenv quoting.
    # The file stores values in plain text using Python's default text encoding.
    output = RUNTIME_CONFIG_DIRECTORY / f"{service}.compose.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"services": {service: {"environment": environment}}}, indent=2)
        + "\n"
    )
    return output


if __name__ == "__main__":
    # Restrict the service name before using it as part of the output path.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("nextjs_app", "search_agent_app"))
    arguments = parser.parse_args()

    # The workflow captures the path on standard output as a GitHub step output.
    print(
        render_runtime_config(arguments.service, os.environ.get("RUNTIME_ENV_JSON", ""))
    )
