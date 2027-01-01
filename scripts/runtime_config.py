"""Write the settings that Docker Compose should apply to one WordRace application.

Pass nextjs_app or search_agent_app and set RUNTIME_ENV_JSON to a JSON
object. The command replaces that service's file in .runtime and prints
its path for GitHub Actions. Learned search also reports the directory
where the workflow should download the model. Empty input clears previous
overrides. The deployment script applies the file when it recreates the
application. Web settings also apply to its game history worker.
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
# The web server and its worker must use the same database, dictionary
# version and search service. Each workflow writes one file for its group.
SERVICES_BY_APPLICATION = {
    "nextjs_app": ("nextjs_app", "game_history_worker"),
    "search_agent_app": ("search_agent_app",),
}
ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _parse_settings(raw_settings: str) -> dict[str, object]:
    """Read the settings supplied by the deployment workflow.

    Args:
        raw_settings: Contents of RUNTIME_ENV_JSON. Blank input clears prior settings.

    Returns:
        The decoded object. The caller still needs to check individual names and values.

    Raises:
        ValueError: The input is invalid JSON or describes something other than an object."""
    settings = json.loads(raw_settings.strip() or "{}")
    if isinstance(settings, dict):
        return settings
    raise ValueError("Runtime settings must be a JSON object.")


def _environment_text(name: str, value: object) -> str:
    """Convert a setting to the text the application reads from its environment.

    Args:
        name: Variable name to include if validation fails.
        value: String, boolean or finite number from the workflow.

    Returns:
        Strings unchanged and other values in JSON spelling, such as "false".

    Raises:
        ValueError: The value is null, a collection or a nonfinite number."""
    if isinstance(value, str):
        return value

    # JSON spells booleans true and false. Reject numbers such as NaN.
    if isinstance(value, (int, float, bool)):
        return json.dumps(value, allow_nan=False)
    raise ValueError(f"Runtime setting {name!r} must be a string, number, or boolean.")


def render_runtime_config(
    service: str, raw_settings: str, *, model_revision: str = ""
) -> tuple[Path, Path | None]:
    """Replace one application's environment override, including its game history worker.

    The file contains only the settings from this call. Omitting a key removes
    its previous override. Blank input writes an empty environment mapping.
    The caller must pass the file to Compose to apply the settings.

    Args:
        service: Name of the application being deployed, nextjs_app or search_agent_app.
            The web deployment also sets the environment of game_history_worker.
        raw_settings: JSON object mapping environment variable names to
            strings, finite numbers or booleans. Names must match
            `[A-Za-z_][A-Za-z0-9_]*`. Values become strings and each dollar
            sign is doubled so Compose treats it literally. The function
            does not run values as shell commands.
        model_revision: Full Hugging Face commit ID for learned search. Compose
            mounts that release read-only. Other algorithms ignore this value.

    Returns:
        The Compose file and, for learned search, the directory where the
        workflow must download the release. Both paths are relative to the
        repository root.

    Raises:
        ValueError: Unknown application, invalid JSON, object shape, variable name or value.
            Validation finishes before the function opens the output file.
        OSError: Directory creation or writing failed. A failed write can
            leave an incomplete file.
    """
    # Only a supported application name may become part of the output path.
    if service not in SERVICES_BY_APPLICATION:
        raise ValueError(f"Unknown WordRace application: {service!r}")

    # Validate all names and values before opening the file so a bad setting
    # leaves the previous override intact.
    environment: dict[str, str] = {}
    for name, value in _parse_settings(raw_settings).items():
        if ENVIRONMENT_VARIABLE_NAME.fullmatch(name) is None:
            raise ValueError(f"Invalid environment variable name: {name!r}")

        # A literal $HOME must reach the application even if Compose knows HOME.
        environment[name] = _environment_text(name, value).replace("$", "$$")

    # Compose reads this file as plain text. JSON preserves any quotes and
    # newlines in the values without passing them through a shell.
    services: dict[str, dict[str, object]] = {
        name: {"environment": environment} for name in SERVICES_BY_APPLICATION[service]
    }

    # Keep weights outside the image. A deployment can prepare a new revision
    # while the running container continues to read the previous directory.
    model_directory = None
    if (
        service == "search_agent_app"
        and environment.get("SEARCH_ALGORITHM") == "learned"
    ):
        if not re.fullmatch(r"[0-9a-f]{40}", model_revision):
            raise ValueError(
                "Learned search requires a full SEARCH_MODEL_REVISION commit ID."
            )
        if "SEARCH_MODEL_PATH" in environment:
            raise ValueError(
                "Remove SEARCH_MODEL_PATH. Deployment mounts the selected model automatically."
            )
        environment["SEARCH_MODEL_PATH"] = "/model/serving.json"
        model_directory = RUNTIME_CONFIG_DIRECTORY / "models" / model_revision
        services[service]["volumes"] = [
            {
                "type": "bind",
                "source": str(model_directory / "serving"),
                "target": "/model",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
        ]

    output = RUNTIME_CONFIG_DIRECTORY / f"{service}.compose.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"services": services}, indent=2) + "\n")
    return output, model_directory


if __name__ == "__main__":
    # Restrict the service name before using it as part of the output path.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=SERVICES_BY_APPLICATION)
    arguments = parser.parse_args()

    # Both workflows copy the Compose file. Only a learned deployment needs
    # to download a release into the directory that Compose will mount.
    config, model_directory = render_runtime_config(
        arguments.service,
        os.environ.get("RUNTIME_ENV_JSON", ""),
        model_revision=os.environ.get("SEARCH_MODEL_REVISION", ""),
    )
    print(f"path={config}")
    if model_directory:
        print(f"model_dir={model_directory}")
