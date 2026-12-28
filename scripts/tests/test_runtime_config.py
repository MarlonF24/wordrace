"""Check generic runtime rendering and deployment-file selection without a server."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPOSITORY = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "runtime_config", REPOSITORY / "scripts/render-runtime-config.py"
)
assert spec is not None and spec.loader is not None
runtime_config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime_config)


class RuntimeConfigurationTests(unittest.TestCase):
    """Cover value preservation, deletion, input rejection, and persistent overrides."""

    def test_scalars_and_literal_text_are_preserved(self) -> None:
        """Configuration values cannot become shell commands or Compose references."""
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                runtime_config, "RUNTIME_CONFIG_DIRECTORY", Path(directory)
            ):
                output = runtime_config.render_runtime_config(
                    "search_agent_app",
                    json.dumps(
                        {
                            "SEARCH_ALGORITHM": "learned",
                            "NEW_SETTING": 17,
                            "ENABLED": False,
                            "TEXT": (
                                "${HOME} $VALUE $(touch injected) "
                                "`id` 'quotes'\nnext line"
                            ),
                        }
                    ),
                )
                values = json.loads(output.read_text())["services"]["search_agent_app"][
                    "environment"
                ]
                self.assertEqual(values["NEW_SETTING"], "17")
                self.assertEqual(values["ENABLED"], "false")
                self.assertEqual(
                    values["TEXT"],
                    "$${HOME} $$VALUE $$(touch injected) `id` 'quotes'\nnext line",
                )
                self.assertFalse(Path("injected").exists())

                # Replacing a complete map removes keys that were deleted in GitHub.
                runtime_config.render_runtime_config("search_agent_app", "")
                self.assertEqual(
                    json.loads(output.read_text())["services"]["search_agent_app"][
                        "environment"
                    ],
                    {},
                )

    def test_invalid_input_is_rejected_without_overwriting_a_valid_file(self) -> None:
        """Reject invalid keys/values before replacing a valid configuration."""
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                runtime_config, "RUNTIME_CONFIG_DIRECTORY", Path(directory)
            ):
                output = runtime_config.render_runtime_config(
                    "nextjs_app", '{"KEEP": "value"}'
                )
                original = output.read_text()
                for invalid in (
                    "[]",
                    '{"BAD-KEY": "x"}',
                    '{"X": null}',
                    '{"X": []}',
                    '{"X": {}}',
                    '{"X": NaN}',
                ):
                    with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                        runtime_config.render_runtime_config("nextjs_app", invalid)
                    self.assertEqual(output.read_text(), original)

    def test_deployment_loads_persisted_overrides_for_both_services(self) -> None:
        """Verify Compose arguments using a recording Docker executable."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env.production").write_text("DB_NAME=wordrace\n")
            (root / ".runtime").mkdir()
            for service in ("nextjs_app", "search_agent_app"):
                (root / ".runtime" / f"{service}.compose.json").write_text("{}")
            docker = root / "docker"
            docker.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$DOCKER_RECORD"\n')
            docker.chmod(0o755)
            environment = os.environ | {
                "PATH": f"{root}:{os.environ['PATH']}",
                "DOCKER_RECORD": str(root / "calls"),
            }
            for service in ("nextjs_app", "search_agent_app"):
                subprocess.run(
                    ["bash", str(REPOSITORY / "scripts/deploy-service.sh"), service],
                    cwd=root,
                    env=environment,
                    check=True,
                )
            calls = (root / "calls").read_text().splitlines()
            for call in calls:
                if call.startswith("compose "):
                    self.assertIn("--file .runtime/nextjs_app.compose.json", call)
                    self.assertIn("--file .runtime/search_agent_app.compose.json", call)
            self.assertTrue(any("--no-deps nextjs_app" in call for call in calls))
            self.assertTrue(any("--no-deps search_agent_app" in call for call in calls))

            # A format-changing migration must finish before the new web process starts.
            stop_web = next(
                i for i, call in enumerate(calls) if call.endswith("stop nextjs_app")
            )
            migrate_web = next(
                i
                for i, call in enumerate(calls)
                if call.endswith("--no-deps nextjs_migrate")
            )
            start_web = next(
                i
                for i, call in enumerate(calls)
                if "up -d --wait" in call and call.endswith("--no-deps nextjs_app")
            )
            self.assertLess(stop_web, migrate_web)
            self.assertLess(migrate_web, start_web)


if __name__ == "__main__":
    # Standard-library tests can run on a runner without the application dependencies.
    unittest.main()
