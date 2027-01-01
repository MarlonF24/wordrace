"""Check which settings reach each container and when deployments apply migrations."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import runtime_config

REPOSITORY = Path(__file__).resolve().parents[2]


class RuntimeConfigurationTests(unittest.TestCase):
    """Cover value preservation, deletion, input rejection, and persistent overrides."""

    def test_scalars_and_literal_text_are_preserved(self) -> None:
        """Configuration values cannot become shell commands or Compose references."""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runtime_config, "RUNTIME_CONFIG_DIRECTORY", Path(directory)),
        ):
            output, _ = runtime_config.render_runtime_config(
                "search_agent_app",
                json.dumps(
                    {
                        "SEARCH_ALGORITHM": "uniform_cost",
                        "NEW_SETTING": 17,
                        "ENABLED": False,
                        "TEXT": (
                            "${HOME} $VALUE $(touch injected) `id` 'quotes'\nnext line"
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

    def test_only_learned_search_mounts_the_pinned_release(self) -> None:
        """Switching back to uniform cost must also remove the model mount."""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runtime_config, "RUNTIME_CONFIG_DIRECTORY", Path(directory)),
        ):
            service = "search_agent_app"
            learned = '{"SEARCH_ALGORITHM":"learned"}'
            revision = "a" * 40

            # A mutable tag could load different weights after a later deployment.
            with self.assertRaisesRegex(ValueError, "SEARCH_MODEL_REVISION"):
                runtime_config.render_runtime_config(
                    service, learned, model_revision="main"
                )

            # The manifest and the tables it refers to must share one read-only directory.
            output, model_dir = runtime_config.render_runtime_config(
                service, learned, model_revision=revision
            )
            settings = json.loads(output.read_text())["services"][service]
            self.assertEqual(model_dir, Path(directory) / "models" / revision)
            (mount,) = settings["volumes"]
            self.assertEqual(mount["source"], str(model_dir / "serving"))
            self.assertEqual(mount["target"], "/model")
            self.assertTrue(mount["read_only"])
            self.assertEqual(
                settings["environment"]["SEARCH_MODEL_PATH"], "/model/serving.json"
            )

            # A configured candidate must have no effect on a uniform-cost deployment.
            runtime_config.render_runtime_config(
                service, '{"SEARCH_ALGORITHM":"uniform_cost"}', model_revision=revision
            )
            settings = json.loads(output.read_text())["services"][service]
            self.assertNotIn("volumes", settings)
            self.assertNotIn("SEARCH_MODEL_PATH", settings["environment"])

    def test_web_and_worker_receive_identical_runtime_settings(self) -> None:
        """The worker must certify the same dictionary and use the same database as the app."""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runtime_config, "RUNTIME_CONFIG_DIRECTORY", Path(directory)),
        ):
            output, _ = runtime_config.render_runtime_config(
                "nextjs_app", '{"DICTIONARY_GRAPH_ID": "snapshot"}'
            )
            services = json.loads(output.read_text())["services"]
            self.assertEqual(services["nextjs_app"], services["game_history_worker"])

    def test_invalid_input_is_rejected_without_overwriting_a_valid_file(self) -> None:
        """Keep the previous Compose file when a setting is invalid."""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runtime_config, "RUNTIME_CONFIG_DIRECTORY", Path(directory)),
        ):
            output, _ = runtime_config.render_runtime_config(
                "nextjs_app", '{"KEEP": "value"}'
            )
            original = output.read_text()

            # Only the web deployment configures the worker. A standalone worker
            # override would leave two files competing to set its environment.
            with self.assertRaises(ValueError):
                runtime_config.render_runtime_config("game_history_worker", "{}")
            self.assertEqual(list(Path(directory).iterdir()), [output])

            # A bad update must leave the working settings available for the next run.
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
            # Stand in for a server where both workflows have already saved settings.
            root = Path(directory)
            (root / ".env.production").write_text("DB_NAME=wordrace\n")
            (root / ".runtime").mkdir()
            for service in ("nextjs_app", "search_agent_app"):
                (root / ".runtime" / f"{service}.compose.json").write_text("{}")

            # Record what the shell script asks Docker to run, without starting containers.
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

            # Either workflow needs both files so shared services see a consistent configuration.
            calls = (root / "calls").read_text().splitlines()
            for call in calls:
                if call.startswith("compose "):
                    self.assertIn("--file .runtime/nextjs_app.compose.json", call)
                    self.assertIn("--file .runtime/search_agent_app.compose.json", call)
            self.assertTrue(any("--no-deps nextjs_app" in call for call in calls))
            self.assertTrue(any("--no-deps search_agent_app" in call for call in calls))

            # Only the web release uploads and applies the monitoring configuration.
            self.assertEqual(
                sum(call.endswith("prometheus grafana") for call in calls), 1
            )

            self.assertTrue(any("stop game_history_worker" in call for call in calls))
            self.assertTrue(
                any("--no-deps game_history_worker" in call for call in calls)
            )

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
