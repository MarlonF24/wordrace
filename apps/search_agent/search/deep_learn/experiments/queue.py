"""Run named experiments sequentially and summarize validation-only selection.

Each trial runs in a fresh process, writes a configuration and log, and exports
one inference artifact. Failed trials are recorded without hiding the failure
or discarding successful trials. Test evaluation is an explicit separate action.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated, Literal, Self

import polars as pl
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from search_agent.search.deep_learn.artifacts import metrics_json
from search_agent.search.deep_learn.training.config import ExperimentSettings
from search_agent.search.deep_learn.training.runner import run


class Trial(BaseModel, extra="forbid", frozen=True):
    """Name one modeling question and the complete training recipe that tests it.

    Attributes:
        name: Unique identifier used to choose the trial and name its log file.
            Use lowercase letters, digits, underscores, and hyphens. Start with a
            letter or digit. The trial's output path is supplied in `settings`.
        hypothesis: Plain-language explanation of what this run is intended to test.
        settings: Complete `training.config.ExperimentSettings` for fitting the model.
    """

    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    hypothesis: str
    settings: ExperimentSettings


class ExperimentPlan(BaseModel, extra="forbid", frozen=True):
    """Describe a fixed set of training trials and how to compare their results.

    Attributes:
        description: Purpose and comparison rules for the collection of trials.
        output_dir: Directory for suite logs, completion status, the executed
            manifest, and validation leaderboard. Trial outputs have their own paths.
        selection_metric: Name of the validation metric used to sort completed
            trials, smallest first. Default: reachable-distance MAE. This does not
            change the within-trial checkpoint monitor in `training.runner.run`.
        trials: Trials executed in order, with distinct names and output directories.
            Each must use train mode with automatic test evaluation disabled.

    Once execution starts, the saved manifest must continue to describe the same
    plan. A new recipe belongs in a new suite directory, not in an old result table.
    """

    description: str
    output_dir: Path
    selection_metric: str = "val/reachable_cost_mae"
    trials: tuple[Trial, ...]

    @model_validator(mode="after")
    def require_unique_trials(self) -> Self:
        """Reject duplicate outputs and implicit test evaluation during screening."""
        # Require unambiguous trial names so logs and single-trial selections cannot
        # collide.
        if len({trial.name for trial in self.trials}) != len(self.trials):
            raise ValueError("Trial names must be unique.")
        # Protect each run's configuration and checkpoint files with a distinct
        # directory.
        if len({trial.settings.output_dir for trial in self.trials}) != len(
            self.trials
        ):
            raise ValueError("Trial output directories must be unique.")
        # Keep screening decisions independent of held-out test results.
        if any(
            trial.settings.test_after_fit or trial.settings.mode != "train"
            for trial in self.trials
        ):
            raise ValueError("Screening trials must train without test evaluation.")
        return self


class SuiteSettings(BaseSettings):
    """Select a saved experiment plan and the operation to perform on it.

    Attributes:
        manifest: JSON file containing an `ExperimentPlan`, including every trial's
            fully specified settings and paths valid on the execution machine.
        action: "run" executes unfinished trials sequentially. "train-one" fits or
            resumes one named trial. "summarize" rebuilds validation tables.
            "test-selected" explicitly evaluates one named trial's best checkpoint.
        name: Trial identifier required for train-one and test-selected. It does not
            affect run or summarize. Test selection is an explicit caller decision.
            The command does not automatically select a winner.
    """

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    manifest: Path
    action: Literal["run", "train-one", "summarize", "test-selected"] = "run"
    name: str | None = None


def summarize(plan: ExperimentPlan) -> list[dict[str, object]]:
    """Read completed validation reports and write a sorted comparison table.

    Args:
        plan: Trial names, output paths, and ascending selection metric.

    Returns:
        Dictionaries containing trial name, hypothesis, and validation metrics,
        sorted by `plan.selection_metric`. Trials without a validation report are
        omitted. Test results are never read.

    Writes leaderboard.json and, when there are rows, leaderboard.csv under the
    suite output directory. Neither format includes incomplete trial predictions.
    """
    rows = []
    # Include only trials whose validation report has actually been written.
    for trial in plan.trials:
        report = trial.settings.output_dir / "validation_metrics.json"
        if not report.exists():
            continue
        values = json.loads(report.read_text())[0]
        rows.append({"trial": trial.name, "hypothesis": trial.hypothesis, **values})
    # Sort by the predeclared metric before writing both comparison formats.
    rows.sort(key=lambda row: row[plan.selection_metric])
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    (plan.output_dir / "leaderboard.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )
    if rows:
        pl.DataFrame(rows).write_csv(plan.output_dir / "leaderboard.csv")
    return rows


def execute(settings: SuiteSettings) -> None:
    """Run the requested queue or single-trial operation.

    Args:
        settings: Manifest location, action, and optional trial name from
            `SuiteSettings`.

    A queue launches one fresh Python process per trial and records its exit code,
    elapsed seconds, and appended log. Successful trials are skipped on later runs.
    An interrupted trial can resume from last.ckpt when its saved recipe still
    matches. Individual failures are recorded and the remaining trials are attempted.
    A selected test evaluation writes selected_test_metrics.json for that trial.

    Raises:
        ValueError: A trial name is invalid, an executed plan changes, or an existing
            trial cannot resume with the same configuration and a last checkpoint.
        RuntimeError: At least one queued trial exits unsuccessfully.
    """
    # Validate the manifest before choosing an operation or spawning training processes.
    plan = ExperimentPlan.model_validate_json(settings.manifest.read_text())
    trials = {trial.name: trial for trial in plan.trials}
    # Single-trial operations reuse the named recipe instead of constructing ad hoc
    # settings.
    if settings.action in {"train-one", "test-selected"}:
        if settings.name not in trials:
            raise ValueError("Choose a trial name from the manifest.")
        trial = trials[settings.name]
        config = trial.settings
        # Test only an explicitly named trial using its saved best validation
        # checkpoint.
        if settings.action == "test-selected":
            config = config.model_copy(
                update={
                    "mode": "evaluate",
                    "checkpoint": config.output_dir / "checkpoints/best.ckpt",
                }
            )
        elif config.output_dir.exists():
            # Resume interrupted fits without overwriting an earlier configuration.
            saved_config = config.output_dir / "config.json"
            checkpoint = config.output_dir / "checkpoints/last.ckpt"
            if not saved_config.is_file() or not checkpoint.is_file():
                raise ValueError(
                    f"Cannot resume {trial.name}: config.json or last.ckpt is missing. "
                    "Use a fresh output directory for a new attempt."
                )
            if (
                ExperimentSettings.model_validate_json(saved_config.read_text())
                != config
            ):
                raise ValueError(
                    "An existing trial has different configuration settings."
                )
            config = config.model_copy(update={"checkpoint": checkpoint})
        results = run(config)
        if settings.action == "test-selected":
            (config.output_dir / "selected_test_metrics.json").write_text(
                metrics_json(results)
            )
        return
    # A summary rebuild reads reports without starting any model evaluation.
    if settings.action == "summarize":
        print(json.dumps(summarize(plan), indent=2))
        return

    # Separate logs and status files let completed trials survive queue interruptions.
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    # Reject recipe edits after execution has begun. Comparisons need fixed inputs.
    recorded_manifest = plan.output_dir / "executed_manifest.json"
    if recorded_manifest.exists():
        if ExperimentPlan.model_validate_json(recorded_manifest.read_text()) != plan:
            raise ValueError(
                "The queued plan differs from the saved plan. Use a new suite output directory."
            )
    else:
        recorded_manifest.write_text(plan.model_dump_json(indent=2))
    logs = plan.output_dir / "logs"
    logs.mkdir(exist_ok=True)
    # Remember completed attempts so a restarted queue does not repeat successful fits.
    status_path = plan.output_dir / "status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    for trial in plan.trials:
        if statuses.get(trial.name, {}).get("exit_code") == 0:
            continue
        print("Starting", trial.name, flush=True)
        started = time.monotonic()
        environment = os.environ | {"PYTHONUNBUFFERED": "1"}
        # Capture each subprocess independently while preserving output from earlier
        # attempts.
        with (logs / f"{trial.name}.log").open("a") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "search_agent.search.deep_learn.experiments.queue",
                    "--manifest",
                    str(settings.manifest.resolve()),
                    "--action",
                    "train-one",
                    "--name",
                    trial.name,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                env=environment,
            )
        # Publish the attempt's status and refresh validation results before moving on.
        statuses[trial.name] = {
            "exit_code": process.returncode,
            "seconds": time.monotonic() - started,
        }
        status_path.write_text(json.dumps(statuses, indent=2))
        summarize(plan)
        print("Finished", trial.name, statuses[trial.name], flush=True)
    # Attempt every trial, then signal failure if any recorded attempt was unsuccessful.
    if any(item["exit_code"] for item in statuses.values()):
        raise RuntimeError(
            "Some trials failed. Inspect status.json and the logs for those trials."
        )


if __name__ == "__main__":
    # Pydantic validates the queue request and each trial before training starts.
    execute(CliApp.run(SuiteSettings))
