"""Run named experiments sequentially and summarize validation-only selection.

Each trial runs in a fresh process, writes a configuration and log, and exports
one inference artifact. Failed trials are recorded without hiding the failure
or discarding successful trials. Test evaluation is an explicit separate action.
"""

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

from search_agent.search.deep_learn.training import (
    ExperimentSettings,
    metrics_json,
    run,
)


class Trial(BaseModel, extra="forbid", frozen=True):
    """Name the hypothesis and complete settings for one reproducible fit."""

    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    hypothesis: str
    settings: ExperimentSettings


class ExperimentPlan(BaseModel, extra="forbid", frozen=True):
    """Define the trials and fixed validation criterion before running them."""

    description: str
    output_dir: Path
    selection_metric: str = "val/reachable_cost_mae"
    trials: tuple[Trial, ...]

    @model_validator(mode="after")
    def require_unique_trials(self) -> Self:
        """Reject duplicate outputs and implicit test evaluation during screening."""
        if len({trial.name for trial in self.trials}) != len(self.trials):
            raise ValueError("Trial names must be unique.")
        if len({trial.settings.output_dir for trial in self.trials}) != len(
            self.trials
        ):
            raise ValueError("Trial output directories must be unique.")
        if any(
            trial.settings.test_after_fit or trial.settings.mode != "train"
            for trial in self.trials
        ):
            raise ValueError("Screening trials must train without test evaluation.")
        return self


class SuiteSettings(BaseSettings):
    """Choose a plan and an explicit operation; --name selects one trial."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")
    manifest: Path
    action: Literal["run", "train-one", "summarize", "test-selected"] = "run"
    name: str | None = None


def summarize(plan: ExperimentPlan) -> list[dict[str, object]]:
    """Write a compact validation leaderboard without loading test predictions."""
    rows = []
    for trial in plan.trials:
        report = trial.settings.output_dir / "validation_metrics.json"
        if not report.exists():
            continue
        values = json.loads(report.read_text())[0]
        rows.append({"trial": trial.name, "hypothesis": trial.hypothesis, **values})
    rows.sort(key=lambda row: row[plan.selection_metric])
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    (plan.output_dir / "leaderboard.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )
    if rows:
        pl.DataFrame(rows).write_csv(plan.output_dir / "leaderboard.csv")
    return rows


def execute(settings: SuiteSettings) -> None:
    """Run trials, collect validation results, or explicitly test a selected trial."""
    plan = ExperimentPlan.model_validate_json(settings.manifest.read_text())
    trials = {trial.name: trial for trial in plan.trials}
    if settings.action in {"train-one", "test-selected"}:
        if settings.name not in trials:
            raise ValueError("Choose a trial name from the manifest.")
        trial = trials[settings.name]
        config = trial.settings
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
    if settings.action == "summarize":
        print(json.dumps(summarize(plan), indent=2))
        return

    # Separate logs and status files let completed trials survive queue interruptions.
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    recorded_manifest = plan.output_dir / "executed_manifest.json"
    if recorded_manifest.exists():
        if ExperimentPlan.model_validate_json(recorded_manifest.read_text()) != plan:
            raise ValueError(
                "The queued plan changed; use a new suite output directory."
            )
    else:
        recorded_manifest.write_text(plan.model_dump_json(indent=2))
    logs = plan.output_dir / "logs"
    logs.mkdir(exist_ok=True)
    status_path = plan.output_dir / "status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    for trial in plan.trials:
        if statuses.get(trial.name, {}).get("exit_code") == 0:
            continue
        print("Starting", trial.name, flush=True)
        started = time.monotonic()
        environment = os.environ | {"PYTHONUNBUFFERED": "1"}
        with (logs / f"{trial.name}.log").open("a") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "search_agent.search.deep_learn.experiments",
                    "--manifest",
                    str(settings.manifest.resolve()),
                    "--action",
                    "train-one",
                    "--name",
                    trial.name,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        statuses[trial.name] = {
            "exit_code": process.returncode,
            "seconds": time.monotonic() - started,
        }
        status_path.write_text(json.dumps(statuses, indent=2))
        summarize(plan)
        print("Finished", trial.name, statuses[trial.name], flush=True)
    if any(item["exit_code"] for item in statuses.values()):
        raise RuntimeError("Some trials failed; inspect status.json and trial logs.")


if __name__ == "__main__":
    # Pydantic validates the queue request and each trial before training starts.
    execute(CliApp.run(SuiteSettings))
