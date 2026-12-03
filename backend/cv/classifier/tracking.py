"""Experiment tracking wrapper for MLflow, Weights & Biases (W&B), and local JSON run logs."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.cv.config import resolve_repo_path


class ExperimentTracker:
    """Unified experiment logger supporting MLflow, W&B, and local JSON fallback."""

    def __init__(
        self,
        experiment_name: str = "factorymind_cv",
        run_name: Optional[str] = None,
        use_mlflow: bool = False,
        use_wandb: bool = False,
        local_dir: str | Path = "artifacts/cv/runs",
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name or f"run_{int(time.time())}"
        self.use_mlflow = use_mlflow
        self.use_wandb = use_wandb
        self.local_dir = resolve_repo_path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)

        self.params: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}
        self._mlflow_active = False
        self._wandb_run = None

    def __enter__(self) -> "ExperimentTracker":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.finish()

    def start(self) -> None:
        if self.use_mlflow:
            try:
                import mlflow  # type: ignore

                mlflow.set_experiment(self.experiment_name)
                mlflow.start_run(run_name=self.run_name)
                self._mlflow_active = True
            except Exception:
                self._mlflow_active = False

        if self.use_wandb:
            try:
                import wandb  # type: ignore

                self._wandb_run = wandb.init(
                    project=self.experiment_name,
                    name=self.run_name,
                    reinit=True,
                )
            except Exception:
                self._wandb_run = None

    def log_params(self, params: Any) -> None:
        payload = asdict(params) if is_dataclass(params) else dict(params)
        clean = {
            k: (str(v) if isinstance(v, Path) else v) for k, v in payload.items()
        }
        self.params.update(clean)
        if self._mlflow_active:
            import mlflow  # type: ignore

            mlflow.log_params(clean)
        if self._wandb_run is not None:
            self._wandb_run.config.update(clean, allow_val_change=True)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        record = {"step": step, **metrics}
        self.history.append(record)
        self.summary.update(metrics)
        if self._mlflow_active:
            import mlflow  # type: ignore

            mlflow.log_metrics(metrics, step=step)
        if self._wandb_run is not None:
            self._wandb_run.log(metrics, step=step)

    def log_artifact(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        if self._mlflow_active:
            import mlflow  # type: ignore

            mlflow.log_artifact(str(p))

    def finish(self) -> Path:
        out_path = self.local_dir / f"{self.run_name}.json"
        payload = {
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "params": self.params,
            "summary": self.summary,
            "history": self.history,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if self._mlflow_active:
            import mlflow  # type: ignore

            mlflow.end_run()
            self._mlflow_active = False

        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None

        return out_path
