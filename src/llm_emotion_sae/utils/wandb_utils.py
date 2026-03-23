from __future__ import annotations

from pathlib import Path
from typing import Any


def init_wandb_run(
    *,
    project: str,
    entity: str | None,
    group: str,
    name: str,
    job_type: str,
    config: dict[str, Any],
    mode: str,
    output_dir: str | Path,
):
    import wandb

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=name,
        job_type=job_type,
        config=config,
        mode=mode,
        dir=str(output_dir),
    )


def maybe_log_artifact(run, path: str | Path, name: str, artifact_type: str) -> None:
    import wandb

    artifact = wandb.Artifact(name=name, type=artifact_type)
    target = Path(path)
    if target.is_dir():
        artifact.add_dir(str(target))
    else:
        artifact.add_file(str(target))
    run.log_artifact(artifact)

