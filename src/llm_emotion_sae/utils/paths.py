from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def slugify_model_name(model_name: str) -> str:
    return (
        model_name.lower()
        .replace("/", "_")
        .replace(".", "_")
        .replace("-", "_")
        .replace(" ", "_")
    )


def build_experiment_slug(
    experiment_name: str,
    model_name: str,
    layer_idx: int,
    dataset_preset: str,
) -> str:
    model_slug = slugify_model_name(model_name)
    return f"{experiment_name}_{model_slug}_l{layer_idx}_{dataset_preset}"


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def sae(self) -> Path:
        return self.root / "sae"

    @property
    def analysis(self) -> Path:
        return self.root / "analysis"

    @property
    def causal(self) -> Path:
        return self.root / "causal"

    @property
    def reports(self) -> Path:
        return self.root / "reports"


def build_stage_paths(output_root: str | Path, experiment_slug: str) -> ExperimentPaths:
    base = Path(output_root) / experiment_slug
    return ExperimentPaths(base)


def ensure_stage_directories(paths: ExperimentPaths) -> None:
    for path in [
        paths.root,
        paths.data,
        paths.cache,
        paths.sae,
        paths.analysis,
        paths.causal,
        paths.reports,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def resolve_stage_dir(
    *,
    output_dir: str | None,
    output_root: str | Path,
    experiment_name: str,
    model_name: str,
    layer_idx: int,
    dataset_preset: str,
    stage_name: str,
) -> tuple[Path, str]:
    if output_dir:
        return Path(output_dir), Path(output_dir).parent.name

    experiment_slug = build_experiment_slug(
        experiment_name=experiment_name,
        model_name=model_name,
        layer_idx=layer_idx,
        dataset_preset=dataset_preset,
    )
    paths = build_stage_paths(output_root=output_root, experiment_slug=experiment_slug)
    ensure_stage_directories(paths)
    stage_map = {
        "data": paths.data,
        "cache": paths.cache,
        "sae": paths.sae,
        "analysis": paths.analysis,
        "causal": paths.causal,
        "reports": paths.reports,
    }
    if stage_name not in stage_map:
        raise KeyError(f"Unknown stage name: {stage_name}")
    return stage_map[stage_name], experiment_slug
