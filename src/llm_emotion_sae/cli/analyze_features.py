from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from llm_emotion_sae.analysis.autointerp import generate_feature_interpretation
from llm_emotion_sae.analysis.feature_stats import (
    build_feature_table,
    collect_top_examples,
    compute_feature_statistics,
    load_samples,
    save_feature_rows_csv,
)
from llm_emotion_sae.data.activation_cache import ActivationCacheReader
from llm_emotion_sae.sae.standard_sae import StandardSAE
from llm_emotion_sae.utils.config import parse_args_with_config, save_json
from llm_emotion_sae.utils.paths import resolve_stage_dir
from llm_emotion_sae.utils.torch_utils import get_default_device
from llm_emotion_sae.utils.wandb_utils import init_wandb_run, maybe_log_artifact


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze learned SAE features on the activation cache.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="llm_emotion_sae")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layer_idx", type=int, default=14)
    parser.add_argument("--dataset_preset", type=str, default="small_20k")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--sae_ckpt", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--top_n_per_label", type=int, default=10)
    parser.add_argument("--top_examples", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--judge_model_name", type=str, default=None)
    parser.add_argument("--judge_dtype", type=str, default="bfloat16")
    parser.add_argument("--judge_attn_impl", type=str, default="sdpa")

    parser.add_argument("--wandb_project", type=str, default="qwen3-llm-emotion-sae")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="online")
    return parser


def write_markdown_report(path: Path, selected_rows: list[dict], top_examples: dict[int, list[dict]], autointerp: dict[int, dict]) -> None:
    lines = [
        "# Feature Analysis Report",
        "",
        "This report is a lightweight open reproduction of the Anthropic-style feature analysis workflow.",
        "The automatic interpretation here uses heuristics or a local Qwen judge, not Claude/Opus.",
        "",
    ]
    for row in selected_rows:
        feature_id = int(row["feature_id"])
        lines.append(f"## {row['label']} | feature {feature_id} | rank {row['rank']}")
        lines.append(
            f"- log_odds: {row['log_odds']:.4f}, purity: {row['category_purity']:.4f}, "
            f"density: {row['activation_density']:.6f}"
        )
        interpretation = autointerp.get(feature_id, {})
        lines.append(f"- description: {interpretation.get('description', 'n/a')}")
        examples = top_examples.get(feature_id, [])
        for example in examples[:5]:
            lines.append(f"  - [{example['activation']:.4f}] {example['emotion']}: {example['text']}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser, argv=argv)
    cache_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.cache_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="cache",
    )
    output_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.output_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="analysis",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cache = ActivationCacheReader(cache_dir)
    ckpt_path = Path(args.sae_ckpt) if args.sae_ckpt else Path(args.output_root) / experiment_slug / "sae" / "sae_final.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sae = StandardSAE.from_checkpoint(checkpoint, map_location=get_default_device(args.device))
    samples = load_samples(Path(cache_dir) / "samples.jsonl")
    label_names = cache.meta["label_names"]

    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=experiment_slug,
        name=f"{experiment_slug}_analyze_features",
        job_type="analyze_features",
        config={**vars(args), "num_features": sae.num_features},
        mode=args.wandb_mode,
        output_dir=output_dir,
    )

    stats = compute_feature_statistics(
        cache=cache,
        sae=sae,
        device=get_default_device(args.device),
        batch_size=args.batch_size,
    )
    feature_rows = build_feature_table(stats, label_names=label_names, total_tokens=cache.num_tokens)
    selected_rows = []
    for label in label_names:
        label_rows = [row for row in feature_rows if row["best_label"] == label]
        label_rows.sort(
            key=lambda row: (row["log_odds"], row["category_purity"], row["max_activation"]),
            reverse=True,
        )
        for rank, row in enumerate(label_rows[: args.top_n_per_label], start=1):
            selected_rows.append({**row, "label": label, "rank": rank})

    tracked_features = [int(row["feature_id"]) for row in selected_rows]
    top_examples = collect_top_examples(
        cache=cache,
        sae=sae,
        tracked_features=tracked_features,
        samples=samples,
        batch_size=args.batch_size,
        top_examples=args.top_examples,
        device=get_default_device(args.device),
    )

    autointerp = {}
    for row in selected_rows:
        fid = int(row["feature_id"])
        autointerp[fid] = generate_feature_interpretation(
            label_name=row["label"],
            feature_id=fid,
            examples=top_examples.get(fid, []),
            judge_model_name=args.judge_model_name,
            dtype=args.judge_dtype,
            attn_impl=args.judge_attn_impl,
        )

    selected_feature_map = {}
    for row in selected_rows:
        label = row["label"]
        selected_feature_map.setdefault(label, []).append(
            {
                "feature_id": int(row["feature_id"]),
                "rank": int(row["rank"]),
                "log_odds": float(row["log_odds"]),
                "category_purity": float(row["category_purity"]),
                "max_activation": float(row["max_activation"]),
            }
        )

    save_json(output_dir / "feature_statistics.json", feature_rows)
    save_feature_rows_csv(output_dir / "feature_statistics.csv", feature_rows)
    save_json(output_dir / "selected_features.json", selected_feature_map)
    save_json(output_dir / "top_examples.json", top_examples)
    save_json(output_dir / "auto_interpretation.json", autointerp)
    np.save(output_dir / "feature_max_activation.npy", stats["feature_max"])
    write_markdown_report(output_dir / "analysis_report.md", selected_rows, top_examples, autointerp)
    save_json(output_dir / "resolved_analysis_config.json", vars(args))

    run.log(
        {
            "analysis/num_selected_features": len(tracked_features),
            "analysis/num_total_features": sae.num_features,
        }
    )
    maybe_log_artifact(run, output_dir, name=f"{experiment_slug}_analysis", artifact_type="analysis")
    run.finish()

    print("Finished feature analysis.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()

