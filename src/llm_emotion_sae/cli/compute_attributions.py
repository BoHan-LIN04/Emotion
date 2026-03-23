from __future__ import annotations

import csv
import json
from pathlib import Path

from tqdm import tqdm

from llm_emotion_sae.causal.attribution import compute_feature_attributions
from llm_emotion_sae.model.qwen import QwenHookedModel
from llm_emotion_sae.sae.standard_sae import StandardSAE
from llm_emotion_sae.utils.config import parse_args_with_config, save_json
from llm_emotion_sae.utils.paths import resolve_stage_dir
from llm_emotion_sae.utils.wandb_utils import init_wandb_run, maybe_log_artifact


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Compute prompt-level SAE feature attributions.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="llm_emotion_sae")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layer_idx", type=int, default=14)
    parser.add_argument("--dataset_preset", type=str, default="small_20k")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--sae_ckpt", type=str, default=None)
    parser.add_argument("--prompt_bank", type=str, default="prompts/default_prompt_bank.json")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn_impl", type=str, default="sdpa")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--top_k", type=int, default=12)

    parser.add_argument("--wandb_project", type=str, default="qwen3-llm-emotion-sae")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="online")
    return parser


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args_with_config(build_parser, argv=argv)
    output_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.output_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="causal",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.sae_ckpt) if args.sae_ckpt else Path(args.output_root) / experiment_slug / "sae" / "sae_final.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sae = StandardSAE.from_checkpoint(checkpoint, map_location="cpu")
    qwen = QwenHookedModel(
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        device_map=args.device_map,
        use_cache=False,
    )

    with Path(args.prompt_bank).open("r", encoding="utf-8") as f:
        prompt_bank = json.load(f)

    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=experiment_slug,
        name=f"{experiment_slug}_compute_attributions",
        job_type="compute_attributions",
        config=vars(args),
        mode=args.wandb_mode,
        output_dir=output_dir,
    )

    rows = []
    for prompt_spec in tqdm(prompt_bank, desc="compute_attributions"):
        result = compute_feature_attributions(
            qwen=qwen,
            sae=sae,
            prompt=prompt_spec["prompt"],
            target_token=prompt_spec["target_token"],
            baseline_token=prompt_spec["baseline_token"],
            top_k=args.top_k,
        )
        rows.append(
            {
                "id": prompt_spec["id"],
                "category": prompt_spec["category"],
                "label": prompt_spec.get("label"),
                "result": result.__dict__,
            }
        )

    save_json(output_dir / "attributions.json", rows)
    with (output_dir / "attributions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "category",
                "label",
                "logit_diff",
                "top_positive_feature_ids",
                "top_negative_feature_ids",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "label": row["label"],
                    "logit_diff": row["result"]["logit_diff"],
                    "top_positive_feature_ids": ",".join(
                        str(item["feature_id"]) for item in row["result"]["top_positive"]
                    ),
                    "top_negative_feature_ids": ",".join(
                        str(item["feature_id"]) for item in row["result"]["top_negative"]
                    ),
                }
            )
    report_lines = ["# Attribution Report", ""]
    for row in rows:
        report_lines.append(f"## {row['id']} ({row['category']})")
        report_lines.append(f"- label: {row['label']}")
        report_lines.append(f"- logit_diff: {row['result']['logit_diff']:.4f}")
        report_lines.append(
            "- top_positive: "
            + ", ".join(f"{item['feature_id']} ({item['attribution']:.4f})" for item in row["result"]["top_positive"][:5])
        )
        report_lines.append(
            "- top_negative: "
            + ", ".join(f"{item['feature_id']} ({item['attribution']:.4f})" for item in row["result"]["top_negative"][:5])
        )
        report_lines.append("")
    (output_dir / "attribution_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    save_json(output_dir / "resolved_attribution_config.json", vars(args))

    run.log({"attribution/num_prompts": len(rows)})
    maybe_log_artifact(run, output_dir, name=f"{experiment_slug}_attributions", artifact_type="causal-analysis")
    run.finish()

    print("Finished attribution analysis.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()

