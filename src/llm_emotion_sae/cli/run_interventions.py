from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from llm_emotion_sae.causal.attribution import first_token_id
from llm_emotion_sae.causal.intervention import ResidualFeatureIntervener
from llm_emotion_sae.model.qwen import QwenHookedModel
from llm_emotion_sae.sae.standard_sae import StandardSAE
from llm_emotion_sae.utils.config import parse_args_with_config, save_json
from llm_emotion_sae.utils.paths import resolve_stage_dir
from llm_emotion_sae.utils.wandb_utils import init_wandb_run, maybe_log_artifact


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Run feature clamp or ablation interventions on Qwen3.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="llm_emotion_sae")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layer_idx", type=int, default=14)
    parser.add_argument("--dataset_preset", type=str, default="small_20k")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--analysis_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--sae_ckpt", type=str, default=None)
    parser.add_argument("--feature_max_path", type=str, default=None)
    parser.add_argument("--prompt_bank", type=str, default="prompts/default_prompt_bank.json")
    parser.add_argument("--mode", type=str, default="both", choices=["clamp", "ablate", "both"])
    parser.add_argument("--feature_id", type=int, default=None)
    parser.add_argument("--clamp_factor", type=float, default=8.0)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn_impl", type=str, default="sdpa")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--wandb_project", type=str, default="qwen3-llm-emotion-sae")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="online")
    return parser


def generate_text(qwen: QwenHookedModel, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    prompt_text = qwen.build_chat_prompt(prompt)
    inputs = qwen.tokenizer(prompt_text, return_tensors="pt").to(qwen.device)
    do_sample = temperature > 0
    with torch.inference_mode():
        output = qwen.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=qwen.tokenizer.eos_token_id,
        )
    return qwen.tokenizer.decode(output[0], skip_special_tokens=True)


def next_token_logit_diff(qwen: QwenHookedModel, prompt: str, target_token: str, baseline_token: str) -> float:
    target_id, _ = first_token_id(qwen.tokenizer, target_token)
    baseline_id, _ = first_token_id(qwen.tokenizer, baseline_token)
    prompt_text = qwen.build_chat_prompt(prompt)
    inputs = qwen.tokenizer(prompt_text, return_tensors="pt").to(qwen.device)
    with torch.inference_mode():
        logits = qwen.model(**inputs).logits[:, -1, :]
    return float((logits[0, target_id] - logits[0, baseline_id]).detach().cpu().item())


def main(argv: list[str] | None = None) -> None:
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
    analysis_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.analysis_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="analysis",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.prompt_bank).open("r", encoding="utf-8") as f:
        prompt_bank = json.load(f)
    with (Path(analysis_dir) / "selected_features.json").open("r", encoding="utf-8") as f:
        selected_features = json.load(f)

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

    if args.feature_max_path:
        feature_max = np.load(args.feature_max_path)
    elif "feature_max_activation" in checkpoint:
        feature_max = np.asarray(checkpoint["feature_max_activation"])
    else:
        feature_max = np.load(Path(analysis_dir) / "feature_max_activation.npy")

    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=experiment_slug,
        name=f"{experiment_slug}_run_interventions",
        job_type="run_interventions",
        config=vars(args),
        mode=args.wandb_mode,
        output_dir=output_dir,
    )

    prompt_rows = [row for row in prompt_bank if row["category"] == "emotion"]
    modes = ["clamp", "ablate"] if args.mode == "both" else [args.mode]
    results = []

    for prompt_spec in tqdm(prompt_rows, desc="run_interventions"):
        label = prompt_spec.get("label")
        if args.feature_id is not None:
            feature_id = int(args.feature_id)
        else:
            candidates = selected_features.get(label, [])
            if not candidates:
                continue
            feature_id = int(candidates[0]["feature_id"])

        baseline_text = generate_text(
            qwen=qwen,
            prompt=prompt_spec["prompt"],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        baseline_logit_diff = next_token_logit_diff(
            qwen=qwen,
            prompt=prompt_spec["prompt"],
            target_token=prompt_spec["target_token"],
            baseline_token=prompt_spec["baseline_token"],
        )

        for mode in modes:
            target_activation = 0.0 if mode == "ablate" else float(args.clamp_factor * feature_max[feature_id])
            intervener = ResidualFeatureIntervener(
                layer_module=qwen.hooked_layer,
                encoder_weight=sae.encoder[feature_id],
                encoder_bias=sae.encoder_bias[feature_id],
                decoder_feature=sae.decoder[feature_id],
                target_activation=target_activation,
                apply_to="last_token",
            )
            with intervener.apply():
                intervention_text = generate_text(
                    qwen=qwen,
                    prompt=prompt_spec["prompt"],
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                intervention_logit_diff = next_token_logit_diff(
                    qwen=qwen,
                    prompt=prompt_spec["prompt"],
                    target_token=prompt_spec["target_token"],
                    baseline_token=prompt_spec["baseline_token"],
                )

            results.append(
                {
                    "prompt_id": prompt_spec["id"],
                    "label": label,
                    "feature_id": feature_id,
                    "mode": mode,
                    "target_activation": target_activation,
                    "baseline_logit_diff": baseline_logit_diff,
                    "intervention_logit_diff": intervention_logit_diff,
                    "baseline_text": baseline_text,
                    "intervention_text": intervention_text,
                }
            )

    save_json(output_dir / "interventions.json", results)
    report_lines = ["# Intervention Report", ""]
    for row in results:
        report_lines.append(f"## {row['prompt_id']} | {row['mode']} | feature {row['feature_id']}")
        report_lines.append(f"- label: {row['label']}")
        report_lines.append(
            f"- logit_diff: {row['baseline_logit_diff']:.4f} -> {row['intervention_logit_diff']:.4f}"
        )
        report_lines.append(f"- baseline: {row['baseline_text']}")
        report_lines.append(f"- intervention: {row['intervention_text']}")
        report_lines.append("")
    (output_dir / "intervention_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    save_json(output_dir / "resolved_intervention_config.json", vars(args))

    run.log({"intervention/num_runs": len(results)})
    maybe_log_artifact(run, output_dir, name=f"{experiment_slug}_interventions", artifact_type="causal-generation")
    run.finish()

    print("Finished interventions.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
