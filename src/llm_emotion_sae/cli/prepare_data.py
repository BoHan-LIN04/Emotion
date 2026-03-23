from __future__ import annotations

from llm_emotion_sae.data.llm_emotion import (
    PRESET_SPLITS,
    build_split_records,
    load_llm_emotion_records,
    write_split_files,
)
from llm_emotion_sae.utils.config import parse_args_with_config, save_json
from llm_emotion_sae.utils.paths import resolve_stage_dir
from llm_emotion_sae.utils.seeding import set_seed
from llm_emotion_sae.utils.wandb_utils import init_wandb_run, maybe_log_artifact


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Prepare simplified LLM-Emotion splits for the SAE pipeline.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="llm_emotion_sae")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layer_idx", type=int, default=14)
    parser.add_argument("--dataset_name", type=str, default="jzhang92/LLM-Emotion")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--dataset_preset", type=str, default="small_20k", choices=sorted(PRESET_SPLITS.keys()))
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--wandb_project", type=str, default="qwen3-llm-emotion-sae")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="online")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser, argv=argv)
    set_seed(args.seed)

    output_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.output_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="data",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=experiment_slug,
        name=f"{experiment_slug}_prepare_data",
        job_type="prepare_data",
        config=vars(args),
        mode=args.wandb_mode,
        output_dir=output_dir,
    )

    records, info = load_llm_emotion_records(
        dataset_name=args.dataset_name,
        split=args.dataset_split,
    )
    split_records = build_split_records(records, preset=args.dataset_preset, seed=args.seed)
    manifest = write_split_files(
        output_dir=output_dir,
        split_records=split_records,
        info=info,
        preset=args.dataset_preset,
        seed=args.seed,
    )
    save_json(output_dir / "resolved_prepare_config.json", vars(args))

    split_counts = {
        f"{split_name}/num_records": payload["num_records"]
        for split_name, payload in manifest["splits"].items()
    }
    split_counts["meta/num_labels"] = len(manifest["label_names"])
    split_counts["meta/kept_records"] = info["kept_records"]
    run.log(split_counts)
    maybe_log_artifact(run, output_dir, name=f"{experiment_slug}_data", artifact_type="dataset")
    run.finish()

    print("Prepared dataset splits.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()

