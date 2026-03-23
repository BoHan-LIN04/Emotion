from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from llm_emotion_sae.data.activation_cache import ActivationCacheWriter
from llm_emotion_sae.data.llm_emotion import load_jsonl_records
from llm_emotion_sae.model.qwen import QwenHookedModel
from llm_emotion_sae.utils.config import parse_args_with_config, save_json
from llm_emotion_sae.utils.paths import resolve_stage_dir
from llm_emotion_sae.utils.seeding import set_seed
from llm_emotion_sae.utils.torch_utils import get_default_device
from llm_emotion_sae.utils.wandb_utils import init_wandb_run, maybe_log_artifact


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Extract Qwen residual activations into a normalized memmap cache.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="llm_emotion_sae")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layer_idx", type=int, default=14)
    parser.add_argument("--dataset_preset", type=str, default="small_20k")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="train", choices=["train", "validation", "test"])
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn_impl", type=str, default="sdpa")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--token_mode", type=str, default="all", choices=["all", "last"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--wandb_project", type=str, default="qwen3-llm-emotion-sae")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="online")
    return parser


def build_one_hot(label_ids: list[int], num_labels: int) -> np.ndarray:
    out = np.zeros((len(label_ids), num_labels), dtype=np.uint8)
    for idx, label_id in enumerate(label_ids):
        out[idx, int(label_id)] = 1
    return out


def estimate_num_tokens(qwen: QwenHookedModel, texts: list[str], max_length: int, epochs: int, token_mode: str) -> int:
    lengths = []
    for start in tqdm(range(0, len(texts), 256), desc="estimate_lengths"):
        batch = texts[start : start + 256]
        tokenized = qwen.tokenizer(batch, truncation=True, max_length=max_length, add_special_tokens=True)
        lengths.extend(len(ids) for ids in tokenized["input_ids"])
    lengths_np = np.asarray(lengths, dtype=np.int64)
    if token_mode == "all":
        return int(lengths_np.sum() * epochs)
    return int(len(lengths_np) * epochs)


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser, argv=argv)
    set_seed(args.seed)

    data_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.data_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="data",
    )
    output_dir, experiment_slug = resolve_stage_dir(
        output_dir=args.output_dir,
        output_root=args.output_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dataset_preset=args.dataset_preset,
        stage_name="cache",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl_records(Path(data_dir) / f"{args.split}.jsonl")
    with (Path(data_dir) / "labels.json").open("r", encoding="utf-8") as f:
        labels_meta = json.load(f)
    label_names = labels_meta["label_names"]

    texts = [row["text"] for row in records]
    label_ids = [int(row["label_id"]) for row in records]
    label_matrix = build_one_hot(label_ids, num_labels=len(label_names))

    qwen = QwenHookedModel(
        model_name=args.model_name,
        layer_idx=args.layer_idx,
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        device_map=args.device_map,
        use_cache=False,
    )
    target_device = get_default_device(args.device)
    token_budget = estimate_num_tokens(qwen, texts, args.max_length, args.epochs, args.token_mode)

    writer = ActivationCacheWriter(
        root=output_dir,
        num_tokens=token_budget,
        hidden_size=qwen.hidden_size,
        num_labels=len(label_names),
    )

    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=experiment_slug,
        name=f"{experiment_slug}_extract_{args.split}",
        job_type="extract_activations",
        config={**vars(args), "num_records": len(records), "hidden_size": qwen.hidden_size},
        mode=args.wandb_mode,
        output_dir=output_dir,
    )

    sum_sq_norm = 0.0
    total_vectors = 0

    for epoch in range(args.epochs):
        pbar = tqdm(range(0, len(records), args.batch_size), desc=f"extract_epoch_{epoch}")
        for start in pbar:
            end = min(start + args.batch_size, len(records))
            batch_texts = texts[start:end]
            inputs = qwen.encode_batch(batch_texts, max_length=args.max_length, device=target_device)
            with torch.inference_mode():
                hidden = qwen.forward(inputs)

            attention_mask = inputs["attention_mask"].bool()
            input_ids = inputs["input_ids"]

            acts_list, sample_ids, token_ids, token_positions, labels = [], [], [], [], []
            for batch_idx in range(hidden.shape[0]):
                seq_len = int(attention_mask[batch_idx].sum().item())
                sample_id = start + batch_idx
                if args.token_mode == "last":
                    selected_hidden = hidden[batch_idx, seq_len - 1 : seq_len, :]
                    selected_ids = input_ids[batch_idx, seq_len - 1 : seq_len]
                    positions = np.array([seq_len - 1], dtype=np.int32)
                else:
                    selected_hidden = hidden[batch_idx, :seq_len, :]
                    selected_ids = input_ids[batch_idx, :seq_len]
                    positions = np.arange(seq_len, dtype=np.int32)

                hidden_np = selected_hidden.detach().float().cpu().numpy().astype(np.float32, copy=False)
                acts_list.append(hidden_np)
                sample_ids.append(np.full((hidden_np.shape[0],), sample_id, dtype=np.int32))
                token_ids.append(selected_ids.detach().cpu().numpy().astype(np.int32, copy=False))
                token_positions.append(positions)
                labels.append(np.repeat(label_matrix[sample_id : sample_id + 1], hidden_np.shape[0], axis=0))

                sum_sq_norm += float(np.square(hidden_np, dtype=np.float32).sum())
                total_vectors += int(hidden_np.shape[0])

            if acts_list:
                writer.write_batch(
                    activations=np.concatenate(acts_list, axis=0),
                    sample_ids=np.concatenate(sample_ids, axis=0),
                    token_ids=np.concatenate(token_ids, axis=0),
                    token_positions=np.concatenate(token_positions, axis=0),
                    labels=np.concatenate(labels, axis=0),
                )
            pbar.set_postfix(written=writer.offset)

    mean_sq_norm = sum_sq_norm / max(total_vectors, 1)
    scale = math.sqrt(float(qwen.hidden_size) / max(mean_sq_norm, 1e-12))
    writer.scale_activations(scale)
    writer.flush()
    writer.write_metadata(
        {
            "model_name": args.model_name,
            "layer_idx": qwen.layer_idx,
            "num_layers": qwen.num_layers,
            "split": args.split,
            "dataset_preset": args.dataset_preset,
            "label_names": label_names,
            "epochs": args.epochs,
            "max_length": args.max_length,
            "token_mode": args.token_mode,
            "normalization_target": "E[||x||^2]=D",
            "mean_sq_norm_before": mean_sq_norm,
            "scale_applied": scale,
        }
    )

    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    save_json(output_dir / "resolved_extract_config.json", vars(args))

    run.log(
        {
            "cache/written_tokens": writer.offset,
            "cache/scale_applied": scale,
            "cache/mean_sq_norm_before": mean_sq_norm,
        }
    )
    maybe_log_artifact(run, output_dir, name=f"{experiment_slug}_cache_{args.split}", artifact_type="activation-cache")
    run.finish()

    print("Finished activation extraction.")
    print(f"Cache dir: {output_dir}")


if __name__ == "__main__":
    main()

