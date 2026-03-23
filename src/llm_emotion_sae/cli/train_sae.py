from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from llm_emotion_sae.data.activation_cache import ActivationCacheReader
from llm_emotion_sae.sae.standard_sae import StandardSAE, StandardSAEConfig
from llm_emotion_sae.sae.training import (
    GhostGradConfig,
    average_active_features,
    build_optimizer,
    dead_features,
    explained_variance,
    ghost_gradient_loss,
    reconstruction_loss,
    sparsity_loss,
    update_last_active_from_codes,
)
from llm_emotion_sae.utils.config import parse_args_with_config, save_json
from llm_emotion_sae.utils.paths import resolve_stage_dir
from llm_emotion_sae.utils.seeding import set_seed
from llm_emotion_sae.utils.torch_utils import get_default_device
from llm_emotion_sae.utils.wandb_utils import init_wandb_run, maybe_log_artifact


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Train a decoder-norm-weighted sparse autoencoder.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="llm_emotion_sae")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layer_idx", type=int, default=14)
    parser.add_argument("--dataset_preset", type=str, default="small_20k")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--expansion_factor", type=float, default=16.0)
    parser.add_argument("--num_steps", type=int, default=20_000)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--l1_coef", type=float, default=1.0)
    parser.add_argument("--l1_warmup_steps", type=int, default=1_000)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)

    parser.add_argument("--ghost_enabled", action="store_true", default=False)
    parser.add_argument("--ghost_dead_after_steps", type=int, default=5_000)
    parser.add_argument("--ghost_coef", type=float, default=1e-2)
    parser.add_argument("--ghost_warmup_steps", type=int, default=2_000)
    parser.add_argument("--ghost_max_features", type=int, default=2_048)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=2_000)

    parser.add_argument("--wandb_project", type=str, default="qwen3-llm-emotion-sae")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="online")
    return parser


def sample_batch(cache: ActivationCacheReader, batch_size: int) -> np.ndarray:
    indices = np.random.randint(0, cache.num_tokens, size=(batch_size,), dtype=np.int64)
    return cache.activations[indices].astype(np.float32)


def save_checkpoint(path: Path, sae: StandardSAE, payload: dict) -> None:
    checkpoint = sae.to_checkpoint()
    checkpoint.update(payload)
    torch.save(checkpoint, path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser, argv=argv)
    set_seed(args.seed)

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
        stage_name="sae",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cache = ActivationCacheReader(cache_dir)
    device = get_default_device(args.device)

    input_dim = cache.hidden_size
    num_features = int(round(input_dim * args.expansion_factor))
    sae = StandardSAE(StandardSAEConfig(input_dim=input_dim, num_features=num_features)).to(device)
    optimizer = build_optimizer(sae, lr=args.lr, weight_decay=args.weight_decay)

    ghost_cfg = GhostGradConfig(
        enabled=args.ghost_enabled,
        dead_after_steps=args.ghost_dead_after_steps,
        coef=args.ghost_coef,
        warmup_steps=args.ghost_warmup_steps,
        max_features=args.ghost_max_features,
    )
    last_active_step = torch.full((num_features,), -1_000_000, dtype=torch.long, device=device)
    feature_max = np.zeros((num_features,), dtype=np.float32)

    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=experiment_slug,
        name=f"{experiment_slug}_train_sae",
        job_type="train_sae",
        config={**vars(args), "input_dim": input_dim, "num_features": num_features},
        mode=args.wandb_mode,
        output_dir=output_dir,
    )

    running = {"recon": 0.0, "sparse": 0.0, "ghost": 0.0, "ev": 0.0, "l0": 0.0}

    for step in tqdm(range(1, args.num_steps + 1), desc="train_sae"):
        x = torch.from_numpy(sample_batch(cache, args.batch_size)).to(device)
        optimizer.zero_grad(set_to_none=True)

        recon, aux = sae(x)
        l1_scale = min(1.0, step / max(args.l1_warmup_steps, 1))
        loss_recon = reconstruction_loss(x, recon)
        loss_sparse = args.l1_coef * l1_scale * sparsity_loss(aux["codes"], sae.decoder)
        loss_ghost = x.new_zeros(())

        update_last_active_from_codes(last_active_step, aux["codes"], step)
        if ghost_cfg.enabled and step >= ghost_cfg.warmup_steps:
            dead = dead_features(last_active_step, step, ghost_cfg.dead_after_steps)
            if dead.numel() > ghost_cfg.max_features:
                perm = torch.randperm(dead.numel(), device=dead.device)[: ghost_cfg.max_features]
                dead = dead[perm]
            loss_ghost = ghost_gradient_loss(
                sae=sae,
                x=x,
                recon=recon,
                pre_activations=aux["pre_activations"],
                dead_feature_ids=dead,
                coef=ghost_cfg.coef,
            )

        loss = loss_recon + loss_sparse + loss_ghost
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), args.grad_clip_norm)
        optimizer.step()

        with torch.no_grad():
            codes_np = aux["codes"].detach().cpu().numpy()
            np.maximum(feature_max, codes_np.max(axis=0), out=feature_max)
            ev = float(explained_variance(x, recon).detach().cpu().item())
            l0 = float(average_active_features(aux["codes"]).detach().cpu().item())

        running["recon"] += float(loss_recon.detach().cpu().item())
        running["sparse"] += float(loss_sparse.detach().cpu().item())
        running["ghost"] += float(loss_ghost.detach().cpu().item())
        running["ev"] += ev
        running["l0"] += l0

        if step % args.log_interval == 0:
            dead = dead_features(last_active_step, step, ghost_cfg.dead_after_steps)
            metrics = {
                "train/recon_loss": running["recon"] / args.log_interval,
                "train/sparse_loss": running["sparse"] / args.log_interval,
                "train/ghost_loss": running["ghost"] / args.log_interval,
                "train/explained_variance": running["ev"] / args.log_interval,
                "train/avg_active_features": running["l0"] / args.log_interval,
                "train/dead_ratio": float(dead.numel() / num_features),
                "train/l1_scale": l1_scale,
                "step": step,
            }
            run.log(metrics, step=step)
            running = {key: 0.0 for key in running}

        if step % args.save_interval == 0:
            dead = dead_features(last_active_step, step, ghost_cfg.dead_after_steps)
            save_checkpoint(
                output_dir / f"sae_step_{step}.pt",
                sae,
                payload={
                    "step": step,
                    "cache_meta": cache.meta,
                    "train_cfg": vars(args),
                    "dead_ratio": float(dead.numel() / num_features),
                    "feature_max_activation": feature_max,
                },
            )

    dead = dead_features(last_active_step, args.num_steps, ghost_cfg.dead_after_steps)
    save_checkpoint(
        output_dir / "sae_final.pt",
        sae,
        payload={
            "step": args.num_steps,
            "cache_meta": cache.meta,
            "train_cfg": vars(args),
            "dead_ratio": float(dead.numel() / num_features),
            "feature_max_activation": feature_max,
        },
    )
    np.save(output_dir / "feature_max_activation.npy", feature_max)
    save_json(
        output_dir / "train_summary.json",
        {
            "input_dim": input_dim,
            "num_features": num_features,
            "dead_ratio": float(dead.numel() / num_features),
            "expansion_factor": args.expansion_factor,
            "l1_coef": args.l1_coef,
            "num_steps": args.num_steps,
        },
    )
    save_json(output_dir / "resolved_train_config.json", vars(args))

    maybe_log_artifact(run, output_dir, name=f"{experiment_slug}_sae", artifact_type="sae-model")
    run.finish()

    print("Finished SAE training.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()

