#!/usr/bin/env python3
"""Fine-tune a restored prompt-conditioned Nemotron without replacing its tokenizer.

Run this inside an NVIDIA NeMo-Speech environment. Dataset configuration is
copied from the checkpoint so its language prompt dictionary and cache-aware
model shape cannot silently be replaced by a generic ASR configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning.pytorch as pl
from omegaconf import OmegaConf, open_dict

from nemo.collections.asr.models import ASRModel
from nemo.utils.exp_manager import exp_manager


def dataset_config(model, name: str, manifest: Path, batch_size: int, shuffle: bool):
    original = model.cfg.get(name)
    if original is None:
        raise RuntimeError(f"Checkpoint does not contain {name}")
    config = OmegaConf.create(OmegaConf.to_container(original, resolve=False))
    defaults = model.cfg.get("model_defaults", {})
    prompt_dictionary = defaults.get("prompt_dictionary")
    num_prompts = defaults.get("num_prompts")
    if not prompt_dictionary or not num_prompts:
        raise RuntimeError("Checkpoint is not prompt-conditioned")
    with open_dict(config):
        config.manifest_filepath = str(manifest.resolve())
        config.batch_size = batch_size
        config.shuffle = shuffle
        config.use_lhotse = True
        config.initialize_prompt_feature = True
        config.prompt_field = "target_lang"
        config.prompt_dictionary = prompt_dictionary
        config.num_prompts = num_prompts
        config.num_workers = min(8, max(2, batch_size))
        config.pin_memory = True
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.epochs,
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        num_sanity_val_steps=2,
        enable_checkpointing=False,
        logger=False,
    )
    exp_manager(
        trainer,
        OmegaConf.create(
            {
                "exp_dir": str(args.output.resolve()),
                "name": "nemotron-sermon-v1",
                "create_tensorboard_logger": True,
                "create_checkpoint_callback": True,
                "checkpoint_callback_params": {
                    "monitor": "val_wer",
                    "mode": "min",
                    "save_top_k": 3,
                    "always_save_nemo": True,
                },
            }
        ),
    )
    model = ASRModel.restore_from(str(args.model.resolve()), trainer=trainer)
    train = dataset_config(
        model, "train_ds", args.train_manifest, args.batch_size, True
    )
    validation = dataset_config(
        model,
        "validation_ds",
        args.validation_manifest,
        args.batch_size,
        False,
    )
    model.setup_training_data(train)
    model.setup_multiple_validation_data(validation)
    optimization = OmegaConf.create(
        OmegaConf.to_container(model.cfg.optim, resolve=False)
    )
    with open_dict(optimization):
        optimization.lr = args.learning_rate
        if optimization.get("sched") is not None:
            optimization.sched.warmup_ratio = 0.05
            optimization.sched.warmup_steps = None
    model.setup_optimization(optimization)
    trainer.fit(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
