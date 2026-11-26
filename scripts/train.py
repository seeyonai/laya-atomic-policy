"""Disk-lean single-device trainer for Laya checkpoints (MPS / CUDA / CPU).

Wraps `laya.train` public primitives (`train_model`, `calibration_records`,
`fit_temperature_map`, `fit_abstention_thresholds`, `save_checkpoint`) with
`on_epoch_end=None` by default so intermediate ~650 MB `checkpoint_latest/`
rewrites are skipped on space-constrained laptops.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch
from laya.calibrate import fit_abstention_thresholds, fit_temperature_map
from laya.common import uses_parallel_layout
from laya.train import (
    TrainConfig,
    calibration_records,
    calibration_report,
    dry_run,
    items_from_rows,
    load_checkpoint,
    prior_collapse_message,
    read_data,
    resolve_device,
    save_checkpoint,
    split_calibration,
    train_model,
    update_budget_message,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Disk-lean Laya fine-tuning with post-hoc calibration.")
    p.add_argument("--data", required=True, help="Training JSONL or CSV file.")
    p.add_argument("--base", default="convaiinnovations/laya-multilingual", help="Base checkpoint ID or local path.")
    p.add_argument("--out", default=None, help="Output directory for the calibrated checkpoint.")
    p.add_argument("--epochs", type=int, default=4, help="Training epochs (default: 4).")
    p.add_argument("--micro-batch", type=int, default=8, help="Micro-batch size (default: 8).")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1).")
    p.add_argument("--encoder-lr", type=float, default=2.5e-5, help="Encoder learning rate.")
    p.add_argument("--head-lr", type=float, default=1e-4, help="Decision head learning rate.")
    p.add_argument("--loss", choices=["soft-ce", "rlcd"], default="soft-ce", help="Loss objective (default: soft-ce).")
    p.add_argument("--shuffle-options", action="store_true", help="Shuffle choice option order each epoch.")
    p.add_argument("--max-len", type=int, default=1024, help="Maximum sequence token budget.")
    p.add_argument("--head-max-len", type=int, default=256, help="Maximum question/options head token budget.")
    p.add_argument("--target-error", type=float, default=0.10, help="Target error rate for abstention threshold fitting.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--device", default="auto", help="Device: auto, mps, cuda, or cpu.")
    p.add_argument("--save-each-epoch", action="store_true", help="Also write rolling checkpoint_latest/ each epoch.")
    p.add_argument("--dry-run", action="store_true", help="Validate items and update budget without loading weights.")
    args = p.parse_args()
    if not args.dry_run and not args.out:
        p.error("--out is required unless --dry-run is specified.")
    return args


def main() -> int:
    args = parse_args()
    config = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        loss=args.loss,
        shuffle_options=("choice",) if args.shuffle_options else (),
        seed=args.seed,
        max_len=args.max_len,
        head_max_len=args.head_max_len,
        target_error=args.target_error,
        log_every=20,
    )
    config.validate()

    if args.dry_run:
        dry_run(data=args.data, model_dir=args.base, config=config)
        return 0

    dev = resolve_device(args.device)
    model, tok, cfg = load_checkpoint(args.base)
    model.to(dev)

    max_len = config.max_len or cfg.get("max_len", 1024)
    head_max_len = config.head_max_len or cfg.get("head_max_len", 256)
    parallel = uses_parallel_layout(cfg)

    rows = read_data(args.data)
    items, skipped = items_from_rows(tok, rows, max_len, head_max_len, label_smoothing=0.0)
    if not items:
        raise SystemExit(f"No valid training items produced from {args.data} (skipped={skipped})")

    train_items, calib_items = split_calibration(items, config.calib_max, config.calib_frac, config.calib_seed)
    print(f"Device: {dev} | Train items: {len(train_items)} | Calibration items: {len(calib_items)} | Skipped: {skipped}")
    print(update_budget_message(len(train_items), config))

    out_dir = Path(args.out)
    def epoch_hook(_epoch: int, _loss: float) -> None:
        save_checkpoint(model, tok, dict(cfg, max_len=max_len, head_max_len=head_max_len), str(out_dir / "checkpoint_latest"))

    t0 = time.perf_counter()
    history = train_model(
        model, tok, train_items, config, dev, max_len, head_max_len,
        on_epoch_end=epoch_hook if args.save_each_epoch else None,
        parallel=parallel,
    )
    train_sec = time.perf_counter() - t0
    print(f"Finished {config.epochs} epoch(s) in {train_sec:.1f}s | Mean losses: {[round(x, 4) for x in history]}")

    records = calibration_records(model, tok, calib_items, dev, max_len, head_max_len, parallel=parallel)
    collapse_msg = prior_collapse_message(records)
    if collapse_msg:
        print(f"WARNING: {collapse_msg}")

    fitted = fit_temperature_map(records)
    calib_rep = calibration_report(records, fitted["temperature"])
    abstention = fit_abstention_thresholds(
        records,
        temperature=fitted["temperature"],
        temperature_by_options=fitted["temperature_by_options"],
        target_error=config.target_error,
        min_bucket_n=config.min_abstain_n,
    )

    out_cfg = dict(cfg, max_len=max_len, head_max_len=head_max_len, fine_tuned=True, temperature=fitted["temperature"])
    out_cfg.pop("temperature_by_options", None)
    if fitted["temperature_by_options"]:
        out_cfg["temperature_by_options"] = fitted["temperature_by_options"]

    cfg_record = asdict(config)
    cfg_record["eval_data"] = None
    out_cfg["training"] = {
        "laya_train": cfg_record,
        "epoch_loss": [round(x, 6) for x in history],
        "train_seconds": round(train_sec, 2),
        "laya_train_calibration": calib_rep,
        "abstention_thresholds": abstention,
    }

    if out_dir.exists():
        shutil.rmtree(out_dir)
    save_checkpoint(model, tok, out_cfg, str(out_dir))
    print(f"Saved calibrated checkpoint to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
