#!/usr/bin/env python3
"""
Step 2: Fine-tune IndoBERT Large P2 for Extractive MRC (SQuAD v2 style).

Supports:
  - Floating point precision: 32 (FP32, default), 16 (FP16), bf16 (BF16)
  - Batch size (default 32) + optional gradient accumulation
  - Max epochs (default 10)
  - Fixed max_length=512 with built-in tokenizer and NO sliding window
  - Per-epoch validation with null_score_diff_threshold tuning and best-EM checkpointing
"""

import argparse
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.model.dataset import MRCCollator, MRCDataset, sort_indices_by_length
from src.model.postprocess import (
    apply_null_threshold,
    decode_single_example,
    tune_null_threshold,
)
from src.utils.io_utils import load_jsonl, save_json, set_seed
from src.utils.metrics import read_reference, score_rows


def _build_qa_config(model_name_or_path, local_files_only: bool):
    """Ensure config always has num_labels=2 for extractive QA (start, end).

    Some checkpoints (e.g. indobenchmark/indobert-large-p2) ship with num_labels != 2
    in config.json, which breaks BertForQuestionAnswering's logits.split(1, dim=-1).
    """
    config = AutoConfig.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    config.num_labels = 2
    config.id2label = {0: "LABEL_0", 1: "LABEL_1"}
    config.label2id = {"LABEL_0": 0, "LABEL_1": 1}
    return config


def _load_qa_model(model_name_or_path, config=None, local_files_only: bool = False):
    """Load QA model preferring PyTorch SDPA (Flash/cuDNN fused attention) with safe fallback."""
    kwargs: Dict[str, Any] = {"local_files_only": local_files_only}
    if config is not None:
        kwargs["config"] = config
    try:
        return AutoModelForQuestionAnswering.from_pretrained(
            model_name_or_path, attn_implementation="sdpa", **kwargs
        )
    except (TypeError, ValueError):
        return AutoModelForQuestionAnswering.from_pretrained(model_name_or_path, **kwargs)


def load_pretrained_qa(model_name_or_path: str):
    """Load tokenizer & QA model from local path/cache first; download only if missing."""
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        print(f"[MODEL] Loading from local directory (no download): {local_dir}")
        tokenizer = AutoTokenizer.from_pretrained(local_dir, use_fast=True, local_files_only=True)
        config = _build_qa_config(local_dir, local_files_only=True)
        model = _load_qa_model(local_dir, config=config, local_files_only=True)
        return tokenizer, model

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, use_fast=True, local_files_only=True
        )
        config = _build_qa_config(model_name_or_path, local_files_only=True)
        model = _load_qa_model(model_name_or_path, config=config, local_files_only=True)
        print(f"[MODEL] Found in local Hugging Face cache (no download): {model_name_or_path}")
        return tokenizer, model
    except (OSError, ValueError, AttributeError):
        print(f"[MODEL] Not found locally; downloading from Hugging Face Hub: {model_name_or_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        config = _build_qa_config(model_name_or_path, local_files_only=False)
        model = _load_qa_model(model_name_or_path, config=config, local_files_only=False)
        return tokenizer, model


def resolve_amp_context(precision: str, device: torch.device):
    """Return (autocast_factory, grad_scaler_or_None, effective_precision)."""
    if device.type != "cuda":
        if precision != "32":
            print(f"[WARN] CUDA not available; falling back from precision={precision} to 32 (FP32).")
        return nullcontext, None, "32"

    if precision == "16":
        scaler = torch.amp.GradScaler("cuda")
        return lambda: torch.amp.autocast("cuda", dtype=torch.float16), scaler, "16"
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            print("[WARN] GPU does not support bf16; falling back to 32 (FP32).")
            return nullcontext, None, "32"
        return lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16), None, "bf16"
    return nullcontext, None, "32"


def _decode_batch(
    start_logits,
    end_logits,
    ids: List[str],
    context_offsets: List[Any],
    contexts: List[str],
    cls_indices: List[int],
    n_best_size: int,
    max_answer_length: int,
) -> List[Dict[str, Any]]:
    batch_preds: List[Dict[str, Any]] = []
    for i in range(len(ids)):
        decoded = decode_single_example(
            start_logits=start_logits[i],
            end_logits=end_logits[i],
            context_offsets=context_offsets[i],
            context=contexts[i],
            cls_index=cls_indices[i],
            n_best_size=n_best_size,
            max_answer_length=max_answer_length,
        )
        decoded["id"] = ids[i]
        batch_preds.append(decoded)
    return batch_preds


@torch.inference_mode()
def predict_raw(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp_ctx_factory,
    n_best_size: int = 20,
    max_answer_length: int = 50,
    decode_workers: int | None = None,
    orig_id_order: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Run GPU forward pass concurrently with CPU span decoding via ThreadPoolExecutor."""
    model.eval()
    workers = decode_workers if decode_workers is not None else min(4, os.cpu_count() or 1)
    futures = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)

            with amp_ctx_factory():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

            # Single fused GPU->CPU transfer for both start and end logits
            logits_np = (
                torch.stack((outputs.start_logits, outputs.end_logits), dim=0)
                .float()
                .cpu()
                .numpy()
            )

            futures.append(
                executor.submit(
                    _decode_batch,
                    logits_np[0],
                    logits_np[1],
                    batch["ids"],
                    batch["context_offsets"],
                    batch["contexts"],
                    batch["cls_indices"],
                    n_best_size,
                    max_answer_length,
                )
            )

        raw_preds: List[Dict[str, Any]] = []
        for fut in futures:
            raw_preds.extend(fut.result())

    if orig_id_order is not None:
        by_id = {item["id"]: item for item in raw_preds}
        raw_preds = [by_id[qid] for qid in orig_id_order if qid in by_id]

    return raw_preds


def _write_checkpoint_sync(
    model: torch.nn.Module,
    tokenizer,
    save_dir: Path,
    cpu_state_dict: Dict[str, torch.Tensor],
    threshold_payload: Dict[str, Any],
) -> None:
    model.save_pretrained(save_dir, state_dict=cpu_state_dict)
    tokenizer.save_pretrained(save_dir)
    save_json(threshold_payload, save_dir / "threshold_config.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune IndoBERT Large P2 for MRC")
    parser.add_argument("--model", type=str, default="indobenchmark/indobert-large-p2")
    parser.add_argument("--train_path", type=Path, required=True)
    parser.add_argument("--val_path", type=Path, required=True)
    parser.add_argument(
        "--gold_val_path",
        type=Path,
        default=None,
        help="Original validation JSONL for honest evaluation (default: --val_path)",
    )
    parser.add_argument("--model_save_dir", type=Path, required=True)
    parser.add_argument("--metrics_output", type=Path, required=True)

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_epoch", type=int, default=10)
    parser.add_argument("--precision", type=str, default="32", choices=["32", "16", "bf16"])

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--n_best_size", type=int, default=20)
    parser.add_argument("--max_answer_length", type=int, default=50)
    parser.add_argument("--early_stopping_patience", type=int, default=5, help="Default 5; 0 disables early stopping")
    parser.add_argument(
        "--early_stopping_min_delta",
        type=float,
        default=0.001,
        help="Minimum leaderboard score=(EM+F1)/2 gain to reset early stopping patience (default: 0.001)",
    )
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True)")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_ctx_factory, scaler, effective_precision = resolve_amp_context(args.precision, device)
    eval_batch_size = args.eval_batch_size or args.batch_size

    print(
        f"[FINETUNE] model={args.model} device={device} precision={effective_precision} "
        f"batch_size={args.batch_size} grad_accum={args.grad_accum_steps} "
        f"max_epoch={args.max_epoch} max_length={args.max_length} seed={args.seed}"
    )

    tokenizer, model = load_pretrained_qa(args.model)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    if args.compile and hasattr(torch, "compile"):
        print("[FINETUNE] Compiling model with torch.compile(dynamic=True)...")
        model = torch.compile(model, dynamic=True)

    train_records = load_jsonl(args.train_path)
    val_records = load_jsonl(args.val_path)
    gold_val_rows = read_reference(args.gold_val_path if args.gold_val_path else args.val_path)

    # Batched Rust tokenization runs multi-threaded; disable before DataLoader forks if num_workers > 0
    print(f"[FINETUNE] Tokenizing train ({len(train_records)}) and val ({len(val_records)}) with max_length={args.max_length} (no sliding window)...")
    train_ds = MRCDataset(train_records, tokenizer=tokenizer, max_length=args.max_length, is_train=True)
    val_ds = MRCDataset(val_records, tokenizer=tokenizer, max_length=args.max_length, is_train=False)
    if args.num_workers > 0:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    pad_mult = 8 if effective_precision in ("16", "bf16") else None
    dl_extra: Dict[str, Any] = {}
    if args.num_workers > 0:
        dl_extra["persistent_workers"] = True
        dl_extra["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=MRCCollator(pad_token_id=pad_id, is_train=True, pad_to_multiple_of=pad_mult),
        **dl_extra,
    )
    val_orig_ids = [r["id"] for r in val_records]
    val_sorted_ds = Subset(val_ds, sort_indices_by_length(val_ds))
    val_loader = DataLoader(
        val_sorted_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=MRCCollator(pad_token_id=pad_id, is_train=False, pad_to_multiple_of=pad_mult),
        **dl_extra,
    )

    # Optimizer with decoupled weight decay (no decay on bias / LayerNorm)
    no_decay = ["bias", "LayerNorm.weight"]
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(param_groups, lr=args.lr, fused=True)
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum_steps))
    total_steps = steps_per_epoch * args.max_epoch
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    args.model_save_dir.mkdir(parents=True, exist_ok=True)
    best_key: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
    best_es_score = -1.0
    best_epoch = 0
    best_threshold = 0.0
    best_val_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    no_improve_epochs = 0

    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_save_future = None

    try:
        for epoch in range(1, args.max_epoch + 1):
            t0 = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
            num_batches = 0
            log_interval = 25

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.max_epoch}", leave=True)
            for step, batch in enumerate(pbar, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)
                start_positions = batch["start_positions"].to(device, non_blocking=True)
                end_positions = batch["end_positions"].to(device, non_blocking=True)

                with amp_ctx_factory():
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        start_positions=start_positions,
                        end_positions=end_positions,
                    )
                    loss = outputs.loss / max(1, args.grad_accum_steps)

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Accumulate loss on GPU without forcing a CUDA sync every batch
                running_loss_gpu += outputs.loss.detach().float()
                num_batches += 1

                is_update_step = (step % args.grad_accum_steps == 0) or (step == len(train_loader))
                if is_update_step:
                    optimizer_stepped = True
                    if scaler is not None:
                        scale_before = scaler.get_scale()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer_stepped = scaler.get_scale() >= scale_before
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        optimizer.step()
                    if optimizer_stepped:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % log_interval == 0 or step == len(train_loader):
                    pbar.set_postfix(loss=f"{(running_loss_gpu / num_batches).item():.4f}")

            avg_train_loss = float((running_loss_gpu / max(1, num_batches)).item())

            # Validation + null threshold tuning (length-sorted batching, restored to original order)
            raw_val_preds = predict_raw(
                model=model,
                dataloader=val_loader,
                device=device,
                amp_ctx_factory=amp_ctx_factory,
                n_best_size=args.n_best_size,
                max_answer_length=args.max_answer_length,
                orig_id_order=val_orig_ids,
            )
            default_metrics = score_rows(
                gold_val_rows, apply_null_threshold(raw_val_preds, 0.0)
            )
            tuned_thr, tuned_metrics = tune_null_threshold(raw_val_preds, gold_val_rows)
            elapsed = time.time() - t0

            epoch_record = {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "elapsed_sec": round(elapsed, 2),
                "val_default_thr0": default_metrics,
                "val_tuned_threshold": tuned_thr,
                "val_tuned": tuned_metrics,
            }
            history.append(epoch_record)

            print(
                f"[EPOCH {epoch}/{args.max_epoch}] loss={avg_train_loss:.4f} "
                f"val_score(thr=0)={default_metrics['score']:.4f} "
                f"val_score(tuned={tuned_thr:.3f})={tuned_metrics['score']:.4f} "
                f"val_EM={tuned_metrics['exact_match']:.4f} "
                f"val_F1={tuned_metrics['token_f1']:.4f} time={elapsed:.1f}s"
            )

            cur_key = (
                tuned_metrics["score"],
                tuned_metrics["exact_match"],
                tuned_metrics["token_f1"],
            )
            if cur_key > best_key:
                best_key = cur_key
                best_epoch = epoch
                best_threshold = tuned_thr
                best_val_metrics = tuned_metrics

                if pending_save_future is not None:
                    pending_save_future.result()

                # Unwrap torch.compile wrapper so saved state_dict keys stay clean
                orig_model = getattr(model, "_orig_mod", model)
                cpu_state_dict = {k: v.detach().cpu() for k, v in orig_model.state_dict().items()}
                threshold_payload = {
                    "null_threshold": best_threshold,
                    "best_epoch": best_epoch,
                    "val_score": best_val_metrics["score"],
                    "val_exact_match": best_val_metrics["exact_match"],
                    "val_token_f1": best_val_metrics["token_f1"],
                    "max_length": args.max_length,
                    "n_best_size": args.n_best_size,
                    "max_answer_length": args.max_answer_length,
                }
                pending_save_future = save_executor.submit(
                    _write_checkpoint_sync,
                    orig_model,
                    tokenizer,
                    args.model_save_dir,
                    cpu_state_dict,
                    threshold_payload,
                )
                print(
                    f"[CHECKPOINT] Queued async save for new best model "
                    f"(score={best_key[0]:.4f}, EM={best_key[1]:.4f}, F1={best_key[2]:.4f}) -> {args.model_save_dir}"
                )

            score_gain = tuned_metrics["score"] - best_es_score
            if score_gain > args.early_stopping_min_delta:
                best_es_score = tuned_metrics["score"]
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if args.early_stopping_patience > 0 and no_improve_epochs >= args.early_stopping_patience:
                    print(
                        f"[EARLY STOP] No gain > {args.early_stopping_min_delta} for {no_improve_epochs} epochs. "
                        f"Stopping at epoch {epoch}."
                    )
                    break
    finally:
        if pending_save_future is not None:
            pending_save_future.result()
        save_executor.shutdown(wait=True)

    metrics_payload = {
        "model": args.model,
        "precision": effective_precision,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "max_epoch": args.max_epoch,
        "max_length": args.max_length,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_null_threshold": best_threshold,
        "best_val_metrics": best_val_metrics,
        "history": history,
    }
    save_json(metrics_payload, args.metrics_output)
    print(
        f"[FINETUNE] Finished. Best epoch={best_epoch}, "
        f"score={best_key[0]:.4f}, EM={best_key[1]:.4f}, F1={best_key[2]:.4f}"
    )


if __name__ == "__main__":
    main()
