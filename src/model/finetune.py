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

# Must be set before PyTorch/cuBLAS initializes for deterministic GEMM kernels
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.model.dataset import (
    DistributedLengthBucketSampler,
    MRCCollator,
    MRCDataset,
    compute_dataset_cache_path,
    load_or_build_mrc_dataset,
    sort_indices_by_length,
)
from src.model.postprocess import (
    apply_null_threshold,
    decode_single_example,
    tune_null_threshold,
)
from src.utils.io_utils import (
    load_jsonl,
    make_torch_generator,
    save_json,
    seed_worker,
    set_seed,
)
from src.utils.metrics import read_reference, score_rows


def init_distributed() -> Tuple[bool, int, int, int, torch.device]:
    """Initialize torch.distributed when launched via torchrun; otherwise single-device."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Prevent CPU thread oversubscription across co-located DDP ranks
        per_rank_threads = max(1, (os.cpu_count() or 1) // max(1, world_size))
        os.environ.setdefault("OMP_NUM_THREADS", str(per_rank_threads))
        os.environ.setdefault("RAYON_NUM_THREADS", str(per_rank_threads))
        torch.set_num_threads(per_rank_threads)

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        return True, rank, local_rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def shard_records_by_length(
    records: List[Dict[str, Any]], rank: int, world_size: int
) -> List[Dict[str, Any]]:
    """Pre-shard records round-robin by approximate text length before tokenization.

    Avoids redundant tokenization across all DDP ranks while keeping sequence lengths balanced.
    """
    if world_size <= 1:
        return records
    indexed = sorted(
        range(len(records)),
        key=lambda i: len(records[i].get("question") or "") + len(records[i].get("context") or ""),
        reverse=True,
    )
    return [records[i] for i in indexed[rank::world_size]]


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DistributedDataParallel and/or torch.compile wrappers."""
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        if hasattr(model, "module"):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
    return model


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


def _decode_batch_async(
    ready_event: Optional[torch.cuda.Event],
    logits_cpu: torch.Tensor,
    ids: List[str],
    context_offsets: List[Any],
    contexts: List[str],
    cls_indices: List[int],
    n_best_size: int,
    max_answer_length: int,
) -> List[Dict[str, Any]]:
    if ready_event is not None:
        ready_event.synchronize()
    logits_np = logits_cpu.numpy()
    return _decode_batch(
        start_logits=logits_np[0],
        end_logits=logits_np[1],
        ids=ids,
        context_offsets=context_offsets,
        contexts=contexts,
        cls_indices=cls_indices,
        n_best_size=n_best_size,
        max_answer_length=max_answer_length,
    )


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
    disable_tqdm: bool = False,
    world_size: int = 1,
) -> List[Dict[str, Any]]:
    """Overlap GPU forward pass, async DMA GPU->CPU copy, and CPU span decoding."""
    model.eval()
    if decode_workers is not None:
        workers = decode_workers
    else:
        workers = max(1, min(4, (os.cpu_count() or 1) // max(1, world_size)))
    futures = []
    use_async_dma = device.type == "cuda"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for batch in tqdm(dataloader, desc="Evaluating", leave=False, disable=disable_tqdm):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)

            with amp_ctx_factory():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

            # Single fused GPU->CPU transfer overlapped with next-batch GPU forward via CUDA event
            logits_gpu = torch.stack((outputs.start_logits, outputs.end_logits), dim=0).float()
            if use_async_dma:
                logits_cpu = torch.empty(logits_gpu.shape, dtype=torch.float32, pin_memory=True)
                logits_cpu.copy_(logits_gpu, non_blocking=True)
                ready_event: Optional[torch.cuda.Event] = torch.cuda.Event()
                ready_event.record()
            else:
                logits_cpu = logits_gpu.cpu()
                ready_event = None

            futures.append(
                executor.submit(
                    _decode_batch_async,
                    ready_event,
                    logits_cpu,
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


class CUDAPrefetcher:
    """Overlap Host->Device batch transfers with GPU compute on a dedicated CUDA stream."""

    def __init__(self, loader: DataLoader, device: torch.device) -> None:
        self.loader = loader
        self.device = device
        self.use_cuda = device.type == "cuda"
        self.stream = torch.cuda.Stream(device=device) if self.use_cuda else None

    def __len__(self) -> int:
        return len(self.loader)

    def _move_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        return {
            k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def __iter__(self):
        if not self.use_cuda or self.stream is None:
            for batch in self.loader:
                yield self._move_batch(batch)
            return

        data_iter = iter(self.loader)

        def _preload() -> Optional[Dict[str, Any]]:
            try:
                raw = next(data_iter)
            except StopIteration:
                return None
            with torch.cuda.stream(self.stream):
                return self._move_batch(raw)

        next_batch = _preload()
        while next_batch is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_stream(self.stream)
            batch = next_batch
            for v in batch.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur_stream)
            next_batch = _preload()
            yield batch


def _write_checkpoint_sync(
    model: torch.nn.Module,
    tokenizer,
    save_dir: Path,
    cpu_state_dict: Dict[str, torch.Tensor],
    threshold_payload: Dict[str, Any],
) -> None:
    try:
        model.save_pretrained(save_dir, state_dict=cpu_state_dict, safe_serialization=True)
    except TypeError:
        model.save_pretrained(save_dir, state_dict=cpu_state_dict)
    tokenizer.save_pretrained(save_dir)
    save_json(threshold_payload, save_dir / "threshold_config.json")


def _write_resume_checkpoint_sync(resume_path: Path, payload: Dict[str, Any]) -> None:
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resume_path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, resume_path)


def _copy_state_dict_to_cpu(
    state_dict: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    if device.type != "cuda":
        return {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in state_dict.items()
        }
    out: Dict[str, Any] = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            if v.device.type == "cuda":
                out[k] = torch.empty(v.shape, dtype=v.dtype, pin_memory=True).copy_(
                    v.detach(), non_blocking=True
                )
            else:
                out[k] = v.detach().clone()
        else:
            out[k] = v
    torch.cuda.synchronize(device)
    return out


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
    parser.add_argument(
        "--no_deterministic",
        action="store_true",
        help="Disable strict GPU/cuBLAS/SDPA determinism for maximum throughput (enables Flash/MemEfficient SDPA)",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path(".cache/tokenized"),
        help="Directory for cached tokenized datasets (default: .cache/tokenized)",
    )
    parser.add_argument("--no_cache", action="store_true", help="Disable tokenized dataset disk caching")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Save per-epoch resumable state (last_checkpoint.pt) and resume from it if present",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_ddp, rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0
    deterministic = not args.no_deterministic

    try:
        set_seed(args.seed, deterministic=deterministic)
        amp_ctx_factory, scaler, effective_precision = resolve_amp_context(args.precision, device)
        eval_batch_size = args.eval_batch_size or args.batch_size
        global_batch_size = args.batch_size * max(1, args.grad_accum_steps) * world_size

        if is_main:
            print(
                f"[FINETUNE] model={args.model} device={device} ddp={is_ddp} world_size={world_size} "
                f"precision={effective_precision} deterministic={deterministic} "
                f"batch_size={args.batch_size} grad_accum={args.grad_accum_steps} "
                f"global_batch_size={global_batch_size} max_epoch={args.max_epoch} "
                f"max_length={args.max_length} seed={args.seed}"
            )

        # Rank 0 downloads/populates HF cache first to avoid multi-process race conditions
        if is_ddp:
            if is_main:
                tokenizer, model = load_pretrained_qa(args.model)
            dist.barrier()
            if not is_main:
                tokenizer, model = load_pretrained_qa(args.model)
        else:
            tokenizer, model = load_pretrained_qa(args.model)

        if args.gradient_checkpointing:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()

        model.to(device)
        if args.compile and hasattr(torch, "compile"):
            if is_main:
                print("[FINETUNE] Compiling model with torch.compile(dynamic=True)...")
            model = torch.compile(model, dynamic=True)

        if is_ddp:
            ddp_kwargs: Dict[str, Any] = {
                "find_unused_parameters": False,
                "gradient_as_bucket_view": True,
                "broadcast_buffers": False,
                # static_graph optimizes bucket overlap; keep disabled when grad_accum > 1 uses no_sync()
                "static_graph": args.grad_accum_steps <= 1,
            }
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [local_rank]
                ddp_kwargs["output_device"] = local_rank
            model = DistributedDataParallel(model, **ddp_kwargs)

        train_records = load_jsonl(args.train_path)
        val_records = load_jsonl(args.val_path)
        gold_val_rows = read_reference(args.gold_val_path if args.gold_val_path else args.val_path) if is_main else None

        # Pre-shard validation records before tokenization so each DDP rank tokenizes only 1/world_size
        val_orig_ids = [r["id"] for r in val_records]
        val_rank_records = shard_records_by_length(val_records, rank=rank, world_size=world_size)

        train_cache_path = (
            None
            if args.no_cache
            else compute_dataset_cache_path(
                args.cache_dir, args.train_path, args.model, args.max_length, is_train=True
            )
        )
        val_cache_path = (
            None
            if args.no_cache
            else compute_dataset_cache_path(
                args.cache_dir,
                args.val_path,
                args.model,
                args.max_length,
                is_train=False,
                rank=rank,
                world_size=world_size,
            )
        )

        # Rank 0 builds & caches train tokenization first so other DDP ranks load from disk cache
        if is_main:
            print(
                f"[FINETUNE] Preparing train ({len(train_records)}) and val shard ({len(val_rank_records)}/{len(val_records)}) "
                f"with max_length={args.max_length} (cache={'off' if args.no_cache else str(args.cache_dir)})..."
            )
        if is_ddp and train_cache_path is not None:
            if is_main:
                train_ds = load_or_build_mrc_dataset(
                    train_records, tokenizer=tokenizer, max_length=args.max_length, is_train=True, cache_path=train_cache_path
                )
            dist.barrier()
            if not is_main:
                train_ds = load_or_build_mrc_dataset(
                    train_records, tokenizer=tokenizer, max_length=args.max_length, is_train=True, cache_path=train_cache_path
                )
        else:
            train_ds = load_or_build_mrc_dataset(
                train_records, tokenizer=tokenizer, max_length=args.max_length, is_train=True, cache_path=train_cache_path
            )

        val_ds = load_or_build_mrc_dataset(
            val_rank_records, tokenizer=tokenizer, max_length=args.max_length, is_train=False, cache_path=val_cache_path
        )
        if args.num_workers > 0:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        pad_mult = 8 if effective_precision in ("16", "bf16") else None
        train_dl_extra: Dict[str, Any] = {}
        val_dl_extra: Dict[str, Any] = {}
        if args.num_workers > 0:
            train_dl_extra["persistent_workers"] = True
            train_dl_extra["prefetch_factor"] = 2
            val_dl_extra["prefetch_factor"] = 2

        train_sampler = DistributedLengthBucketSampler(
            train_ds,
            batch_size=args.batch_size,
            num_replicas=world_size,
            rank=rank,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=MRCCollator(pad_token_id=pad_id, is_train=True, pad_to_multiple_of=pad_mult),
            worker_init_fn=seed_worker,
            generator=make_torch_generator(args.seed + rank),
            **train_dl_extra,
        )

        val_sorted_ds = Subset(val_ds, sort_indices_by_length(val_ds))
        val_loader = DataLoader(
            val_sorted_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=MRCCollator(pad_token_id=pad_id, is_train=False, pad_to_multiple_of=pad_mult),
            worker_init_fn=seed_worker,
            generator=make_torch_generator(args.seed + rank),
            **val_dl_extra,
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

        if is_main:
            args.model_save_dir.mkdir(parents=True, exist_ok=True)
        resume_ckpt_path = args.model_save_dir.parent / "last_checkpoint.pt"
        start_epoch = 1
        best_key: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
        best_es_score = -1.0
        best_epoch = 0
        best_threshold = 0.0
        best_val_metrics: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = []
        no_improve_epochs = 0

        if args.resume and resume_ckpt_path.is_file():
            ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            _unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scaler is not None and ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_key = tuple(ckpt.get("best_key", best_key))
            best_es_score = float(ckpt.get("best_es_score", best_es_score))
            best_epoch = int(ckpt.get("best_epoch", best_epoch))
            best_threshold = float(ckpt.get("best_threshold", best_threshold))
            best_val_metrics = ckpt.get("best_val_metrics", best_val_metrics)
            history = ckpt.get("history", history)
            no_improve_epochs = int(ckpt.get("no_improve_epochs", no_improve_epochs))
            if is_main:
                print(
                    f"[RESUME] Loaded {resume_ckpt_path} (last completed epoch={ckpt['epoch']}, "
                    f"resuming at epoch {start_epoch}/{args.max_epoch}, best_score={best_key[0]:.4f})"
                )

        save_executor = ThreadPoolExecutor(max_workers=1) if is_main else None
        pending_save_future = None
        pending_resume_future = None

        try:
            for epoch in range(start_epoch, args.max_epoch + 1):
                train_sampler.set_epoch(epoch)

                t0 = time.time()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                running_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                num_batches = 0
                log_interval = 25

                prefetcher = CUDAPrefetcher(train_loader, device)
                pbar = tqdm(
                    prefetcher,
                    total=len(train_loader),
                    desc=f"Epoch {epoch}/{args.max_epoch}",
                    leave=True,
                    disable=not is_main,
                )
                for step, batch in enumerate(pbar, start=1):
                    input_ids = batch["input_ids"]
                    attention_mask = batch["attention_mask"]
                    token_type_ids = batch["token_type_ids"]
                    start_positions = batch["start_positions"]
                    end_positions = batch["end_positions"]

                    is_update_step = (step % args.grad_accum_steps == 0) or (step == len(train_loader))
                    sync_ctx = model.no_sync if (is_ddp and not is_update_step) else nullcontext

                    with sync_ctx():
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

                    if is_main and (step % log_interval == 0 or step == len(train_loader)):
                        pbar.set_postfix(loss=f"{(running_loss_gpu / num_batches).item():.4f}")

                if is_ddp:
                    loss_stats = torch.tensor(
                        [running_loss_gpu.item(), float(num_batches)],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(loss_stats, op=dist.ReduceOp.SUM)
                    avg_train_loss = float(loss_stats[0].item() / max(1.0, loss_stats[1].item()))
                else:
                    avg_train_loss = float((running_loss_gpu / max(1, num_batches)).item())

                # Distributed validation + null threshold tuning on rank 0
                if len(val_ds) > 0:
                    local_val_preds = predict_raw(
                        model=model,
                        dataloader=val_loader,
                        device=device,
                        amp_ctx_factory=amp_ctx_factory,
                        n_best_size=args.n_best_size,
                        max_answer_length=args.max_answer_length,
                        orig_id_order=None if is_ddp else val_orig_ids,
                        disable_tqdm=not is_main,
                        world_size=world_size,
                    )
                else:
                    local_val_preds = []

                if is_ddp:
                    gathered_preds: Optional[List[Optional[List[Dict[str, Any]]]]] = (
                        [None] * world_size if is_main else None
                    )
                    dist.gather_object(local_val_preds, gathered_preds, dst=0)
                    if is_main and gathered_preds is not None:
                        merged = [item for shard in gathered_preds if shard for item in shard]
                        by_id = {item["id"]: item for item in merged}
                        raw_val_preds = [by_id[qid] for qid in val_orig_ids if qid in by_id]
                    else:
                        raw_val_preds = []
                else:
                    raw_val_preds = local_val_preds

                should_stop = False
                need_checkpoint = False
                if is_main:
                    with ThreadPoolExecutor(max_workers=2) as eval_pool:
                        fut_default = eval_pool.submit(
                            score_rows,
                            gold_val_rows,
                            apply_null_threshold(raw_val_preds, 0.0),
                        )
                        fut_tuned = eval_pool.submit(
                            tune_null_threshold,
                            raw_val_preds,
                            gold_val_rows,
                        )
                        default_metrics = fut_default.result()
                        tuned_thr, tuned_metrics = fut_tuned.result()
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
                        need_checkpoint = True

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
                            should_stop = True

                # Broadcast early-stopping decision BEFORE checkpoint copy so other ranks don't idle
                if is_ddp:
                    stop_tensor = torch.tensor([1 if should_stop else 0], device=device, dtype=torch.int32)
                    dist.broadcast(stop_tensor, src=0)
                    should_stop = bool(stop_tensor.item())

                if is_main and (need_checkpoint or args.resume):
                    orig_model = _unwrap_model(model)
                    cpu_state_dict = _copy_state_dict_to_cpu(orig_model.state_dict(), device)

                    if need_checkpoint:
                        if pending_save_future is not None:
                            pending_save_future.result()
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

                    if args.resume:
                        if pending_resume_future is not None:
                            pending_resume_future.result()
                        resume_payload = {
                            "epoch": epoch,
                            "model_state_dict": cpu_state_dict,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                            "best_key": list(best_key),
                            "best_es_score": best_es_score,
                            "best_epoch": best_epoch,
                            "best_threshold": best_threshold,
                            "best_val_metrics": best_val_metrics,
                            "history": history,
                            "no_improve_epochs": no_improve_epochs,
                        }
                        pending_resume_future = save_executor.submit(
                            _write_resume_checkpoint_sync,
                            resume_ckpt_path,
                            resume_payload,
                        )

                if should_stop:
                    break
        finally:
            if pending_save_future is not None:
                pending_save_future.result()
            if pending_resume_future is not None:
                pending_resume_future.result()
            if save_executor is not None:
                save_executor.shutdown(wait=True)

        if is_main:
            metrics_payload = {
                "model": args.model,
                "precision": effective_precision,
                "world_size": world_size,
                "batch_size": args.batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "global_batch_size": global_batch_size,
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
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
