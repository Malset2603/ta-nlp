#!/usr/bin/env python3
"""
Step 3: Inference, local EM/F1 evaluation (if gold answers exist), and Codabench CSV/ZIP export.
"""

import argparse
import json
import os

# Must be set before PyTorch/cuBLAS initializes for deterministic GEMM kernels
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer

from src.model.dataset import (
    MRCCollator,
    MRCDataset,
    compute_dataset_cache_path,
    load_or_build_mrc_dataset,
    sort_indices_by_length,
)
from src.model.finetune import (
    _load_qa_model,
    cleanup_distributed,
    init_distributed,
    predict_raw,
    resolve_amp_context,
    shard_records_by_length,
)
from src.model.postprocess import apply_null_threshold
from src.utils.io_utils import (
    export_submission,
    load_jsonl,
    make_torch_generator,
    save_json,
    save_jsonl,
    seed_worker,
    set_seed,
)
from src.utils.metrics import read_reference, score_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference and export submission for MRC")
    parser.add_argument("--model_dir", type=Path, required=True, help="Trained checkpoint directory")
    parser.add_argument("--infer_path", type=Path, required=True, help="JSONL file to run inference on")
    parser.add_argument(
        "--gold_path",
        type=Path,
        default=None,
        help="Optional original JSONL with gold answers for local evaluation",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--metrics_output", type=Path, required=True)

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--precision", type=str, default="32", choices=["32", "16", "bf16"])
    parser.add_argument(
        "--null_threshold",
        type=float,
        default=None,
        help="Override null_score_diff_threshold (default: load from threshold_config.json)",
    )
    parser.add_argument("--n_best_size", type=int, default=20)
    parser.add_argument("--max_answer_length", type=int, default=50)
    parser.add_argument("--csv_filename", type=str, default="predictions.csv")
    parser.add_argument("--zip_filename", type=str, default="submission.zip")
    parser.add_argument("--csv_columns", type=str, default="id,answer")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True)")
    parser.add_argument(
        "--no_deterministic",
        action="store_true",
        help="Disable strict GPU/cuBLAS/SDPA determinism for maximum throughput",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path(".cache/tokenized"),
        help="Directory for cached tokenized datasets (default: .cache/tokenized)",
    )
    parser.add_argument("--no_cache", action="store_true", help="Disable tokenized dataset disk caching")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_ddp, rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0
    deterministic = not args.no_deterministic

    try:
        set_seed(args.seed, deterministic=deterministic)
        amp_ctx_factory, _, effective_precision = resolve_amp_context(args.precision, device)

        thr_cfg_path = args.model_dir / "threshold_config.json"
        if args.null_threshold is not None:
            null_threshold = args.null_threshold
        elif thr_cfg_path.is_file():
            with open(thr_cfg_path, "r", encoding="utf-8") as f:
                thr_cfg = json.load(f)
            null_threshold = float(thr_cfg.get("null_threshold", 0.0))
        else:
            null_threshold = 0.0

        if is_main:
            print(
                f"[INFERENCE] model_dir={args.model_dir} infer_path={args.infer_path} "
                f"device={device} ddp={is_ddp} world_size={world_size} "
                f"precision={effective_precision} batch_size={args.batch_size} "
                f"null_threshold={null_threshold:.4f}"
            )

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
        model = _load_qa_model(args.model_dir, local_files_only=True)
        model.to(device)
        if args.compile and hasattr(torch, "compile"):
            if is_main:
                print("[INFERENCE] Compiling model with torch.compile(dynamic=True)...")
            model = torch.compile(model, dynamic=True)

        infer_records = load_jsonl(args.infer_path)
        infer_orig_ids = [r["id"] for r in infer_records]
        infer_rank_records = shard_records_by_length(infer_records, rank=rank, world_size=world_size)

        if len(infer_rank_records) > 0:
            infer_cache_path = (
                None
                if args.no_cache
                else compute_dataset_cache_path(
                    args.cache_dir,
                    args.infer_path,
                    str(args.model_dir),
                    args.max_length,
                    is_train=False,
                    rank=rank,
                    world_size=world_size,
                )
            )
            infer_ds = load_or_build_mrc_dataset(
                infer_rank_records,
                tokenizer=tokenizer,
                max_length=args.max_length,
                is_train=False,
                cache_path=infer_cache_path,
            )
            if args.num_workers > 0:
                os.environ["TOKENIZERS_PARALLELISM"] = "false"

            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            pad_mult = 8 if effective_precision in ("16", "bf16") else None
            dl_extra: Dict[str, Any] = {}
            if args.num_workers > 0:
                dl_extra["prefetch_factor"] = 2

            infer_sorted_ds = Subset(infer_ds, sort_indices_by_length(infer_ds))
            infer_loader = DataLoader(
                infer_sorted_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                collate_fn=MRCCollator(pad_token_id=pad_id, is_train=False, pad_to_multiple_of=pad_mult),
                worker_init_fn=seed_worker,
                generator=make_torch_generator(args.seed + rank),
                **dl_extra,
            )

            local_raw_preds = predict_raw(
                model=model,
                dataloader=infer_loader,
                device=device,
                amp_ctx_factory=amp_ctx_factory,
                n_best_size=args.n_best_size,
                max_answer_length=args.max_answer_length,
                orig_id_order=None if is_ddp else infer_orig_ids,
                disable_tqdm=not is_main,
                world_size=world_size,
            )
        else:
            local_raw_preds = []

        if is_ddp:
            gathered_preds: Optional[List[Any]] = [None] * world_size if is_main else None
            dist.gather_object(local_raw_preds, gathered_preds, dst=0)
            if is_main and gathered_preds is not None:
                merged = [item for shard in gathered_preds if shard for item in shard]
                by_id = {item["id"]: item for item in merged}
                raw_preds = [by_id[qid] for qid in infer_orig_ids if qid in by_id]
            else:
                raw_preds = []
        else:
            raw_preds = local_raw_preds

        if is_main:
            pred_map = apply_null_threshold(raw_preds, null_threshold)

            # Save detailed predictions JSONL
            detailed_preds: List[Dict[str, Any]] = []
            empty_count = 0
            for item in raw_preds:
                final_ans = pred_map[item["id"]]
                if final_ans == "":
                    empty_count += 1
                detailed_preds.append(
                    {
                        "id": item["id"],
                        "prediction": final_ans,
                        "best_span_text": item["best_text"],
                        "score_diff": item["score_diff"],
                        "null_score": item["null_score"],
                        "best_span_score": item["best_span_score"],
                    }
                )

            args.output_dir.mkdir(parents=True, exist_ok=True)
            preds_jsonl_path = args.output_dir / "predictions.jsonl"

            cols = [c.strip() for c in args.csv_columns.split(",") if c.strip()]
            if len(cols) != 2:
                raise ValueError("--csv_columns must have exactly two comma-separated column names, e.g. 'id,answer'")

            eval_path = args.gold_path if args.gold_path else args.infer_path
            eval_records = load_jsonl(eval_path)
            has_gold = bool(eval_records and any("answers" in r for r in eval_records))

            # Run independent post-inference I/O (JSONL, CSV+ZIP) and local EM/F1 evaluation concurrently
            with ThreadPoolExecutor(max_workers=3) as executor:
                fut_jsonl = executor.submit(save_jsonl, detailed_preds, preds_jsonl_path)
                fut_sub = executor.submit(
                    export_submission,
                    detailed_preds,
                    args.output_dir,
                    args.csv_filename,
                    args.zip_filename,
                    (cols[0], cols[1]),
                )
                fut_eval = (
                    executor.submit(lambda: score_rows(read_reference(eval_path), pred_map))
                    if has_gold
                    else None
                )

                fut_jsonl.result()
                csv_path, zip_path = fut_sub.result()
                eval_metrics = fut_eval.result() if fut_eval is not None else None

            metrics_payload: Dict[str, Any] = {
                "model_dir": str(args.model_dir),
                "infer_path": str(args.infer_path),
                "world_size": world_size,
                "num_predictions": len(detailed_preds),
                "num_empty_predictions": empty_count,
                "empty_ratio": (empty_count / len(detailed_preds)) if detailed_preds else 0.0,
                "null_threshold": null_threshold,
                "predictions_jsonl": str(preds_jsonl_path),
                "submission_csv": str(csv_path),
                "submission_zip": str(zip_path),
            }

            if eval_metrics is not None:
                metrics_payload["evaluation"] = eval_metrics
                print(
                    f"[INFERENCE EVAL] Score={eval_metrics['score']:.4f} "
                    f"EM={eval_metrics['exact_match']:.4f} "
                    f"F1={eval_metrics['token_f1']:.4f} "
                    f"(has_ans EM={eval_metrics['has_ans_exact_match']:.4f}, "
                    f"has_ans F1={eval_metrics['has_ans_token_f1']:.4f}, "
                    f"no_ans EM={eval_metrics['no_ans_exact_match']:.4f})"
                )

            save_json(metrics_payload, args.metrics_output)
            print(f"[INFERENCE] Exported CSV -> {csv_path}")
            print(f"[INFERENCE] Exported ZIP -> {zip_path}")
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
