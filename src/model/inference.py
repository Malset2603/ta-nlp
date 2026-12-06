#!/usr/bin/env python3
"""
Step 3: Inference, local EM/F1 evaluation (if gold answers exist), and Codabench CSV/ZIP export.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.model.dataset import MRCCollator, MRCDataset
from src.model.finetune import predict_raw, resolve_amp_context
from src.model.postprocess import apply_null_threshold
from src.utils.io_utils import export_submission, load_jsonl, save_json, save_jsonl, set_seed
from src.utils.metrics import evaluate_predictions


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
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    print(
        f"[INFERENCE] model_dir={args.model_dir} infer_path={args.infer_path} "
        f"device={device} precision={effective_precision} batch_size={args.batch_size} "
        f"null_threshold={null_threshold:.4f}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir, local_files_only=True)
    model.to(device)

    infer_records = load_jsonl(args.infer_path)
    infer_ds = MRCDataset(infer_records, tokenizer=tokenizer, max_length=args.max_length, is_train=False)
    if args.num_workers > 0:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    dl_extra: Dict[str, Any] = {}
    if args.num_workers > 0:
        dl_extra["persistent_workers"] = True
        dl_extra["prefetch_factor"] = 2

    infer_loader = DataLoader(
        infer_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=MRCCollator(pad_token_id=pad_id, is_train=False),
        **dl_extra,
    )

    raw_preds = predict_raw(
        model=model,
        dataloader=infer_loader,
        device=device,
        amp_ctx_factory=amp_ctx_factory,
        n_best_size=args.n_best_size,
        max_answer_length=args.max_answer_length,
    )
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
    save_jsonl(detailed_preds, preds_jsonl_path)

    cols = [c.strip() for c in args.csv_columns.split(",") if c.strip()]
    if len(cols) != 2:
        raise ValueError("--csv_columns must have exactly two comma-separated column names, e.g. 'id,answer'")
    csv_path, zip_path = export_submission(
        predictions=detailed_preds,
        output_dir=args.output_dir,
        csv_filename=args.csv_filename,
        zip_filename=args.zip_filename,
        csv_columns=(cols[0], cols[1]),
    )

    metrics_payload: Dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "infer_path": str(args.infer_path),
        "num_predictions": len(detailed_preds),
        "num_empty_predictions": empty_count,
        "empty_ratio": (empty_count / len(detailed_preds)) if detailed_preds else 0.0,
        "null_threshold": null_threshold,
        "predictions_jsonl": str(preds_jsonl_path),
        "submission_csv": str(csv_path),
        "submission_zip": str(zip_path),
    }

    # Evaluate locally if gold answers are available
    eval_records = load_jsonl(args.gold_path) if args.gold_path else infer_records
    if eval_records and any("answers" in r for r in eval_records):
        eval_metrics = evaluate_predictions(eval_records, pred_map)
        metrics_payload["evaluation"] = eval_metrics
        print(
            f"[INFERENCE EVAL] EM={eval_metrics['exact_match']:.4f} "
            f"F1={eval_metrics['f1']:.4f} "
            f"(has_ans EM={eval_metrics['has_ans_em']:.4f}, no_ans EM={eval_metrics['no_ans_em']:.4f})"
        )

    save_json(metrics_payload, args.metrics_output)
    print(f"[INFERENCE] Exported CSV -> {csv_path}")
    print(f"[INFERENCE] Exported ZIP -> {zip_path}")


if __name__ == "__main__":
    main()
