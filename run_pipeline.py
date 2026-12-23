#!/usr/bin/env python3
"""
Single-door pipeline orchestrator for Indonesian Extractive MRC (Proyek Akhir NLP).

Supports two run modes:
  - plm       : End-to-end IndoBERT Large P2 (finetune -> inference)
  - tfidf_plm : Pipeline TF-IDF sentence retrieval -> IndoBERT Large P2 (tfidf -> finetune -> inference)

Steps:
  1 / tfidf     : TF-IDF sentence retrieval (only active in --mode tfidf_plm)
  2 / finetune  : Fine-tune IndoBERT Large P2 (max_length=512, built-in tokenizer, no sliding window)
  3 / inference : Run inference, compute local EM & Token-level F1 (if gold exists), export CSV & ZIP

Examples:
  # End-to-end IndoBERT Large P2 (default: precision=32, batch_size=32, max_epoch=10, step=all)
  python run_pipeline.py --mode plm --exp indobert-e2e

  # Pipeline TF-IDF + IndoBERT Large P2 with FP16 and gradient checkpointing
  python run_pipeline.py --mode tfidf_plm --exp indobert-tfidf --precision 16 --batch_size 16 --grad_accum_steps 2 --gradient_checkpointing

  # Only run inference on an existing checkpoint
  python run_pipeline.py --mode plm --exp indobert-e2e --step inference

  # Preview all commands without executing
  python run_pipeline.py --mode tfidf_plm --exp test-dry --dry_run
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set


STEP_ALIASES: Dict[str, int] = {
    "1": 1,
    "tfidf": 1,
    "retrieval": 1,
    "2": 2,
    "finetune": 2,
    "train": 2,
    "3": 3,
    "inference": 3,
    "infer": 3,
    "eval": 3,
}


def run_cmd(cmd: List[str], dry_run: bool = False, deterministic: bool = True) -> int:
    print(f"\n[RUN] {' '.join(cmd)}")
    if dry_run:
        return 0
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "true")
    if deterministic:
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    cwd = os.getcwd()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{cwd}{os.pathsep}{existing_pp}" if existing_pp else cwd
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(
            f"[ERROR] command failed with exit code {result.returncode}: {' '.join(cmd)}",
            file=sys.stderr,
        )
        sys.exit(result.returncode)
    return result.returncode


def parse_steps(step_str: str) -> Set[int]:
    cleaned = step_str.strip().lower()
    if cleaned == "all":
        return {1, 2, 3}
    steps: Set[int] = set()
    for token in cleaned.split(","):
        tok = token.strip()
        if not tok:
            continue
        if tok not in STEP_ALIASES:
            valid = ", ".join(sorted(STEP_ALIASES.keys()))
            raise argparse.ArgumentTypeError(
                f"Invalid --step '{tok}'. Use 'all' or comma-separated values from: {valid}"
            )
        steps.add(STEP_ALIASES[tok])
    if not steps:
        raise argparse.ArgumentTypeError("--step must select at least one step")
    return steps


def parse_seeds(seeds_str: str) -> List[int]:
    try:
        seeds = [int(s.strip()) for s in str(seeds_str).split(",") if s.strip() != ""]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--seed must be a single int (e.g. 42) or comma-separated ints (e.g. 0,1,2)"
        )
    if not seeds:
        raise argparse.ArgumentTypeError("--seed must contain at least one int")
    seen = set()
    out = []
    for s in seeds:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _mean_std(vals: List[float]):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def _agg_dicts(dicts: List[dict]):
    keys = set().union(*[d.keys() for d in dicts])
    mean_d, std_d = {}, {}
    for k in keys:
        vals = [d[k] for d in dicts if k in d]
        if len(vals) != len(dicts):
            mean_d[k] = vals[0] if vals else None
            std_d[k] = vals[0] if vals else None
        elif all(isinstance(v, bool) for v in vals):
            mean_d[k] = vals[0]
            std_d[k] = vals[0]
        elif all(isinstance(v, (int, float)) for v in vals):
            m, s = _mean_std([float(v) for v in vals])
            mean_d[k] = m
            std_d[k] = s
        elif all(isinstance(v, dict) for v in vals):
            m, s = _agg_dicts(vals)
            mean_d[k] = m
            std_d[k] = s
        else:
            mean_d[k] = vals[0]
            std_d[k] = vals[0]
    return mean_d, std_d


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-door MRC pipeline orchestrator (IndoBERT Large P2: PLM vs TF-IDF + PLM)"
    )

    # Core run mode & experiment identity
    parser.add_argument(
        "--mode",
        type=str,
        default="plm",
        choices=["plm", "tfidf_plm"],
        help="Run type: 'plm' (end-to-end IndoBERT) or 'tfidf_plm' (TF-IDF retrieval + IndoBERT)",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Experiment name (default: indobert-large-p2-{mode})",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: outputs/{exp})",
    )

    # Required flags with specified defaults
    parser.add_argument(
        "--precision",
        "--fp",
        dest="precision",
        type=str,
        default="32",
        choices=["32", "16", "bf16"],
        help="Floating point precision: 32 (FP32, default), 16 (FP16), bf16 (BF16)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size (default: 32)",
    )
    parser.add_argument(
        "--max_epoch",
        "--epoch",
        dest="max_epoch",
        type=int,
        default=10,
        help="Maximum training epochs (default: 10)",
    )
    parser.add_argument(
        "--step",
        "--steps",
        dest="step",
        type=str,
        default="all",
        help="Steps to run: 'all' (default) or comma-separated from {1/tfidf, 2/finetune, 3/inference}",
    )

    # Model & tokenization configuration (IndoBERT Large P2, max_length=512, no sliding window)
    parser.add_argument(
        "--model",
        type=str,
        default="indobenchmark/indobert-large-p2",
        help="Hugging Face model identifier (default: indobenchmark/indobert-large-p2)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum token length without sliding window (default: 512)",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Evaluation/inference batch size (default: same as --batch_size)",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1)",
    )
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Linear warmup ratio (default: 0.1)")
    parser.add_argument("--n_best_size", type=int, default=20, help="Top-N logits for span decoding")
    parser.add_argument("--max_answer_length", type=int, default=50, help="Maximum answer span tokens")
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=5,
        help="Early stopping patience in epochs (default: 5; 0 = disabled)",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        type=float,
        default=0.001,
        help="Minimum EM/F1 gain to reset early stopping patience (default: 0.001)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce GPU VRAM usage",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile(dynamic=True) for fused Inductor/Triton kernels",
    )
    parser.add_argument(
        "--no_deterministic",
        action="store_true",
        help="Disable strict GPU/cuBLAS/SDPA determinism for higher throughput (enables Flash/MemEfficient SDPA)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Save per-epoch resumable state (last_checkpoint.pt) and resume from it if present",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path(".cache/tokenized"),
        help="Directory for cached tokenized datasets (default: .cache/tokenized)",
    )
    parser.add_argument(
        "--no_cache",
        action="store_true",
        help="Disable tokenized dataset disk caching",
    )
    parser.add_argument(
        "--model_checkpoint",
        type=Path,
        default=None,
        help="Existing checkpoint directory to reuse in inference step",
    )
    parser.add_argument(
        "--null_threshold",
        type=float,
        default=None,
        help="Optional manual null_score_diff_threshold override for inference",
    )

    # TF-IDF options (used when --mode tfidf_plm)
    parser.add_argument(
        "--tfidf_top_k",
        type=int,
        default=3,
        help="Number of top sentences retrieved per passage by TF-IDF (default: 3)",
    )
    parser.add_argument(
        "--tfidf_ngram_max",
        type=int,
        default=2,
        help="Maximum n-gram size for TF-IDF vectorizer (default: 2)",
    )

    # Dataset & submission paths
    parser.add_argument("--train_path", type=Path, default=Path("dataset/train.jsonl"))
    parser.add_argument("--val_path", type=Path, default=Path("dataset/validation.jsonl"))
    parser.add_argument(
        "--infer_path",
        type=Path,
        default=None,
        help="Target JSONL for inference (default: --val_path)",
    )
    parser.add_argument("--csv_filename", type=str, default="predictions.csv")
    parser.add_argument("--zip_filename", type=str, default="submission.zip")
    parser.add_argument(
        "--csv_columns",
        type=str,
        default="id,answer",
        help="Two comma-separated CSV header names matching SCELE format (default: id,answer)",
    )

    # Execution controls
    parser.add_argument(
        "--nproc",
        "--num_gpus",
        dest="nproc",
        type=int,
        default=1,
        help="Number of DDP processes/GPUs for fine-tuning and inference via torchrun (default: 1 = single GPU/CPU)",
    )
    parser.add_argument(
        "--seed",
        type=parse_seeds,
        default=[42],
        help="Random seed(s): single int (42) or comma-separated (0,1,2)",
    )
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker processes (default: 2)")
    parser.add_argument("--dry_run", action="store_true", help="Preview commands without executing")

    args = parser.parse_args()
    if args.nproc < 1:
        parser.exit(1, "[ERROR] --nproc must be >= 1\n")
    steps = parse_steps(args.step)
    seeds = args.seed if isinstance(args.seed, list) else parse_seeds(args.seed)
    exp_name = args.exp or f"indobert-large-p2-{args.mode}"
    base_output = Path(args.output_dir) if args.output_dir else Path("outputs") / exp_name
    infer_source = args.infer_path or args.val_path
    eval_batch_size = args.eval_batch_size or args.batch_size
    multi_seed = len(seeds) > 1

    # Validate input files early
    if not args.train_path.is_file() and (1 in steps or 2 in steps):
        parser.exit(1, f"[ERROR] train_path not found: {args.train_path}\n")
    if not args.val_path.is_file() and (1 in steps or 2 in steps):
        parser.exit(1, f"[ERROR] val_path not found: {args.val_path}\n")
    if not infer_source.is_file() and (1 in steps or 3 in steps):
        parser.exit(1, f"[ERROR] infer_path not found: {infer_source}\n")

    # Step 1 (TF-IDF retrieval) is deterministic across seeds -> run once at base_output/tfidf
    tfidf_dir = base_output / "tfidf"
    metrics_tfidf = tfidf_dir / "metrics_tfidf.json"
    if args.mode == "tfidf_plm":
        if 1 in steps:
            cmd = [
                sys.executable,
                "src/retrieval/tfidf_retriever.py",
                "--train_path", str(args.train_path),
                "--val_path", str(args.val_path),
                "--infer_path", str(infer_source),
                "--output_dir", str(tfidf_dir),
                "--top_k", str(args.tfidf_top_k),
                "--ngram_max", str(args.tfidf_ngram_max),
                "--metrics_output", str(metrics_tfidf),
            ]
            run_cmd(cmd, dry_run=args.dry_run)
        train_input = tfidf_dir / "train_tfidf.jsonl"
        val_input = tfidf_dir / "val_tfidf.jsonl"
        if infer_source.resolve() == args.val_path.resolve():
            infer_input = val_input
        else:
            infer_input = tfidf_dir / "infer_tfidf.jsonl"
    else:
        if 1 in steps and args.step.strip().lower() != "all":
            print("[INFO] Step 1 (tfidf) skipped because --mode is 'plm'.")
        train_input = args.train_path
        val_input = args.val_path
        infer_input = infer_source

    per_seed_metrics: Dict[str, Dict] = {}

    for seed in seeds:
        out_dir = base_output / f"seed{seed}" if multi_seed else base_output
        model_dir = args.model_checkpoint if args.model_checkpoint else (out_dir / "best_model")
        metrics_train = out_dir / "metrics_train.json"
        metrics_infer = out_dir / "metrics_inference.json"
        summary_path = out_dir / "summary.json"

        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n[INFO] exp={exp_name} mode={args.mode} seed={seed} model={args.model} "
            f"nproc={args.nproc} precision={args.precision} batch_size={args.batch_size} "
            f"grad_accum={args.grad_accum_steps} max_epoch={args.max_epoch} "
            f"max_length={args.max_length} steps={sorted(steps)} output_dir={out_dir}"
        )

        # Build shared launcher for GPU steps (Step 2 & Step 3)
        if args.nproc > 1:
            gpu_launcher = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                str(args.nproc),
            ]
        else:
            gpu_launcher = [sys.executable]

        # Step 2: Fine-tune IndoBERT Large P2 (single-process or multi-GPU DDP via torchrun)
        if 2 in steps:
            cmd = [
                *gpu_launcher,
                "src/model/finetune.py",
                "--model", args.model,
                "--train_path", str(train_input),
                "--val_path", str(val_input),
                "--gold_val_path", str(args.val_path),
                "--model_save_dir", str(model_dir),
                "--metrics_output", str(metrics_train),
                "--max_length", str(args.max_length),
                "--batch_size", str(args.batch_size),
                "--eval_batch_size", str(eval_batch_size),
                "--grad_accum_steps", str(args.grad_accum_steps),
                "--max_epoch", str(args.max_epoch),
                "--precision", args.precision,
                "--lr", str(args.lr),
                "--weight_decay", str(args.weight_decay),
                "--warmup_ratio", str(args.warmup_ratio),
                "--n_best_size", str(args.n_best_size),
                "--max_answer_length", str(args.max_answer_length),
                "--early_stopping_patience", str(args.early_stopping_patience),
                "--early_stopping_min_delta", str(args.early_stopping_min_delta),
                "--num_workers", str(args.num_workers),
                "--seed", str(seed),
            ]
            if args.gradient_checkpointing:
                cmd.append("--gradient_checkpointing")
            if args.compile:
                cmd.append("--compile")
            if args.no_deterministic:
                cmd.append("--no_deterministic")
            if args.resume:
                cmd.append("--resume")
            if args.no_cache:
                cmd.append("--no_cache")
            else:
                cmd.extend(["--cache_dir", str(args.cache_dir)])
            run_cmd(cmd, dry_run=args.dry_run, deterministic=not args.no_deterministic)

        # Step 3: Inference & Submission Export (single-process or multi-GPU DDP via torchrun)
        if 3 in steps:
            cmd = [
                *gpu_launcher,
                "src/model/inference.py",
                "--model_dir", str(model_dir),
                "--infer_path", str(infer_input),
                "--gold_path", str(infer_source),
                "--output_dir", str(out_dir),
                "--metrics_output", str(metrics_infer),
                "--max_length", str(args.max_length),
                "--batch_size", str(eval_batch_size),
                "--precision", args.precision,
                "--n_best_size", str(args.n_best_size),
                "--max_answer_length", str(args.max_answer_length),
                "--csv_filename", args.csv_filename,
                "--zip_filename", args.zip_filename,
                "--csv_columns", args.csv_columns,
                "--num_workers", str(args.num_workers),
                "--seed", str(seed),
            ]
            if args.null_threshold is not None:
                cmd.extend(["--null_threshold", str(args.null_threshold)])
            if args.compile:
                cmd.append("--compile")
            if args.no_deterministic:
                cmd.append("--no_deterministic")
            if args.no_cache:
                cmd.append("--no_cache")
            else:
                cmd.extend(["--cache_dir", str(args.cache_dir)])
            run_cmd(cmd, dry_run=args.dry_run, deterministic=not args.no_deterministic)

        # Aggregate per-seed summary.json
        if not args.dry_run:
            metrics = {}
            for key, path in [
                ("tfidf", metrics_tfidf),
                ("train", metrics_train),
                ("inference", metrics_infer),
            ]:
                if path.is_file():
                    with open(path, "r", encoding="utf-8") as f:
                        metrics[key] = json.load(f)

            summary = {
                "exp": exp_name,
                "mode": args.mode,
                "seed": seed,
                "seeds": seeds,
                "output_dir": str(out_dir),
                "model_dir": str(model_dir),
                "args": {**vars(args), "seed": seed, "seeds": seeds},
                "metrics": metrics,
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
            per_seed_metrics[str(seed)] = metrics
            print(f"\n[SUMMARY] seed {seed} saved -> {summary_path}")

    # Multi-seed aggregated summary
    if not args.dry_run and multi_seed:
        eval_dicts = []
        for s in seeds:
            ev = per_seed_metrics.get(str(s), {}).get("inference", {}).get("evaluation")
            if isinstance(ev, dict):
                eval_dicts.append(ev)
        mean_ev, std_ev = _agg_dicts(eval_dicts) if eval_dicts else ({}, {})
        agg_summary = {
            "exp": exp_name,
            "mode": args.mode,
            "seeds": seeds,
            "mean_evaluation": mean_ev,
            "std_evaluation": std_ev,
            "per_seed": per_seed_metrics,
        }
        agg_path = base_output / "summary.json"
        with open(agg_path, "w", encoding="utf-8") as f:
            json.dump(agg_summary, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n[SUMMARY] multi-seed ({len(seeds)} seeds) saved -> {agg_path}")

    print("\n[DONE] pipeline finished.")


if __name__ == "__main__":
    main()
