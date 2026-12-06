#!/usr/bin/env python3
"""
Step 1 (for tfidf_plm mode): TF-IDF sentence retrieval.

Splits each passage into sentences, fits a corpus-level TF-IDF vectorizer on
training passages only (no leakage), selects the top-k most relevant sentences
per question (preserving original sentence order), and remaps answer offsets.
"""

import argparse
import os
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.io_utils import load_jsonl, save_json, save_jsonl


# Sentence splitter that keeps character offsets while avoiding common abbreviations.
_SENT_BOUNDARY_RE = re.compile(
    r"(?<!\bdr)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bNo)(?<!\bRp)(?<!\bSt)(?<!\bJl)(?<!\bH)(?<!\bHj)"
    r"(?<=[.!?])\s+|\n+"
)


def split_sentences_with_spans(text: str) -> List[Tuple[str, int, int]]:
    """Split text into (sentence, start_char, end_char) tuples."""
    if not text or not text.strip():
        return [("", 0, 0)]

    spans: List[Tuple[str, int, int]] = []
    start = 0
    for match in _SENT_BOUNDARY_RE.finditer(text):
        end = match.start()
        segment = text[start:end].strip()
        if segment:
            seg_start = text.find(segment, start, end)
            seg_end = seg_start + len(segment)
            spans.append((segment, seg_start, seg_end))
        start = match.end()

    tail = text[start:].strip()
    if tail:
        seg_start = text.find(tail, start)
        seg_end = seg_start + len(tail)
        spans.append((tail, seg_start, seg_end))

    return spans if spans else [(text.strip(), 0, len(text.strip()))]


def build_vectorizer(
    train_records: List[Dict[str, Any]],
    ngram_max: int = 2,
    max_features: int | None = None,
) -> TfidfVectorizer:
    """Fit TF-IDF vectorizer on unique training passage sentences (prevents data leakage)."""
    seen_contexts = set()
    corpus_sentences: List[str] = []
    for rec in train_records:
        ctx = rec.get("context", "")
        if ctx in seen_contexts:
            continue
        seen_contexts.add(ctx)
        for sent, _, _ in split_sentences_with_spans(ctx):
            if sent:
                corpus_sentences.append(sent)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, ngram_max),
        sublinear_tf=True,
        max_features=max_features,
    )
    vectorizer.fit(corpus_sentences)
    return vectorizer


def _select_from_precomputed(
    sent_spans: List[Tuple[str, int, int]],
    q_vec,
    s_vecs,
    top_k: int,
) -> Tuple[str, List[Tuple[str, int, int, int]], List[float]]:
    """Select top-k sentences using precomputed L2-normalized TF-IDF matrices."""
    if len(sent_spans) <= top_k:
        selected_indices = list(range(len(sent_spans)))
        scores = [1.0] * len(sent_spans)
    else:
        # TfidfVectorizer outputs L2-normalized rows, so dot product == cosine similarity
        sims = (q_vec @ s_vecs.T).toarray().ravel()
        top_idx = np.argsort(-sims)[:top_k]
        selected_indices = sorted(int(i) for i in top_idx)
        scores = [float(sims[i]) for i in selected_indices]

    parts: List[str] = []
    mappings: List[Tuple[str, int, int, int]] = []
    cursor = 0
    for idx in selected_indices:
        sent_text, orig_start, orig_end = sent_spans[idx]
        if parts:
            cursor += 1
        new_start = cursor
        parts.append(sent_text)
        mappings.append((sent_text, orig_start, orig_end, new_start))
        cursor += len(sent_text)

    return " ".join(parts), mappings, scores


def retrieve_top_k_context(
    question: str,
    context: str,
    vectorizer: TfidfVectorizer,
    top_k: int = 3,
) -> Tuple[str, List[Tuple[str, int, int, int]], List[float]]:
    """Return retrieved context string, selected sentence mappings, and top scores."""
    sent_spans = split_sentences_with_spans(context)
    if len(sent_spans) <= top_k:
        return _select_from_precomputed(sent_spans, None, None, top_k)
    sents = [s[0] for s in sent_spans]
    q_vec = vectorizer.transform([question])
    s_vecs = vectorizer.transform(sents)
    return _select_from_precomputed(sent_spans, q_vec, s_vecs, top_k)


def remap_answers(
    answers: List[Dict[str, Any]],
    retrieved_context: str,
    mappings: List[Tuple[str, int, int, int]],
) -> List[Dict[str, Any]]:
    """Remap character offsets of gold answers onto the retrieved context."""
    remapped: List[Dict[str, Any]] = []
    for ans in answers:
        ans_text = ans.get("text", "")
        ans_start = ans.get("answer_start")
        if not ans_text:
            continue

        new_pos = -1
        # First try exact span mapping from original sentence offsets
        if isinstance(ans_start, int):
            ans_end = ans_start + len(ans_text)
            for sent_text, orig_start, orig_end, new_start in mappings:
                if orig_start <= ans_start and ans_end <= orig_end:
                    candidate_pos = new_start + (ans_start - orig_start)
                    if retrieved_context[candidate_pos : candidate_pos + len(ans_text)] == ans_text:
                        new_pos = candidate_pos
                        break

        # Fallback: direct substring search in retrieved_context
        if new_pos == -1:
            stripped = ans_text.strip()
            found = retrieved_context.find(ans_text)
            if found != -1:
                new_pos = found
            elif stripped:
                found_stripped = retrieved_context.find(stripped)
                if found_stripped != -1:
                    new_pos = found_stripped
                    ans_text = stripped

        if new_pos != -1:
            remapped.append({"text": ans_text, "answer_start": new_pos})

    return remapped


def transform_split(
    records: List[Dict[str, Any]],
    vectorizer: TfidfVectorizer,
    top_k: int,
    mark_miss_impossible: bool,
    workers: int | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply batched TF-IDF top-k retrieval with context caching and concurrent remapping."""
    if not records:
        return [], {
            "num_records": 0,
            "answerable_total": 0,
            "answerable_hit": 0,
            "recall_at_k": None,
            "avg_orig_sentences": 0.0,
            "avg_kept_sentences": 0.0,
        }

    # 1. Deduplicate and split unique contexts once
    ctx_spans_cache: Dict[str, List[Tuple[str, int, int]]] = {}
    ctx_slice_cache: Dict[str, Tuple[int, int]] = {}
    all_unique_sents: List[str] = []

    for rec in records:
        ctx = rec.get("context", "")
        if ctx not in ctx_spans_cache:
            spans = split_sentences_with_spans(ctx)
            ctx_spans_cache[ctx] = spans
            s_start = len(all_unique_sents)
            all_unique_sents.extend(s[0] for s in spans)
            ctx_slice_cache[ctx] = (s_start, len(all_unique_sents))

    # 2. Batch-vectorize all questions and all unique sentences in 2 sparse calls
    q_matrix = vectorizer.transform([rec.get("question", "") for rec in records])
    s_matrix = vectorizer.transform(all_unique_sents) if all_unique_sents else None

    def _process_one(idx: int) -> Tuple[Dict[str, Any], int, int, int, int]:
        rec = records[idx]
        orig_context = rec.get("context", "")
        sent_spans = ctx_spans_cache[orig_context]
        s_start, s_end = ctx_slice_cache[orig_context]
        ctx_vecs = s_matrix[s_start:s_end] if s_matrix is not None else None

        retrieved_ctx, mappings, scores = _select_from_precomputed(
            sent_spans=sent_spans,
            q_vec=q_matrix[idx],
            s_vecs=ctx_vecs,
            top_k=top_k,
        )

        new_rec = dict(rec)
        new_rec["context"] = retrieved_ctx
        new_rec["tfidf_max_score"] = max(scores) if scores else 0.0
        new_rec["tfidf_mean_score"] = float(np.mean(scores)) if scores else 0.0

        ans_total = 0
        ans_hit = 0
        has_gold = "answers" in rec
        is_imp = bool(rec.get("is_impossible", False))
        orig_answers = rec.get("answers") or []

        if has_gold and not is_imp and len(orig_answers) > 0:
            ans_total = 1
            remapped = remap_answers(orig_answers, retrieved_ctx, mappings)
            if remapped:
                ans_hit = 1
                new_rec["answers"] = remapped
                new_rec["is_impossible"] = False
            else:
                if mark_miss_impossible:
                    new_rec["answers"] = []
                    new_rec["is_impossible"] = True
                else:
                    new_rec["answers"] = orig_answers
                    new_rec["is_impossible"] = False

        return new_rec, ans_total, ans_hit, len(sent_spans), len(mappings)

    # 3. Run per-record scoring & answer remapping concurrently while preserving order
    max_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if max_workers > 1 and len(records) > 64:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_process_one, range(len(records))))
    else:
        results = [_process_one(i) for i in range(len(records))]

    out_records: List[Dict[str, Any]] = []
    answerable_total = 0
    answerable_hit = 0
    total_orig_sents = 0
    total_kept_sents = 0

    for new_rec, ans_total, ans_hit, orig_len, kept_len in results:
        out_records.append(new_rec)
        answerable_total += ans_total
        answerable_hit += ans_hit
        total_orig_sents += orig_len
        total_kept_sents += kept_len

    stats = {
        "num_records": len(records),
        "answerable_total": answerable_total,
        "answerable_hit": answerable_hit,
        "recall_at_k": (answerable_hit / answerable_total) if answerable_total else None,
        "avg_orig_sentences": (total_orig_sents / len(records)) if records else 0.0,
        "avg_kept_sentences": (total_kept_sents / len(records)) if records else 0.0,
    }
    return out_records, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF sentence retrieval for MRC pipeline")
    parser.add_argument("--train_path", type=Path, required=True)
    parser.add_argument("--val_path", type=Path, required=True)
    parser.add_argument("--infer_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--top_k", type=int, default=3, help="Number of top TF-IDF sentences to keep")
    parser.add_argument("--ngram_max", type=int, default=2, help="Max n-gram size for TF-IDF")
    parser.add_argument("--max_features", type=int, default=None, help="Optional max TF-IDF vocabulary size")
    parser.add_argument("--metrics_output", type=Path, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TF-IDF] Loading train={args.train_path}, val={args.val_path}")
    train_records = load_jsonl(args.train_path)
    val_records = load_jsonl(args.val_path)

    print(f"[TF-IDF] Fitting TfidfVectorizer(ngram_range=(1, {args.ngram_max})) on training passages...")
    vectorizer = build_vectorizer(
        train_records,
        ngram_max=args.ngram_max,
        max_features=args.max_features,
    )
    vec_path = args.output_dir / "tfidf_vectorizer.pkl"
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"[TF-IDF] Retrieving top-{args.top_k} sentences for train split...")
    train_tfidf, train_stats = transform_split(
        train_records, vectorizer, top_k=args.top_k, mark_miss_impossible=True
    )
    save_jsonl(train_tfidf, args.output_dir / "train_tfidf.jsonl")

    print(f"[TF-IDF] Retrieving top-{args.top_k} sentences for validation split...")
    val_tfidf, val_stats = transform_split(
        val_records, vectorizer, top_k=args.top_k, mark_miss_impossible=False
    )
    save_jsonl(val_tfidf, args.output_dir / "val_tfidf.jsonl")

    infer_stats = None
    if args.infer_path and args.infer_path.resolve() != args.val_path.resolve():
        print(f"[TF-IDF] Retrieving top-{args.top_k} sentences for inference split ({args.infer_path})...")
        infer_records = load_jsonl(args.infer_path)
        infer_tfidf, infer_stats = transform_split(
            infer_records, vectorizer, top_k=args.top_k, mark_miss_impossible=False
        )
        save_jsonl(infer_tfidf, args.output_dir / "infer_tfidf.jsonl")

    metrics = {
        "top_k": args.top_k,
        "ngram_max": args.ngram_max,
        "vocab_size": len(vectorizer.vocabulary_),
        "train": train_stats,
        "validation": val_stats,
    }
    if infer_stats is not None:
        metrics["inference"] = infer_stats

    metrics_path = args.metrics_output or (args.output_dir / "metrics_tfidf.json")
    save_json(metrics, metrics_path)
    print(
        f"[TF-IDF] Done. Train Recall@{args.top_k}={train_stats['recall_at_k']:.4f}, "
        f"Val Recall@{args.top_k}={val_stats['recall_at_k']:.4f} -> {metrics_path}"
    )


if __name__ == "__main__":
    main()
