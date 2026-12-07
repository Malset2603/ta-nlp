from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.metrics import compute_exact_match, compute_token_f1, evaluate_predictions


def decode_single_example(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    context_offsets: List[Optional[Tuple[int, int]]],
    context: str,
    cls_index: int = 0,
    n_best_size: int = 20,
    max_answer_length: int = 50,
) -> Dict[str, Any]:
    """Decode best valid context span and null score diff for one example."""
    seq_len = len(context_offsets)
    start_logits = start_logits[:seq_len]
    end_logits = end_logits[:seq_len]

    null_score = float(start_logits[cls_index] + end_logits[cls_index])

    start_indexes = np.argsort(start_logits)[-n_best_size:][::-1]
    end_indexes = np.argsort(end_logits)[-n_best_size:][::-1]

    best_score = -1e18
    best_text = ""

    for s_idx in start_indexes:
        if s_idx >= seq_len or context_offsets[s_idx] is None:
            continue
        for e_idx in end_indexes:
            if e_idx < s_idx or e_idx >= seq_len:
                continue
            if e_idx - s_idx + 1 > max_answer_length:
                continue
            if context_offsets[e_idx] is None:
                continue

            score = float(start_logits[s_idx] + end_logits[e_idx])
            if score > best_score:
                start_char = context_offsets[s_idx][0]
                end_char = context_offsets[e_idx][1]
                candidate_text = context[start_char:end_char].strip()
                if candidate_text:
                    best_score = score
                    best_text = candidate_text

    if best_text == "":
        score_diff = 1e9
    else:
        score_diff = null_score - best_score

    return {
        "best_text": best_text,
        "best_span_score": float(best_score),
        "null_score": float(null_score),
        "score_diff": float(score_diff),
    }


def apply_null_threshold(
    raw_predictions: List[Dict[str, Any]],
    null_threshold: float,
) -> Dict[str, str]:
    """Convert raw decoded predictions into final id -> answer strings."""
    pred_map: Dict[str, str] = {}
    for item in raw_predictions:
        if item["score_diff"] > null_threshold:
            pred_map[item["id"]] = ""
        else:
            pred_map[item["id"]] = item["best_text"]
    return pred_map


def tune_null_threshold(
    raw_predictions: List[Dict[str, Any]],
    gold_records: List[Dict[str, Any]],
    num_candidates: int = 101,
) -> Tuple[float, Dict[str, float]]:
    """Find null_score_diff_threshold over 101 percentile candidates (vectorized, exact match)."""
    finite_diffs = [
        item["score_diff"]
        for item in raw_predictions
        if abs(item["score_diff"]) < 1e8
    ]
    if not finite_diffs or not gold_records:
        default_metrics = evaluate_predictions(
            gold_records, apply_null_threshold(raw_predictions, 0.0)
        )
        return 0.0, default_metrics

    percentiles = np.linspace(0, 100, num_candidates)
    candidates = sorted(set([0.0] + [float(v) for v in np.percentile(finite_diffs, percentiles)]))

    raw_by_id = {item["id"]: item for item in raw_predictions}
    n = len(gold_records)
    score_diffs = np.empty(n, dtype=np.float64)
    em_non_null = np.empty(n, dtype=np.float64)
    f1_non_null = np.empty(n, dtype=np.float64)
    em_null = np.empty(n, dtype=np.float64)
    f1_null = np.empty(n, dtype=np.float64)

    for i, rec in enumerate(gold_records):
        item = raw_by_id.get(rec["id"])
        best_text = (item["best_text"] if item is not None else "") or ""
        score_diffs[i] = item["score_diff"] if item is not None else 1e9

        is_imp = bool(rec.get("is_impossible", False))
        answers = rec.get("answers") or []
        if is_imp or len(answers) == 0:
            gold_texts = [""]
        else:
            gold_texts = [a["text"] for a in answers if "text" in a] or [""]

        em_non_null[i] = max(compute_exact_match(g, best_text) for g in gold_texts)
        f1_non_null[i] = max(compute_token_f1(g, best_text) for g in gold_texts)
        em_null[i] = max(compute_exact_match(g, "") for g in gold_texts)
        f1_null[i] = max(compute_token_f1(g, "") for g in gold_texts)

    # Evaluate baseline thr=0.0 first (matches original tie-breaking)
    is_null_0 = score_diffs > 0.0
    best_threshold = 0.0
    best_key = (
        float(np.where(is_null_0, em_null, em_non_null).mean()),
        float(np.where(is_null_0, f1_null, f1_non_null).mean()),
    )

    for thr in candidates:
        is_null = score_diffs > thr
        key = (
            float(np.where(is_null, em_null, em_non_null).mean()),
            float(np.where(is_null, f1_null, f1_non_null).mean()),
        )
        if key > best_key:
            best_key = key
            best_threshold = thr

    best_metrics = evaluate_predictions(
        gold_records, apply_null_threshold(raw_predictions, best_threshold)
    )
    return float(best_threshold), best_metrics
