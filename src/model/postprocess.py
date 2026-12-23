from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.metrics import pair_scores, score_rows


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

    # O(L) top-k selection via argpartition, sorted descending for deterministic tie-breaking
    if seq_len > n_best_size:
        s_part = np.argpartition(start_logits, -n_best_size)[-n_best_size:]
        start_indexes = s_part[np.argsort(start_logits[s_part])[::-1]]
        e_part = np.argpartition(end_logits, -n_best_size)[-n_best_size:]
        end_indexes = e_part[np.argsort(end_logits[e_part])[::-1]]
    else:
        start_indexes = np.argsort(start_logits)[::-1]
        end_indexes = np.argsort(end_logits)[::-1]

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
    gold_rows: Dict[str, List[str]],
    num_candidates: int = 101,
) -> Tuple[float, Dict[str, float]]:
    """Find exact global-optimum null_score_diff_threshold maximizing (EM + F1) / 2 in O(N log N)."""
    del num_candidates  # Kept for backward-compatible signature; exact sweep checks all boundaries
    finite_diffs = [
        item["score_diff"]
        for item in raw_predictions
        if abs(item["score_diff"]) < 1e8
    ]
    if not finite_diffs or not gold_rows:
        default_metrics = score_rows(
            gold_rows, apply_null_threshold(raw_predictions, 0.0)
        )
        return 0.0, default_metrics

    raw_by_id = {item["id"]: item for item in raw_predictions}
    n = len(gold_rows)
    score_diffs = np.empty(n, dtype=np.float64)
    em_non_null = np.empty(n, dtype=np.float64)
    f1_non_null = np.empty(n, dtype=np.float64)
    em_null = np.empty(n, dtype=np.float64)
    f1_null = np.empty(n, dtype=np.float64)

    for i, (qid, aliases) in enumerate(gold_rows.items()):
        item = raw_by_id.get(qid)
        best_text = (item["best_text"] if item is not None else "") or ""
        score_diffs[i] = item["score_diff"] if item is not None else 1e9

        gold_candidates = aliases or [""]
        non_null_scores = [pair_scores(best_text, answer) for answer in gold_candidates]
        null_scores = [pair_scores("", answer) for answer in gold_candidates]

        em_non_null[i] = max(v[0] for v in non_null_scores)
        f1_non_null[i] = max(v[1] for v in non_null_scores)
        em_null[i] = max(v[0] for v in null_scores)
        f1_null[i] = max(v[1] for v in null_scores)

    # Evaluate baseline thr=0.0 first (preserves tie-breaking preference for 0.0)
    is_null_0 = score_diffs > 0.0
    em_0 = float(np.where(is_null_0, em_null, em_non_null).mean())
    f1_0 = float(np.where(is_null_0, f1_null, f1_non_null).mean())
    best_threshold = 0.0
    best_key = ((em_0 + f1_0) / 2.0, em_0, f1_0)

    # Exact O(N log N) sweep over all unique score_diff boundaries via prefix/suffix sums
    order = np.argsort(score_diffs, kind="mergesort")
    sd = score_diffs[order]
    em_nn_s = em_non_null[order]
    f1_nn_s = f1_non_null[order]
    em_nu_s = em_null[order]
    f1_nu_s = f1_null[order]

    pref_em_nn = np.concatenate(([0.0], np.cumsum(em_nn_s)))
    pref_f1_nn = np.concatenate(([0.0], np.cumsum(f1_nn_s)))
    pref_em_nu = np.concatenate(([0.0], np.cumsum(em_nu_s)))
    pref_f1_nu = np.concatenate(([0.0], np.cumsum(f1_nu_s)))

    em_all = (pref_em_nn + (pref_em_nu[-1] - pref_em_nu)) / n
    f1_all = (pref_f1_nn + (pref_f1_nu[-1] - pref_f1_nu)) / n
    score_all = 0.5 * (em_all + f1_all)

    # Valid split indices k: all items < k are non-null (sd <= thr), all >= k are null (sd > thr)
    valid_ks = [0]
    for k in range(1, n):
        if sd[k - 1] < sd[k] and abs(sd[k - 1]) < 1e8:
            valid_ks.append(k)
    if abs(sd[-1]) < 1e8:
        valid_ks.append(n)

    for k in valid_ks:
        thr = float(sd[0] - 1e-6) if k == 0 else float(sd[k - 1])
        key = (float(score_all[k]), float(em_all[k]), float(f1_all[k]))
        if key > best_key:
            best_key = key
            best_threshold = thr

    best_metrics = score_rows(
        gold_rows, apply_null_threshold(raw_predictions, best_threshold)
    )
    return float(best_threshold), best_metrics
