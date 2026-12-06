import collections
import re
import string
from typing import Any, Dict, List


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace (SQuAD-style for Indonesian)."""
    if not text:
        return ""
    text = text.lower()
    text = text.translate(_PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_tokens(text: str) -> List[str]:
    norm = normalize_answer(text)
    if not norm:
        return []
    return norm.split()


def compute_exact_match(gold: str, pred: str) -> float:
    return 1.0 if normalize_answer(gold) == normalize_answer(pred) else 0.0


def compute_token_f1(gold: str, pred: str) -> float:
    gold_tokens = get_tokens(gold)
    pred_tokens = get_tokens(pred)

    if len(gold_tokens) == 0 or len(pred_tokens) == 0:
        return 1.0 if gold_tokens == pred_tokens else 0.0

    common = collections.Counter(gold_tokens) & collections.Counter(pred_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def evaluate_predictions(
    gold_records: List[Dict[str, Any]],
    pred_map: Dict[str, str],
) -> Dict[str, float]:
    """Compute overall, answerable, and unanswerable EM & Token-level F1."""
    total = 0
    em_sum = 0.0
    f1_sum = 0.0

    has_ans_total = 0
    has_ans_em = 0.0
    has_ans_f1 = 0.0

    no_ans_total = 0
    no_ans_em = 0.0
    no_ans_f1 = 0.0

    for rec in gold_records:
        qid = rec["id"]
        pred = pred_map.get(qid, "") or ""
        is_imp = bool(rec.get("is_impossible", False))
        answers = rec.get("answers") or []

        if is_imp or len(answers) == 0:
            gold_texts = [""]
            is_unanswerable = True
        else:
            gold_texts = [a["text"] for a in answers if "text" in a] or [""]
            is_unanswerable = False

        em = max(compute_exact_match(g, pred) for g in gold_texts)
        f1 = max(compute_token_f1(g, pred) for g in gold_texts)

        total += 1
        em_sum += em
        f1_sum += f1

        if is_unanswerable:
            no_ans_total += 1
            no_ans_em += em
            no_ans_f1 += f1
        else:
            has_ans_total += 1
            has_ans_em += em
            has_ans_f1 += f1

    return {
        "total": total,
        "exact_match": (em_sum / total) if total else 0.0,
        "f1": (f1_sum / total) if total else 0.0,
        "has_ans_total": has_ans_total,
        "has_ans_em": (has_ans_em / has_ans_total) if has_ans_total else 0.0,
        "has_ans_f1": (has_ans_f1 / has_ans_total) if has_ans_total else 0.0,
        "no_ans_total": no_ans_total,
        "no_ans_em": (no_ans_em / no_ans_total) if no_ans_total else 0.0,
        "no_ans_f1": (no_ans_f1 / no_ans_total) if no_ans_total else 0.0,
    }
