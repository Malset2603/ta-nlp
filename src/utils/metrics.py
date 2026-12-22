"""Local evaluation script / Skrip evaluasi lokal.

This file contains the SAME normalization and metric code that the leaderboard
uses (Indonesian extractive QA, SQuAD 2.0 style). Use it to check your
predictions before submitting.
File ini berisi kode normalisasi dan metrik yang SAMA dengan leaderboard.

How a prediction is scored / Cara penilaian:
  1. Both prediction and gold answer are normalized (see normalize_answer):
       - Unicode NFKC, so "km\u00b2" == "km2" and accented letters match.
       - invisible characters (zero-width space, etc.) are removed.
       - lowercase (casefold).
       - thousands dots removed: "1.500" == "1500". Other separators become
         spaces: "3,5" == "3.5" == "3 5", "18.02" == "18 02".
       - every punctuation AND symbol character becomes a space
         (. , - ( ) " % $ + ...), then whitespace is collapsed.
       - words are NOT removed or stemmed (no stopword / article removal).
  2. EM = 1 if the normalized strings are identical, else 0.
     F1 = token-level F1 (bag of words) between the normalized strings.
  3. A question can have several accepted gold answers (aliases). Each alias is
     scored and the BEST EM and the BEST F1 are kept.
  4. Questions without an answer have an empty gold list. The correct
     prediction is an EMPTY string (EM = F1 = 1); anything else scores 0.
     Likewise, if the gold has an answer, an empty prediction scores 0.
  5. Final leaderboard score = (mean EM + mean F1) / 2.

Submission format / Format submission: CSV with exactly two columns `id,answer`,
one row per question ID, no duplicate IDs. Leave `answer` empty if you think
there is no answer.

Usage / Penggunaan:
  python evaluate_local.py reference.csv submission.csv
  python evaluate_local.py --show "Jakarta." "jakarta"      # see normalization
"""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


# A dot between digits that is followed by exactly three digits is an Indonesian
# thousands separator ("1.500" == 1500). Other separators fall through to the
# punctuation rule below (so "3,5" and "3.5" both become "3 5").
_THOUSANDS_DOT = re.compile(r"(?<=\d)\.(?=\d{3}(?!\d))")


def normalize_answer(text):
    """Normalize an answer string before comparison.

    Steps: NFKC (merges composed/decomposed accents, maps "\u00b2" to "2"),
    drop invisible format characters (zero-width space, LRM/RLM), casefold,
    remove thousands dots, replace every punctuation or symbol character with a
    space, and collapse whitespace.
    """
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = _THOUSANDS_DOT.sub("", text.casefold())
    chars = [" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text]
    return " ".join("".join(chars).split())


def pair_scores(prediction, gold):
    """Return EM and bag-of-token F1 for one prediction and one gold answer."""
    predicted = normalize_answer(prediction)
    expected = normalize_answer(gold)
    em = float(predicted == expected)
    if not predicted or not expected:
        return em, em
    pred_tokens, gold_tokens = predicted.split(), expected.split()
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return em, 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return em, 2 * precision * recall / (precision + recall)


def score_rows(gold_rows, predictions):
    """Score predictions against all accepted aliases for each ID."""
    if not gold_rows:
        raise ValueError("The reference set is empty")
    missing = set(gold_rows) - set(predictions)
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} IDs")
    em_total = f1_total = 0.0
    # Per-subset totals: [em, f1, count] for answerable / unanswerable questions.
    groups = {"has_ans": [0.0, 0.0, 0], "no_ans": [0.0, 0.0, 0]}
    for qid, aliases in gold_rows.items():
        candidates = aliases or [""]
        scores = [pair_scores(predictions[qid], answer) for answer in candidates]
        em_q = max(value[0] for value in scores)
        f1_q = max(value[1] for value in scores)
        em_total += em_q
        f1_total += f1_q
        group = groups["has_ans" if aliases else "no_ans"]
        group[0] += em_q
        group[1] += f1_q
        group[2] += 1
    count = len(gold_rows)
    em, f1 = em_total / count, f1_total / count
    result = {"exact_match": em, "token_f1": f1, "score": (em + f1) / 2}
    for name, (g_em, g_f1, g_n) in groups.items():
        result[f"{name}_count"] = g_n
        result[f"{name}_exact_match"] = g_em / g_n if g_n else 0.0
        result[f"{name}_token_f1"] = g_f1 / g_n if g_n else 0.0
    return result


def read_reference(path):
    """Read labeled JSONL or an organizer CSV with JSON-encoded answer aliases."""
    rows = {}
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        source = (json.loads(line) for line in handle) if path.suffix == ".jsonl" else csv.DictReader(handle)
        for row in source:
            qid = row["id"]
            if qid in rows:
                raise ValueError(f"Duplicate reference ID: {qid}")
            aliases = ([answer["text"] for answer in row["answers"]]
                       if path.suffix == ".jsonl" else json.loads(row["answer"]))
            if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
                raise ValueError(f"Invalid answer list for {qid}")
            rows[qid] = aliases
    return rows


def read_submission(path):
    """Read an ID,answer CSV and reject duplicate or malformed rows."""
    rows = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Submission columns must be exactly: id,answer")
        for row in reader:
            qid = row["id"]
            if not qid or qid in rows or row["answer"] is None:
                raise ValueError(f"Invalid or duplicate submission ID: {qid}")
            rows[qid] = row["answer"]
    return rows


def score_files(reference, submission):
    """Score a submission; extra IDs are allowed for leaderboard subsets."""
    return score_rows(read_reference(reference), read_submission(submission))




def show(prediction, gold):
    """Print how a prediction/gold pair is normalized and scored."""
    em, f1 = pair_scores(prediction, gold)
    print(f"prediction : {prediction!r} -> {normalize_answer(prediction)!r}")
    print(f"gold       : {gold!r} -> {normalize_answer(gold)!r}")
    print(f"EM = {em:.3f}, F1 = {f1:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local evaluation, same metric as the leaderboard.")
    parser.add_argument("reference", nargs="?", type=Path, help="reference CSV (id,answer as JSON list)")
    parser.add_argument("submission", nargs="?", type=Path, help="your submission CSV (id,answer)")
    parser.add_argument("--show", nargs=2, metavar=("PRED", "GOLD"),
                        help="show normalization and score for one prediction/gold pair")
    args = parser.parse_args()
    if args.show:
        show(*args.show)
    elif args.reference and args.submission:
        print(json.dumps(score_files(args.reference, args.submission), indent=2))
    else:
        parser.error("give REFERENCE SUBMISSION, or use --show PRED GOLD")
