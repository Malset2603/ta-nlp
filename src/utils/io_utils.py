import csv
import json
import os
import random
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: List[Dict[str, Any]], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_json(data: Dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def export_submission(
    predictions: List[Dict[str, Any]],
    output_dir: Path | str,
    csv_filename: str = "predictions.csv",
    zip_filename: str = "submission.zip",
    csv_columns: Tuple[str, str] = ("id", "answer"),
) -> Tuple[Path, Path]:
    """Write predictions CSV and package it into a zip archive for Codabench."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    id_col, pred_col = csv_columns
    csv_path = output_dir / csv_filename
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([id_col, pred_col])
        for item in predictions:
            pred_text = item.get("prediction", "")
            if pred_text is None:
                pred_text = ""
            writer.writerow([item["id"], pred_text])

    zip_path = output_dir / zip_filename
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=csv_filename)

    return csv_path, zip_path
