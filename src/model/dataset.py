from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset


class MRCDataset(Dataset):
    """Extractive MRC dataset using IndoBERT built-in tokenization.

    - Fixed max_length (default 512)
    - Truncation on context only ('only_second')
    - No sliding window (one feature per example)
    - Unanswerable or truncated answers map to CLS token index (SQuAD v2 style)
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        max_length: int = 512,
        is_train: bool = True,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_train = is_train
        self.features: List[Dict[str, Any]] = []
        self._prepare()

    def _prepare(self, chunk_size: int = 1024) -> None:
        cls_token_id = self.tokenizer.cls_token_id
        total = len(self.records)

        for start in range(0, total, chunk_size):
            batch_records = self.records[start : start + chunk_size]
            questions = [(rec.get("question") or "").strip() for rec in batch_records]
            contexts = [rec.get("context") or "" for rec in batch_records]

            enc = self.tokenizer(
                questions,
                contexts,
                truncation="only_second",
                max_length=self.max_length,
                padding=False,
                return_offsets_mapping=True,
                return_token_type_ids=True,
                return_overflowing_tokens=False,
            )

            batch_input_ids = enc["input_ids"]
            batch_attention_mask = enc["attention_mask"]
            batch_token_type_ids = enc.get("token_type_ids")
            batch_offsets = enc["offset_mapping"]

            for i, rec in enumerate(batch_records):
                idx = start + i
                input_ids: List[int] = batch_input_ids[i]
                attention_mask: List[int] = batch_attention_mask[i]
                token_type_ids: List[int] = (
                    batch_token_type_ids[i]
                    if batch_token_type_ids is not None
                    else [0] * len(input_ids)
                )
                offsets = batch_offsets[i]
                sequence_ids = enc.sequence_ids(i)

                cls_index = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0

                feature: Dict[str, Any] = {
                    "example_idx": idx,
                    "id": rec["id"],
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids,
                    "cls_index": cls_index,
                }

                if not self.is_train:
                    context_offsets = [
                        tuple(off) if seq_id == 1 else None
                        for off, seq_id in zip(offsets, sequence_ids)
                    ]
                    feature["context_offsets"] = context_offsets
                    feature["context"] = contexts[i]
                else:
                    start_pos, end_pos = self._compute_token_positions(
                        rec=rec,
                        offsets=offsets,
                        sequence_ids=sequence_ids,
                        cls_index=cls_index,
                    )
                    feature["start_positions"] = start_pos
                    feature["end_positions"] = end_pos

                self.features.append(feature)

    @staticmethod
    def _compute_token_positions(
        rec: Dict[str, Any],
        offsets: List[Any],
        sequence_ids: List[Optional[int]],
        cls_index: int,
    ) -> tuple[int, int]:
        is_impossible = bool(rec.get("is_impossible", False))
        answers = rec.get("answers") or []
        if is_impossible or len(answers) == 0:
            return cls_index, cls_index

        ans = answers[0]
        raw_text = ans.get("text", "")
        ans_start = ans.get("answer_start")
        if not raw_text or not isinstance(ans_start, int):
            return cls_index, cls_index

        # Trim leading/trailing spaces in gold answer span for cleaner token alignment
        lead_trim = len(raw_text) - len(raw_text.lstrip())
        stripped = raw_text.strip()
        if not stripped:
            return cls_index, cls_index

        start_char = ans_start + lead_trim
        end_char = start_char + len(stripped)

        # Locate context token boundaries (sequence_id == 1)
        context_indices = [i for i, s in enumerate(sequence_ids) if s == 1]
        if not context_indices:
            return cls_index, cls_index

        ctx_start = context_indices[0]
        ctx_end = context_indices[-1]

        # If answer falls outside the truncated 512-token window, map to CLS
        if offsets[ctx_start][0] > start_char or offsets[ctx_end][1] < end_char:
            return cls_index, cls_index

        tok_start = ctx_start
        while tok_start <= ctx_end and offsets[tok_start][0] <= start_char:
            tok_start += 1
        tok_start = max(ctx_start, tok_start - 1)

        tok_end = ctx_end
        while tok_end >= ctx_start and offsets[tok_end][1] >= end_char:
            tok_end -= 1
        tok_end = min(ctx_end, tok_end + 1)

        if tok_start > tok_end:
            return cls_index, cls_index

        return tok_start, tok_end

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.features[index]


class MRCCollator:
    """Dynamic padding collator for MRCDataset."""

    def __init__(self, pad_token_id: int, is_train: bool = True) -> None:
        self.pad_token_id = pad_token_id
        self.is_train = is_train

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in batch)

        input_ids = []
        attention_mask = []
        token_type_ids = []

        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            token_type_ids.append(item["token_type_ids"] + [0] * pad_len)

        out: Dict[str, Any] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
        }

        if self.is_train:
            out["start_positions"] = torch.tensor(
                [item["start_positions"] for item in batch], dtype=torch.long
            )
            out["end_positions"] = torch.tensor(
                [item["end_positions"] for item in batch], dtype=torch.long
            )
        else:
            out["ids"] = [item["id"] for item in batch]
            out["cls_indices"] = [item["cls_index"] for item in batch]
            out["context_offsets"] = [item["context_offsets"] for item in batch]
            out["contexts"] = [item["context"] for item in batch]

        return out
