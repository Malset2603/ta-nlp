import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import Dataset, Sampler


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
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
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


def sort_indices_by_length(dataset: MRCDataset) -> List[int]:
    """Return dataset indices sorted by descending input_ids length to minimize padding."""
    return sorted(
        range(len(dataset)),
        key=lambda i: len(dataset.features[i]["input_ids"]),
        reverse=True,
    )


class DistributedLengthBucketSampler(Sampler[int]):
    """Length-bucketed sampler for single-GPU and DDP training.

    Groups similarly sized sequences into global batches to minimize padding FLOPs,
    interleaves each global batch across DDP ranks so every GPU sees matching sequence
    lengths per step (zero stragglers), and shuffles batch order deterministically per epoch.
    """

    def __init__(
        self,
        dataset: MRCDataset,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        bucket_mult: int = 50,
    ) -> None:
        self.lengths = [len(f["input_ids"]) for f in dataset.features]
        self.num_samples_total = len(self.lengths)
        self.batch_size = max(1, batch_size)
        self.num_replicas = max(1, num_replicas)
        self.rank = rank
        self.seed = seed
        self.bucket_mult = max(1, bucket_mult)
        self.epoch = 0

        # Pad total count to a multiple of num_replicas so all DDP ranks have identical steps
        self.num_samples = (self.num_samples_total + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        if self.num_samples_total == 0:
            return iter([])

        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        indices = torch.randperm(self.num_samples_total, generator=g).tolist()
        if len(indices) < self.total_size:
            pad_count = self.total_size - len(indices)
            indices.extend(indices[:pad_count])

        global_bs = self.batch_size * self.num_replicas
        mega_size = global_bs * self.bucket_mult

        # Sort each mega-batch by descending length to tightly pack sequences
        global_batches: List[List[int]] = []
        for start in range(0, len(indices), mega_size):
            mega = indices[start : start + mega_size]
            mega.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for b_start in range(0, len(mega), global_bs):
                global_batches.append(mega[b_start : b_start + global_bs])

        # Shuffle global batch order for SGD stochasticity
        batch_order = torch.randperm(len(global_batches), generator=g).tolist()

        rank_indices: List[int] = []
        for b_idx in batch_order:
            gb = global_batches[b_idx]
            # Round-robin within each length-sorted global batch keeps rank lengths matched
            rank_indices.extend(gb[self.rank :: self.num_replicas])

        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples


def compute_dataset_cache_path(
    cache_dir: Path,
    source_path: Path,
    tokenizer_name: str,
    max_length: int,
    is_train: bool,
    rank: int = 0,
    world_size: int = 1,
) -> Path:
    stat = source_path.stat()
    sig = (
        f"{source_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"{tokenizer_name}|{max_length}|train={is_train}|r={rank}|w={world_size}"
    )
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    split_tag = "train" if is_train else f"eval_r{rank}w{world_size}"
    return cache_dir / f"mrc_{split_tag}_{digest}.pt"


def load_or_build_mrc_dataset(
    records: List[Dict[str, Any]],
    tokenizer,
    max_length: int,
    is_train: bool,
    cache_path: Optional[Path] = None,
) -> MRCDataset:
    """Load tokenized features from disk cache if valid; otherwise tokenize and atomically save."""
    if cache_path is not None and cache_path.is_file():
        try:
            features = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(features, list) and len(features) == len(records):
                ds = MRCDataset.__new__(MRCDataset)
                ds.records = records
                ds.tokenizer = tokenizer
                ds.max_length = max_length
                ds.is_train = is_train
                ds.features = features
                return ds
        except Exception:
            pass

    ds = MRCDataset(records, tokenizer=tokenizer, max_length=max_length, is_train=is_train)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(ds.features, tmp_path)
        os.replace(tmp_path, cache_path)
    return ds


class MRCCollator:
    """Dynamic padding collator for MRCDataset."""

    def __init__(
        self,
        pad_token_id: int,
        is_train: bool = True,
        pad_to_multiple_of: Optional[int] = None,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.is_train = is_train
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch_size = len(batch)
        max_len = max(item["input_ids"].size(0) for item in batch)
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1) // m) * m

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        token_type_ids = torch.zeros((batch_size, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = item["input_ids"].size(0)
            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = item["attention_mask"]
            token_type_ids[i, :seq_len] = item["token_type_ids"]

        out: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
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
