# Proyek Akhir NLP — Extractive MRC (IndoBERT Large P2)

Proyek Python satu pintu (`run_pipeline.py`) untuk *fine-tuning* hingga inferensi dan ekspor submission Codabench pada task **Indonesian Extractive Machine Reading Comprehension (SQuAD v2 style)**.

## Fitur Utama
- **Dua mode run (`--mode`):**
  - `plm`: End-to-End **IndoBERT Large P2** (`indobenchmark/indobert-large-p2`).
  - `tfidf_plm`: Pipeline **TF-IDF Sentence Retrieval → Fine-tuned IndoBERT Large P2**.
- **Tokenisasi & Panjang Input:** Menggunakan tokenizer bawaan `indobenchmark/indobert-large-p2` dengan `max_length=512`, *truncation* pada konteks saja (`truncation="only_second"`), **tanpa sliding window**.
- **Penanganan `is_impossible`:** Target CLS (`0`) saat training + *automatic tuning* `null_score_diff_threshold` pada validation set untuk memaksimalkan **Exact Match (EM)** lalu **Token-level F1**.
- **Ekspor Codabench otomatis:** Menghasilkan `predictions.jsonl`, `predictions.csv`, dan `submission.zip`.

## Setup Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

## Cara Menjalankan (`run_pipeline.py`)

### Flag Utama
| Flag | Default | Keterangan |
| --- | --- | --- |
| `--mode` | `plm` | `plm` (end-to-end) atau `tfidf_plm` (TF-IDF + PLM) |
| `--precision` (alias `--fp`) | `32` | Floating point precision: `32` (FP32), `16` (FP16), `bf16` |
| `--batch_size` | `32` | Ukuran batch training |
| `--max_epoch` (alias `--epoch`) | `10` | Jumlah maksimum epoch training |
| `--step` (alias `--steps`) | `all` | `all`, atau gabungan dari `tfidf`/`1`, `finetune`/`2`, `inference`/`3` |
| `--nproc` (alias `--num_gpus`) | `1` | Jumlah proses/GPU untuk multi-GPU DDP via `torchrun` pada fine-tuning & inferensi |
| `--no_deterministic` | `False` | Matikan kunci ketat cuBLAS/cuDNN/SDPA demi throughput maksimal (aktifkan Flash/MemEfficient SDPA) |
| `--resume` | `False` | Simpan `last_checkpoint.pt` per epoch dan lanjut otomatis jika training terputus |
| `--cache_dir` / `--no_cache` | `.cache/tokenized` | Cache fitur hasil tokenisasi di disk untuk mempercepat DDP & multi-seed |

### Contoh Perintah

1. **PLM saja (End-to-End IndoBERT Large P2) — semua step dengan default:**
   ```powershell
   python run_pipeline.py --mode plm --exp indobert-e2e
   ```

2. **Pipeline TF-IDF + IndoBERT Large P2 — semua step:**
   ```powershell
   python run_pipeline.py --mode tfidf_plm --exp indobert-tfidf --tfidf_top_k 3
   ```

3. **Hemat VRAM (FP16 + gradient checkpointing + gradient accumulation):**
   ```powershell
   python run_pipeline.py --mode plm --exp indobert-e2e-fp16 --precision 16 --batch_size 8 --grad_accum_steps 4 --gradient_checkpointing
   ```

4. **Multi-GPU DDP (mis. Kaggle 2× T4 — effective global batch size = 8 × 2 GPU × 2 accum = 32):**
   ```powershell
   python run_pipeline.py --mode plm --exp indobert-e2e-ddp --nproc 2 --precision 16 --batch_size 8 --grad_accum_steps 2 --gradient_checkpointing
   ```

4. **Jalankan step tertentu saja (mis. hanya inferensi atau hanya TF-IDF):**
   ```powershell
   python run_pipeline.py --mode tfidf_plm --exp indobert-tfidf --step tfidf
   python run_pipeline.py --mode plm --exp indobert-e2e --step inference
   ```

5. **Sesuaikan nama file/kolom CSV dengan format SCELE:**
   ```powershell
   python run_pipeline.py --mode plm --exp indobert-e2e --step inference --csv_filename submission.csv --csv_columns id,prediction
   ```

6. **Dry-run (lihat urutan perintah tanpa menjalankan):**
   ```powershell
   python run_pipeline.py --mode tfidf_plm --exp preview --dry_run
   ```
