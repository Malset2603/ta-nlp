# Peran TF-IDF dalam Pipeline Extractive Machine Reading Comprehension (MRC)

Dokumen ini menjelaskan arsitektur, mekanisme kerja, formulasi matematis, serta analisis peran **TF-IDF** (*Term Frequency–Inverse Document Frequency*) pada mode pipeline (`--mode tfidf_plm`) di proyek **Extractive MRC Bahasa Indonesia** berbasis **IndoBERT Large P2**.

---

## 1. Gambaran Umum: Arsitektur *Retriever → Reader*

Pada proyek ini, sistem pipeline dibangun menggunakan paradigma klasik dua tahap (**Retriever–Reader**):

```text
(Pertanyaan q, Passage P)
        │
        ▼  [Tahap 1: Sentence Retriever — TF-IDF]
        │  1. Pecah passage P menjadi daftar kalimat {s_1, s_2, ..., s_m}
        │  2. Ubah q dan setiap s_i ke vektor TF-IDF (unigram + bigram)
        │  3. Hitung cosine similarity sim(q, s_i)
        │  4. Pilih top-k kalimat tertinggi, lalu kembalikan ke urutan asli
        ▼
(Pertanyaan q, Konteks Ringkas P'_k)
        │
        ▼  [Tahap 2 & 3: Extractive Reader — Fine-tuned IndoBERT Large P2]
        │  Prediksi posisi token awal & akhir jawaban (atau [CLS] jika unanswerable)
        ▼
Prediksi Jawaban Ekstraktif (atau "" jika is_impossible)
```

Dalam arsitektur ini:
- **TF-IDF berperan sebagai *Sentence Retriever*** (penyaring konteks) yang mempersempit *passage* menjadi $k$ kalimat paling relevan (default $k = 3$) sebelum diproses oleh PLM.
- **IndoBERT Large P2 berperan sebagai *Reader*** yang membaca konteks ringkas hasil TF-IDF untuk mengekstrak *span* jawaban secara literal atau memutuskan bahwa pertanyaan tidak dapat dijawab (`""`).

Implementasi tahap ini berada pada `src/retrieval/tfidf_retriever.py` dan diorkestrasi satu pintu melalui `run_pipeline.py --mode tfidf_plm`.

---

## 2. Alur Kerja TF-IDF di Proyek Ini

### 2.1 Pemecahan Kalimat dengan Pelacakan *Character Offset*
Setiap *passage* dipecah menjadi daftar kalimat beserta posisi karakter awalnya dan akhirnya:
$$P \longrightarrow \big[(s_1, a_1, b_1),\; (s_2, a_2, b_2),\; \dots,\; (s_m, a_m, b_m)\big]$$
dengan $a_i$ dan $b_i$ adalah indeks karakter awal dan akhir kalimat $s_i$ pada *passage* asli. Pemecahan dilakukan menggunakan ekspresi reguler yang menjaga agar singkatan umum (seperti `dr.`, `Dr.`, `No.`, `Rp.`, `Jl.`, `H.`) tidak terpotong keliru.

### 2.2 Fitting Vectorizer Tanpa *Data Leakage*
`TfidfVectorizer` dikonfigurasi dengan:
- `lowercase=True`
- `ngram_range=(1, 2)` (menggunakan **unigram** dan **bigram**)
- `sublinear_tf=True`
- `norm="l2"` dan `smooth_idf=True` (bawaan `scikit-learn`)

Vectorizer **hanya di-*fit* pada kalimat-kalimat unik dari data latih (`dataset/train.jsonl`)**, bukan pada data validasi maupun data uji, untuk mencegah *data leakage*. Objek hasil *fit* disimpan sebagai `tfidf_vectorizer.pkl` agar transformasi pada tahap validasi dan inferensi memakai kosakata serta bobot IDF yang sama persis.

---

## 3. Formulasi Matematis TF-IDF & Seleksi Kalimat

Misalkan $N$ adalah jumlah seluruh kalimat unik pada korpus *passage* latih, $t$ adalah sebuah *term* (unigram atau bigram), dan $d$ adalah sebuah kalimat (atau pertanyaan).

### 3.1 Sublinear Term Frequency (`sublinear_tf=True`)
Untuk meredam dominasi kata yang muncul berulang kali dalam satu kalimat, digunakan skala logaritmik:
$$\text{tf}(t, d) = \begin{cases} 1 + \ln(f_{t,d}), & \text{jika } f_{t,d} > 0 \\ 0, & \text{jika } f_{t,d} = 0 \end{cases}$$
dengan $f_{t,d}$ menyatakan jumlah kemunculan *term* $t$ pada dokumen/kalimat $d$.

### 3.2 Smooth Inverse Document Frequency (`smooth_idf=True`)
Bobot keunikan suatu *term* terhadap keseluruhan korpus kalimat latih dihitung dengan *smooth IDF*:
$$\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
dengan $\text{df}(t)$ adalah jumlah kalimat latih yang mengandung *term* $t$. Penambahan konstanta $+1$ pada pembilang dan penyebut mencegah pembagian dengan nol, sedangkan $+1$ di luar logaritma memastikan *term* yang sangat umum tetap memiliki bobot positif.

### 3.3 Pembobotan TF-IDF dan Normalisasi L2
Bobot mentah setiap *term* $t$ pada kalimat $d$ adalah:
$$w_{t,d} = \text{tf}(t, d) \times \text{idf}(t)$$
Membentuk vektor $\mathbf{v}_d = [w_{t_1,d}, w_{t_2,d}, \dots, w_{t_{|V|},d}]^\top \in \mathbb{R}^{|V|}$. Vektor kemudian dinormalisasi menggunakan norma L2 agar perbedaan panjang kalimat tidak mendistorsi skor kemiripan:
$$\hat{\mathbf{v}}_d = \frac{\mathbf{v}_d}{\|\mathbf{v}_d\|_2} = \frac{\mathbf{v}_d}{\sqrt{\sum_{t \in V} w_{t,d}^2}}$$

### 3.4 Pengukuran Kemiripan (*Cosine Similarity*)
Kemiripan antara pertanyaan $q$ dan setiap kalimat $s_i$ dalam *passage* dihitung dengan *cosine similarity*:
$$\text{sim}(q, s_i) = \frac{\mathbf{v}_q \cdot \mathbf{v}_{s_i}}{\|\mathbf{v}_q\|_2 \, \|\mathbf{v}_{s_i}\|_2} = \hat{\mathbf{v}}_q \cdot \hat{\mathbf{v}}_{s_i}$$
Karena `TfidfVectorizer` menghasilkan baris vektor yang sudah ternormalisasi L2, perhitungan di kode (`src/retrieval/tfidf_retriever.py`) dapat dieksekusi langsung melalui perkalian *dot product* matriks sparse (`q_vec @ s_vecs.T`) secara batch.

### 3.5 Seleksi Top-$k$ dengan Pelestarian Urutan Asli
Jika jumlah kalimat $m \le k$, seluruh kalimat dipertahankan. Jika $m > k$, dipilih himpunan indeks $k$ kalimat dengan skor tertinggi:
$$\mathcal{I}_k = \operatorname{argsort\_desc}_{i \in \{1,\dots,m\}}\big(\text{sim}(q, s_i)\big)[:k]$$
Indeks $\mathcal{I}_k$ kemudian **diurutkan kembali secara menaik** ($\mathcal{I}_k^{\text{sorted}}$) sesuai posisi aslinya di dalam *passage*, lalu digabung dengan spasi:
$$P'_k = \bigoplus_{i \in \mathcal{I}_k^{\text{sorted}}} s_i$$
Pelestarian urutan asli penting agar alur narasi, kronologi, serta rujukan pronomina (seperti *ia*, *beliau*, *negara tersebut*) tetap utuh saat dibaca IndoBERT.

---

## 4. Peran TF-IDF pada Tahap *Fine-tuning* vs Inferensi

TF-IDF berperan pada **kedua tahap** (bukan hanya saat inferensi):

1. **Pada Tahap *Fine-tuning*:**
   - TF-IDF sendiri **tidak ikut dilatih dengan *backpropagation*** (karena berupa metode statistik yang cukup di-*fit* satu kali pada `train.jsonl`).
   - Namun, TF-IDF menyaring `train.jsonl` → `train_tfidf.jsonl` dan `validation.jsonl` → `val_tfidf.jsonl` **sebelum** IndoBERT di-*fine-tune*.
   - **Remapping `answer_start`:** Posisi karakter jawaban dihitung ulang relatif terhadap konteks ringkas $P'_k$.
   - **Penanganan *Retrieval Miss* saat Training:** Jika kalimat yang memuat *gold answer* pada data latih gagal masuk top-$k$, instance tersebut ditandai `is_impossible = true` (`answers = []`). Tujuannya agar IndoBERT tidak dilatih dengan indeks token yang rusak, sekaligus belajar menjawab kosong (`[CLS]`) saat bukti jawaban memang tidak ada di konteks yang diterimanya.
   - **Evaluasi Validasi yang Jujur:** Pada tahap validasi, prediksi tetap dievaluasi terhadap *gold answer* asli (`dataset/validation.jsonl`), sehingga skor **Exact Match (EM)** dan **Token-level F1** mencerminkan performa seluruh pipeline secara objektif.

2. **Pada Tahap Inferensi:**
   - `tfidf_vectorizer.pkl` yang sama digunakan kembali untuk menyaring *passage* pada data validasi/uji menjadi top-$k$ kalimat sebelum dibaca oleh checkpoint terbaik IndoBERT Large P2 (`best_model/`).
   - Konsistensi antara tahap *fine-tuning* dan inferensi (*train–inference consistency*) memastikan distribusi panjang konteks serta kalibrasi `null_score_diff_threshold` sesuai dengan karakteristik input hasil TF-IDF.

---

## 5. Evaluasi Khusus Retriever: *Recall@k*

Untuk mengukur kualitas tahap TF-IDF secara terpisah dari IndoBERT, sistem mencatat metrik **Recall@k** ke dalam `metrics_tfidf.json`:
$$\text{Recall}@k = \frac{\text{Jumlah pertanyaan \textit{answerable} yang \textit{gold answer}-nya terdapat di } P'_k}{\text{Total pertanyaan \textit{answerable}}}$$

Metrik ini menetapkan **batas atas (*upper bound*)** bagi akurasi pertanyaan terjawab (`has_ans EM`): apabila sebuah pertanyaan terjawab tidak lolos di tahap TF-IDF, maka *Reader* (IndoBERT) mustahil dapat mengekstrak jawabannya.

---

## 6. Kelebihan dan Keterbatasan (*Trade-off*)

### Kelebihan
1. **Efisiensi Komputasi:** Memperpendek panjang sekuens input mengurangi beban komputasi *self-attention* ($O(L^2)$), mempercepat proses *fine-tuning* dan inferensi.
2. **Mitigasi Pemotongan 512 Token:** Karena IndoBERT Large P2 dijalankan tanpa *sliding window* (`max_length=512`), TF-IDF membantu mengangkat kalimat relevan yang berada di bagian akhir *passage* sangat panjang agar tidak terpotong.
3. **Pengurangan *Noise*:** Mengeliminasi kalimat-kalimat pengalih (*distractor*) yang tidak relevan secara leksikal dengan pertanyaan.

### Keterbatasan
1. ***Lexical Gap* (Sinonim & Parafrasa):** TF-IDF hanya mengukur kecocokan leksikal (kata/bigram yang sama). Pertanyaan yang memakai sinonim atau parafrasa dari teks bacaan berisiko mendapatkan skor *cosine similarity* rendah.
2. **Tantangan *Multi-hop Reasoning*:** Pertanyaan yang membutuhkan penggabungan bukti dari beberapa kalimat berjauhan rentan kehilangan salah satu kalimat kunci ketika $k$ kecil.
3. ***Error Propagation*:** Kesalahan pada tahap TF-IDF (*retrieval miss*) tidak dapat diperbaiki oleh tahap *Reader* (IndoBERT), dan pada dataset dengan *passage* relatif pendek (median 68 kata di `validation.jsonl`, 99,5% muat dalam 512 token), risiko *retrieval miss* ini berpotensi menurunkan skor EM dibanding mode *end-to-end* PLM.

---

## 7. Contoh Konkret Efek TF-IDF pada Input Teks ke Model

Berikut ilustrasi langsung menggunakan contoh nyata dari `dataset/validation.jsonl` (`id: qa_0047b7be1fea03df3106`) dengan konfigurasi default **`top_k = 3`**.

### Data Asli
- **Pertanyaan ($q$):**
  > `Apa yang dimaksud dengan fosil ?`
- **Gold Answer:**
  > `sisa-sisa atau bekas-bekas makhluk hidup yang menjadi batu atau mineral` (`answer_start = 83`)
- **Passage Asli ($P$, 8 kalimat / 109 kata):**
  1. `Fosil (bahasa Latin: fossa yang berarti "menggali keluar dari dalam tanah") adalah sisa-sisa atau bekas-bekas makhluk hidup yang menjadi batu atau mineral.` *(memuat jawaban)*
  2. `Untuk menjadi fosil, sisa-sisa hewan atau tanaman ini harus segera tertutup sedimen.`
  3. `Oleh para pakar dibedakan beberapa macam fosil.`
  4. `Ada fosil batu biasa, fosil yang terbentuk dalam batu ambar, fosil ter, seperti yang terbentuk di sumur ter La Brea di Kalifornia.`
  5. `Hewan atau tumbuhan yang dikira sudah punah tetapi ternyata masih ada disebut fosil hidup.`
  6. `Fosil yang paling umum adalah kerangka yang tersisa seperti cangkang, gigi dan tulang.`
  7. `Fosil jaringan lunak sangat jarang ditemukan.`
  8. `Ilmu yang mempelajari fosil adalah paleontologi, yang juga merupakan cabang ilmu yang direngkuh arkeologi.`

---

### A. Input ke IndoBERT **Tanpa TF-IDF** (`--mode plm`)

Seluruh 8 kalimat dikirim utuh ke IndoBERT Large P2:

```text
[CLS] Apa yang dimaksud dengan fosil ? [SEP]
Fosil (bahasa Latin: fossa yang berarti "menggali keluar dari dalam tanah") adalah sisa-sisa atau bekas-bekas makhluk hidup yang menjadi batu atau mineral. Untuk menjadi fosil, sisa-sisa hewan atau tanaman ini harus segera tertutup sedimen. Oleh para pakar dibedakan beberapa macam fosil. Ada fosil batu biasa, fosil yang terbentuk dalam batu ambar, fosil ter, seperti yang terbentuk di sumur ter La Brea di Kalifornia. Hewan atau tumbuhan yang dikira sudah punah tetapi ternyata masih ada disebut fosil hidup. Fosil yang paling umum adalah kerangka yang tersisa seperti cangkang, gigi dan tulang. Fosil jaringan lunak sangat jarang ditemukan. Ilmu yang mempelajari fosil adalah paleontologi, yang juga merupakan cabang ilmu yang direngkuh arkeologi.
[SEP]
```
- **Karakteristik input:** 8 kalimat penuh (109 kata). IndoBERT harus memproses seluruh kalimat termasuk kalimat pengalih (contoh jenis fosil, sumur ter La Brea, paleontologi).

---

### B. Input ke IndoBERT **Dengan TF-IDF** (`--mode tfidf_plm`, `top_k = 3`)

Tahap TF-IDF menghitung $\text{sim}(q, s_i)$ antara pertanyaan `"Apa yang dimaksud dengan fosil ?"` dan ke-8 kalimat di atas. Misalkan 3 kalimat dengan skor *cosine similarity* tertinggi adalah **kalimat 1, kalimat 3, dan kalimat 6** (mengandung kata kunci `"fosil"` dan `"yang"` dengan bobot TF-IDF paling padat dibanding panjang kalimatnya). Ketiganya lalu diurutkan kembali sesuai urutan aslinya (`1 → 3 → 6`) dan digabung:

```text
[CLS] Apa yang dimaksud dengan fosil ? [SEP]
Fosil (bahasa Latin: fossa yang berarti "menggali keluar dari dalam tanah") adalah sisa-sisa atau bekas-bekas makhluk hidup yang menjadi batu atau mineral. Oleh para pakar dibedakan beberapa macam fosil. Fosil yang paling umum adalah kerangka yang tersisa seperti cangkang, gigi dan tulang.
[SEP]
```
- **Karakteristik input:** Menyusut dari **8 kalimat (109 kata)** menjadi **3 kalimat (46 kata)** — pengurangan panjang ~58%.
- **Efek pada label training:** Karena kalimat 1 tetap terpilih (*retrieval hit*), *gold answer* masih ada di konteks dan posisi `answer_start` dihitung ulang relatif terhadap teks baru (tetap `83` karena kalimat 1 berada di posisi awal).
- **Efek ke IndoBERT:** Sekuens token jauh lebih pendek (komputasi *self-attention* lebih cepat) dan kalimat pengalih yang tidak relevan dibuang.

---

### C. Ilustrasi Ketika Terjadi *Retrieval Miss* (Sisi Negatif TF-IDF)

Sebaliknya, bayangkan pertanyaan menggunakan **sinonim/parafrasa** yang kata-katanya tidak muncul di kalimat jawaban:
- **Pertanyaan ($q$):** `Cabang keilmuan apa yang meneliti jejak makhluk purba yang membatu?`
- **Kalimat target (kalimat 8):** `Ilmu yang mempelajari fosil adalah paleontologi, yang juga merupakan cabang ilmu yang direngkuh arkeologi.`

Karena kata *"jejak"*, *"makhluk purba"*, dan *"membatu"* tidak sama persis secara leksikal dengan *"fosil"* atau *"paleontologi"*, skor TF-IDF kalimat 8 bisa kalah dari 3 kalimat lain yang kebetulan mengandung kata *"makhluk"* atau *"batu"* (misalnya kalimat 1, 4, dan 5):

```text
[CLS] Cabang keilmuan apa yang meneliti jejak makhluk purba yang membatu? [SEP]
Fosil (bahasa Latin: fossa...) adalah sisa-sisa atau bekas-bekas makhluk hidup yang menjadi batu atau mineral. Ada fosil batu biasa... Hewan atau tumbuhan yang dikira sudah punah...
[SEP]
```

- **Akibatnya:** Kalimat 8 (yang berisi jawaban `"paleontologi"`) **terbuang sebelum sampai ke IndoBERT**.
  - Pada **data training**: instance ini otomatis diubah menjadi `is_impossible = true` agar IndoBERT tidak belajar dari span rusak.
  - Pada **data validasi/uji**: IndoBERT tidak memiliki peluang untuk mengekstrak `"paleontologi"` dan kemungkinan menjawab kosong (`""`), sehingga langsung menurunkan **Exact Match** dan **Token-level F1** (inilah bentuk nyata *error propagation* dari retriever ke reader).

