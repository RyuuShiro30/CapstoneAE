# CapstoneAE

Layanan chatbot pelanggan untuk **Gurami Konsumsi Mang Ujang**, dikembangkan oleh tim **A26-CS181** pada Asah 2026 bersama Dicoding dan GoTo.

## Business Problem and AI Objective

Calon pembeli sering perlu menghubungi pengelola untuk mengetahui produk, harga, dan ketersediaan. Chatbot membantu pembeli rumahan, pelanggan acara keluarga, dan pelaku kuliner menemukan informasi gurame konsumsi. Target model intent adalah mengarahkan pertanyaan pelanggan ke jalur yang tepat, termasuk konfirmasi pesanan dan keluhan melalui WhatsApp. Manfaat yang dituju adalah akses informasi yang lebih cepat dan berkurangnya pertanyaan berulang kepada pengelola.

## Foundation Status

- FastAPI mengarahkan request ke layanan chatbot dengan orkestrasi aktif yang memadukan model klasifikasi intent **IndoBERT** (beserta fallback berbasis aturan), preprocessing bahasa kasual, pemeriksaan permintaan sensitif, **in-memory TF-IDF + cosine similarity retriever** atas basis pengetahuan produk, integrasi **API katalog produk live**, generasi jawaban Bahasa Indonesia melalui **Gemini API**, dan handoff WhatsApp.
- Validasi input berlapis (`validate_chat_input`) menolak `session_id` atau pesan kosong/spasi, pesan melebihi batas 500 karakter, serta input yang hanya berisi simbol atau karakter non-alfanumerik dengan format respons seragam `400 INVALID_INPUT`.
- Penanganan error global (`app/main.py` & `app/routers/chat.py`) mencatat traceback kegagalan di sisi server melalui `logging` tanpa membocorkan detail exception internal ke pengguna (`503 AI_SERVICE_UNAVAILABLE`).
- Produk yang terverifikasi adalah gurame konsumsi berukuran besar (bobot rata-rata 500–800 gram/ekor atau sekitar 1–2 ekor/kg), dijual per kilogram. Harga, stok, ongkir, jam operasional, alamat, promosi, dan ketentuan terkini memerlukan sumber yang disetujui. Jalur pemesanan meminta pelanggan mengonfirmasi jumlah dan opsi COD atau ambil langsung dengan pengelola.
- Classifier, katalog, retrieval, dan provider dapat dipasang melalui dependency injection. Default kode tetap dapat berjalan tanpa kredensial eksternal. Pada lingkungan **production**, layanan telah aktif online melalui HTTPS (FastAPI + Uvicorn via `systemd` di balik Nginx reverse proxy dan SSL Certbot):
  - **Base URL:** `https://chatbot-api.pathwayapp.tech`
  - **Swagger UI:** `https://chatbot-api.pathwayapp.tech/docs`
  - **Health Check (`GET`):** `https://chatbot-api.pathwayapp.tech/health` → `{"status":"ok","service":"gurami-mang-ujang-ai"}`
  - **Chat Endpoint (`POST`):** `https://chatbot-api.pathwayapp.tech/api/v1/chat`
  - **Hasil uji live (`curl`):** `200 OK` dengan `"intent":"tanya_produk"`, `"confidence":0.9973`, `"model_backend":"bert"`, `"redirect_whatsapp":false`, dan jawaban harga/stok live dari API produk (*"Harga Ikan Gurame Segar saat ini Rp47.500 per kg. Stok yang tercatat saat ini 29 kg."*). Uji Swagger UI mengembalikan `200 OK` dengan `"confidence":0.9965` dan `"model_backend":"bert"`.
  - **Catatan RAG:** `app/ai/rag_pipeline.py` menggunakan retriever vektor *in-memory* murni Python (sublinear TF, smoothed IDF, normalisasi L2, *cosine similarity*, `min_score=0.08`) tanpa vector database eksternal (seperti ChromaDB/FAISS) atau model dense embedding terpisah agar ringan dijalankan di VPS.

Lihat [Chatbot Architecture](docs/architecture.md) dan [API Contract](docs/api-contract.md).

## Stack and Project Structure

Python 3.11+, FastAPI (`0.165.0`), Pydantic (`2.14.4`), Uvicorn (`0.54.0`), HTTPX, python-dotenv, PyTorch, Transformers (`indobenchmark/indobert-base-p1`), Google Gemini API, pytest, Ruff, scikit-learn (`1.9.1`) dan TensorFlow untuk evaluasi/benchmark offline. Tes diverifikasi pada Python 3.11, 3.13, dan 3.14. Deployment production menggunakan Uvicorn (`systemd`), Nginx reverse proxy, dan SSL Certbot.

~~~text
app/
  main.py                         Application composition, global exception handlers, and health check
  schemas.py                      Existing request and response schemas
  preprocessing.py                Shared Indonesian slang and unit normalization
  Data/
    intent_latih.csv              Final training intent dataset (640 rows)
    intent_uji.csv                Final holdout test intent dataset (160 rows)
    kalimat_uji_manual.csv        Manual test sentences dataset (60 rows)
    pengetahuan_produk.csv        Product knowledge base for RAG & FAQ (20 rows)
    sample_intents.csv            Initial foundation sample dataset (24 rows)
  routers/chat.py                 HTTP adapter and layered input validation
  core/
    config.py                     Environment settings
    profiling.py                  Server-Timing latency profiling helper
  services/
    chat_service.py               Intent routing, response and handoff
    pipeline_orchestrator.py      Orchestration for intent, FAQ, catalog, RAG, and generation
  ai/
    generation.py                 Prompt building and generation wrapper
    guardrails.py                 Sensitive request and out-of-scope guards
    intent.py                     Intent definitions and rule fallback
    intent_router.py              Intent-to-flow routing
    model_registry.py             IndoBERT / classifier backend loader
    rag_pipeline.py               In-memory TF-IDF + cosine similarity retriever
    text.py                       Text utilities
  integrations/
    catalog.py                    Public product read contract
    llm_client.py                 Google Gemini API client integration
    product_api_client.py         Live product API client with cache and fallback
    whatsapp.py                   WhatsApp handoff helper
docs/                             Architecture and API contract
evaluations/datasets/             Synthetic foundation cases
models/                           Local/server fine-tuned model folder (.gitkeep in Git)
scripts/
  check_dataset_balance.py        Dataset class balance, composition, and leakage audit
  compare_3_model.py              3-model benchmark (Random Forest, BiLSTM, IndoBERT)
  evaluate_chat.py                Chat smoke evaluation and guardrail check
  evaluate_intent.py              Legacy baseline evaluator (TF-IDF + LogReg/SVM)
  train_save_indobert.py          IndoBERT fine-tuning and checkpoint export script
  tune_indobert.py                Per-epoch IndoBERT tuning progression (seed=42)
tests/                            13 test modules (unit, preprocessing, RAG, balance, routing, registry, profiling, validation, error handling, WhatsApp/orchestrator, API)
~~~

## Local Setup

Jalankan dari root repo di PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
~~~

Pada Linux/macOS gunakan `.venv/bin/python`. Server lokal memakai `http://127.0.0.1:8000` dan Swagger tersedia di `/docs`.

~~~powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/chat -ContentType 'application/json' -Body '{"session_id":"demo-01","message":"Mau pesan gurame 2 kilogram"}'
~~~

Untuk melatih dan menyimpan checkpoint IndoBERT secara lokal ke `models/intent_model/` (bobot model dikecualikan dari Git):

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m scripts.train_save_indobert
~~~

Untuk menguji layanan production langsung dari terminal (Windows CMD):

~~~cmd
curl https://chatbot-api.pathwayapp.tech/health
curl -X POST https://chatbot-api.pathwayapp.tech/api/v1/chat -H "Content-Type: application/json" -d "{\"session_id\":\"tes-cmd-1\",\"message\":\"Berapa harga dan stok gurame saat ini?\"}"
~~~

### Environment

Pengaturan dibaca saat aplikasi dibuat. Untuk memakai file lokal, salin `.env.example` menjadi `.env` dan tambahkan `--env-file .env` saat menjalankan Uvicorn.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `CHAT_CORS_ORIGINS` | `*` | Daftar origin dipisah koma. Untuk deployment, isi origin frontend yang disepakati. |
| `CHAT_CORS_ALLOW_CREDENTIALS` | `true` | Default kompatibilitas. Gunakan `false` jika frontend tidak membutuhkan credentials lintas origin. |
| `CHAT_INTENT_MIN_CONFIDENCE` | `0.60` | Ambang classifier yang melaporkan confidence. |
| `CHAT_EXTERNAL_TIMEOUT_SECONDS` | `2.0` | Timeout tiap panggilan adapter opsional. |
| `CHAT_USE_ORCHESTRATOR` | `false` | Aktifkan klasifikasi intent, FAQ, katalog dan RAG bersyarat. |
| `CHAT_DEMO_CATALOG` | `false` | Saat orkestrasi aktif, lengkapi data API yang kosong dari katalog demo lokal. |
| `CHAT_INTENT_BACKEND` | `auto` | `bert` memuat checkpoint di `models/intent_model/`. `bert_int8` mengkuantisasi lapisan linear di memori saat startup CPU. Keduanya memerlukan checkpoint. |
| `CHAT_PROFILE` | `false` | Tambahkan header `Server-Timing` pada respons chat untuk pengukuran lokal. |
| `PRODUCT_API_CACHE_TTL_SEC` | `30` | Masa berlaku data dari `PRODUCT_API_URL` dalam detik. Nilai nol menonaktifkan cache. |
| `PRODUCT_API_URL` | Lihat `.env.example` | Endpoint API katalog produk live (production memakai `https://developer.kanvaz.web.id/api/v1/product`). |
| `PRODUCT_API_TIMEOUT_SEC` | `2.5` (disetel `5` di prod) | Batas timeout pemanggilan API produk live; dinaikkan ke `5` di VPS setelah sempat terjadi `ReadTimeout` sesaat (tetap aman dengan fallback `200 OK`). |
| `GEMINI_API_KEY` | Lihat `.env.example` | Kredensial Google Gemini API untuk generasi balasan (hanya disimpan di `.env` server, tidak di-commit ke Git). |
| `CHAT_WHATSAPP_NUMBER` | Lihat `.env.example` | Nomor WhatsApp fallback untuk tautan handoff jika nomor tidak dikirim dari API produk. |

File `.env.example` mengaktifkan orkestrasi dan katalog demo. FastAPI membaca [pengetahuan produk](app/Data/pengetahuan_produk.csv) saat startup. FAQ memakai fakta tetap PI001–PI011. Untuk pertanyaan produk dan pemesanan, nilai yang tersedia dari API selalu diutamakan, termasuk stok nol. Jika ada kolom kosong, chatbot memakai PI012–PI020 untuk menjawab dengan bahasa percakapan. Harga dan stok lokal disampaikan sebagai perkiraan. Nomor contoh di CSV tidak ditampilkan atau digunakan untuk pesanan. Tautan WhatsApp menggunakan nomor dari API atau `CHAT_WHATSAPP_NUMBER`. Untuk produksi, atur `CHAT_DEMO_CATALOG=false` dan isi `PRODUCT_API_URL`.

Untuk menguji IndoBERT, pasang PyTorch dan Transformers dari `requirements-eval.txt`, siapkan checkpoint hasil `scripts/train_save_indobert.py`, lalu jalankan Uvicorn dengan `--env-file .env`. Aktifkan `CHAT_USE_ORCHESTRATOR=true`, `CHAT_PROFILE=true`, dan pilih `CHAT_INTENT_BACKEND=bert` atau `bert_int8`. Periksa `model_backend` di `POST /api/v1/chat`. Pesan sederhana bisa langsung dijawab lewat `rule`.

Durasi dalam `Server-Timing` menggunakan milidetik. `total` mengukur handler sampai balasan siap. `intent` mencakup antrean worker, `tokenize` dan `inference`. Tahap yang dilewati tidak muncul. Status cache `shared` berarti beberapa permintaan menunggu pengambilan katalog yang sama.

## Tests and Evaluation

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.evaluate_chat
.\.venv\Scripts\python.exe -m scripts.check_dataset_balance
.\.venv\Scripts\python.exe -m ruff check --select E,F,I --ignore E501 app scripts tests
.\.venv\Scripts\python.exe -m ruff format --check app scripts tests
~~~

Hasil pengujian lokal terkini:
- **Evaluasi skenario & guardrails (`scripts.evaluate_chat`):** lulus **24/24 skenario sintetis** (`failed_case_ids: []`), terdiri dari **8/8** pertanyaan layanan (`in_domain`), **12/12** pertanyaan luar topik yang ditolak dengan sopan (`out_of_domain`), dan **4/4** permintaan internal atau pengambilalihan instruksi yang ditolak (`guardrail`), dengan latensi lokal median **3.15 ms** dan maks **29.362 ms**.
- **Automated unit & integration tests (`pytest`):** lulus **131/131 pengujian** dalam **5.07 detik** (mencakup validasi input berlapis, preprocessing, RAG in-memory, audit keseimbangan dataset, routing, registry model, profiling, WhatsApp/orchestrator, global exception handler, serta simulasi timeout, kuota, dan kegagalan provider/server `503`).

### Intent Model Comparison

**Perbandingan Baseline Fondasi (`scripts/evaluate_intent.py`):**
Gunakan split CSV UTF-8 berkolom `text,intent` setelah data dan label ditinjau oleh Data Science. Intent kandidat didefinisikan di `app/ai/intent.py`. Simpan data privat di lokasi yang dikecualikan dari Git, misalnya `data/raw/`. Pisahkan kelompok percakapan saat membuat split jika tersedia.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m scripts.evaluate_intent --train data/raw/train.csv --test data/raw/test.csv
~~~

Runner ini memeriksa duplikat dengan `clean_text`, fungsi yang sama untuk classifier berbasis aturan dan fitur TF-IDF, serta menerima label sementara `lainnya` untuk evaluasi offline (`TF-IDF + Logistic Regression` vs `TF-IDF + Linear SVM`). Karena dataset final memakai kolom `teks` dan label `lain_lain`, audit dan perbandingan model final dijalankan dengan `scripts/check_dataset_balance.py` dan `scripts/compare_3_model.py`.

**Audit Keseimbangan Kelas & Kebocoran Data (`python -m scripts.check_dataset_balance`):**

| Dataset | Total | `keluhan` | `lain_lain` | `pemesanan` | `tanya_produk` | Komposisi `cara_buat` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `app/Data/intent_latih.csv` | 640 | 160 | 160 | 160 | 160 | 160 `templat` per kelas (`sumber_data: sintetis`) |
| `app/Data/intent_uji.csv` | 160 | 40 | 40 | 40 | 40 | 25 `templat` + 15 `tulis_manual` per kelas |
| `app/Data/kalimat_uji_manual.csv` | 60 | 15 | 15 | 15 | 15 | Kalimat uji manual independen |

- **Keseimbangan kelas:** seluruh dataset memiliki rasio seimbang sempurna (**1:1 / 25% per kelas**), sehingga **tidak diperlukan oversampling, undersampling, maupun class weighting**.
- **Audit kebocoran data (*train vs test*):** overlap teks ternormalisasi (`clean_text`) = **0**, overlap `id_kelompok` = **0**.
- **Basis pengetahuan (`app/Data/pengetahuan_produk.csv`):** **20 baris** (**11** `tetap`, **9** `berubah`).

**Konfigurasi Training IndoBERT (`scripts/train_save_indobert.py` & `scripts/compare_3_model.py`):**
- **Base model:** `indobenchmark/indobert-base-p1` (`AutoModelForSequenceClassification`, 4 kelas: `keluhan`, `lain_lain`, `pemesanan`, `tanya_produk`)
- **Tokenisasi:** `truncation=True`, `padding=True`, `max_length=48`
- **Optimizer & hyperparameter:** `AdamW`, learning rate `3e-5`, `batch_size=16` (`shuffle=True`), `epochs=4`

**Hasil Benchmark 3 Model (`python -m scripts.compare_3_model`):**

~~~powershell
.\.venv\Scripts\python.exe -m scripts.compare_3_model
~~~

| Model | Acc Uji | Macro F1 Uji | Macro F1 Manual | Waktu Latih (s) | Latensi Inferensi (ms/teks) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ML - Random Forest (TF-IDF) | 0.6562 | 0.6508 | 0.7400 | 0.97 | 0.86 |
| DL - BiLSTM (`epochs=25`, `batch_size=32`, `val_split=0.15`) | 0.7500 | 0.7454 | 0.8301 | 24.01 | 4.66 |
| **Transformer - IndoBERT (`epochs=4`, `lr=3e-5`)** | **0.8750** | **0.8747** | **0.9003** | 551.80 | 29.07 |

**Detail Klasifikasi per Kelas (`intent_uji.csv`, 160 baris):**

| Model | Intent | Precision | Recall | F1-score | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| ML - Random Forest | `keluhan` | 0.8182 | 0.4500 | 0.5806 | 40 |
| ML - Random Forest | `lain_lain` | 0.5714 | 0.8000 | 0.6667 | 40 |
| ML - Random Forest | `pemesanan` | 0.6977 | 0.7500 | 0.7229 | 40 |
| ML - Random Forest | `tanya_produk` | 0.6410 | 0.6250 | 0.6329 | 40 |
| DL - BiLSTM | `keluhan` | 0.8372 | 0.9000 | 0.8675 | 40 |
| DL - BiLSTM | `lain_lain` | 0.8000 | 0.5000 | 0.6154 | 40 |
| DL - BiLSTM | `pemesanan` | 0.8250 | 0.8250 | 0.8250 | 40 |
| DL - BiLSTM | `tanya_produk` | 0.5962 | 0.7750 | 0.6739 | 40 |
| **Transformer - IndoBERT** | `keluhan` | **0.9459** | **0.8750** | **0.9091** | 40 |
| **Transformer - IndoBERT** | `lain_lain` | **0.9189** | **0.8500** | **0.8831** | 40 |
| **Transformer - IndoBERT** | `pemesanan` | **0.8298** | **0.9750** | **0.8966** | 40 |
| **Transformer - IndoBERT** | `tanya_produk` | **0.8205** | **0.8000** | **0.8101** | 40 |
| **Transformer - IndoBERT** | **Macro avg** | **0.8788** | **0.8750** | **0.8747** | **160** |
| **Transformer - IndoBERT** | **Weighted avg** | **0.8788** | **0.8750** | **0.8747** | **160** |

**Alasan Pemilihan Model Terbaik:**
**IndoBERT** dipilih untuk deployment production karena unggul **+21,88 poin persentase akurasi uji** (`0.8750` vs `0.6562`) dan **+22,39 poin Macro F1 uji** (`0.8747` vs `0.6508`) dibanding Random Forest, serta unggul **+12,50 poin akurasi uji** (`0.7500`) dan **+12,93 poin Macro F1 uji** (`0.7454`) dibanding BiLSTM. Pada kalimat uji manual, IndoBERT juga meraih Macro F1 tertinggi (`0.9003`), unggul `+16,03` poin dari Random Forest (`0.7400`) dan `+7,02` poin dari BiLSTM (`0.8301`). Recall tinggi pada `pemesanan` (`0.9750`) dan precision tinggi pada `keluhan` (`0.9459`) menjaga agar permintaan transaksi dan keluhan diarahkan secara akurat ke WhatsApp admin. Meski waktu latih di CPU paling lama (`551.80 detik`), waktu inferensinya tetap **`29.07 ms/teks`**—sangat memadai untuk layanan chatbot real-time.

**Pengaruh Penyetelan Jumlah Epoch pada IndoBERT (`python -m scripts.tune_indobert`):**

Eksperimen tambahan dilakukan dengan `seed=42` terkunci (`lr=3e-5`, `batch_size=16`, `max_length=48`) tanpa menimpa checkpoint `models/intent_model/` untuk mengukur pengaruh jumlah epoch terhadap konvergensi dan performa evaluasi:

~~~powershell
.\.venv\Scripts\python.exe -m scripts.tune_indobert
~~~

| Epoch | Train Loss | Acc Uji | Macro F1 Uji | Macro F1 Manual |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5580 | 0.8688 | 0.8682 | 0.9328 |
| 2 | 0.0249 | 0.8875 | 0.8888 | 0.9154 |
| 3 | 0.0184 | 0.8938 | 0.8947 | 0.9335 |
| **4** | **0.0113** | **0.9062** | **0.9040** | **0.9493** |

- Dari Epoch 1 ke Epoch 4, training loss turun **`0.5580` → `0.0113`** (~98%), akurasi uji meningkat **+3,74 poin persentase** (`0.8688` → `0.9062`), Macro F1 uji naik **+3,58 poin** (`0.8682` → `0.9040`), dan Macro F1 uji manual naik **+1,65 poin** (`0.9328` → `0.9493`) setelah sempat berfluktuasi tipis di Epoch 2 (`0.9154`).
- Perbedaan skor Epoch 4 terhadap `compare_3_model.py` (`0.8750` / `0.8747`) terjadi karena penguncian random seed (`seed=42`) pada `scripts/tune_indobert.py`.
- *Catatan metodologi:* metrik per epoch diamati langsung pada data uji (`intent_uji.csv` dan `kalimat_uji_manual.csv`) untuk memantau progres pembelajaran; untuk seleksi hyperparameter ketat pada iterasi berikutnya disarankan memakai *validation split* terpisah dari data latih.

*Catatan teknis:* Peringatan `num_labels=4` dan status `MISSING` pada `classifier.weight`/`classifier.bias` saat memuat checkpoint dasar `indobenchmark/indobert-base-p1` bersifat normal karena layer kepala klasifikasi diinisialisasi ulang untuk 4 kelas sebelum fine-tuning. PyTorch di `scripts/compare_3_model.py` tidak mengunci global random seed sehingga metrik dapat sedikit bervariasi antar eksekusi, sedangkan `scripts/tune_indobert.py` mengunci `seed=42`.

## Data and Resource Attribution

| Source | Purpose and limitation |
| --- | --- |
| Interview dan Use Case UMKM, A26-CS181. Dokumen tim, 23 Oktober 2026. | Sumber primer kebutuhan bisnis dan batas Click-to-Chat. Harga historis dan data kontak internal dikecualikan dari jawaban dan file repo. |
| Checklist Tech Stack Asah 2026, kolom Gen AI, hlm. 1–2. | Acuan penilaian Main Quest dan Side Quest. |
| [Foundation case dataset](evaluations/datasets/foundation_cases.csv) | Contoh sintetis untuk pengujian perilaku dan guardrail. |
| [Dataset sementara tim](app/Data/sample_intents.csv) | 24 contoh awal dengan empat label, termasuk `lainnya`, untuk verifikasi alur teknis fondasi. |
| Dataset intent final ([`intent_latih.csv`](app/Data/intent_latih.csv), [`intent_uji.csv`](app/Data/intent_uji.csv), [`kalimat_uji_manual.csv`](app/Data/kalimat_uji_manual.csv)) | 640 data latih (`templat` sintetis), 160 data uji (100 `templat` + 60 `tulis_manual`), dan 60 kalimat uji manual untuk 4 kelas (`keluhan`, `lain_lain`, `pemesanan`, `tanya_produk`), seimbang 1:1 dengan overlap 0. |
| [Basis pengetahuan produk](app/Data/pengetahuan_produk.csv) | 20 baris fakta UMKM (11 tetap `PI001–PI011`, 9 berubah `PI012–PI020`) untuk FAQ dan retrieval RAG in-memory. |
| API Produk Live (`https://developer.kanvaz.web.id/api/v1/product`) | Sumber data dinamis harga dan stok ikan gurame terkini di lingkungan production. |
| Pretrained Model & Generative AI API | [IndoBERT (`indobenchmark/indobert-base-p1`)](https://huggingface.co/indobenchmark/indobert-base-p1) untuk klasifikasi intent dan Google Gemini API untuk generasi jawaban Bahasa Indonesia. |
| Runtime | API, validasi, serving ASGI, klien HTTP, dan konfigurasi environment. [FastAPI](https://fastapi.tiangolo.com/), [Pydantic](https://docs.pydantic.dev/), [Uvicorn](https://www.uvicorn.org/), [HTTPX](https://www.python-httpx.org/), python-dotenv |
| ML & Tooling | Pelatihan, benchmark, evaluasi, pengujian async, lint, dan format. [PyTorch](https://pytorch.org/), [Transformers](https://huggingface.co/docs/transformers/), [TensorFlow](https://www.tensorflow.org/), [scikit-learn](https://scikit-learn.org/stable/), [AnyIO](https://anyio.readthedocs.io/), [pytest](https://docs.pytest.org/), [Ruff](https://docs.astral.sh/ruff/) |

## Asah 2026 Checklist

| Main Quest | Status | Evidence or dependency |
| --- | --- | --- |
| MQ-01 Problem definition | DONE | Masalah, pengguna, tujuan model, dan manfaat tercatat di bagian `Business Problem and AI Objective`. |
| MQ-02 Dedicated AI model | DONE | Model IndoBERT (`indobenchmark/indobert-base-p1`) dilatih via `scripts/train_save_indobert.py` dan aktif melayani `POST /api/v1/chat` (`"model_backend": "bert"`). |
| MQ-03 Data preprocessing | DONE | `app/preprocessing.py` (`clean_text`, normalisasi slang & satuan) digunakan konsisten pada routing, retrieval, audit kebocoran data, dan evaluasi. |
| MQ-04 Attribution | DONE | Sumber wawancara, dataset final, basis pengetahuan, API produk live, IndoBERT, Gemini API, runtime, dan library terdokumentasi di `Data and Resource Attribution`. |
| MQ-05 Proprietary model API | DONE | Integrasi Google Gemini API (`app/integrations/llm_client.py`) aktif pada layanan production `POST /api/v1/chat`. |
| MQ-06 Model comparison | DONE | Benchmark 3 model (Random Forest, BiLSTM, IndoBERT) pada split yang sama beserta alasan pemilihan IndoBERT tercatat di `Intent Model Comparison`. |
| MQ-07 REST serving | DONE | FastAPI aktif online HTTPS di `https://chatbot-api.pathwayapp.tech`, Swagger UI di `/docs`, `GET /health`, dan `POST /api/v1/chat` terverifikasi `200 OK`. |

| Relevant Side Quest | Status | Evidence or dependency |
| --- | --- | --- |
| Distribusi kelas, imbalance, tuning, dan data uji | DONE | Audit `check_dataset_balance.py` menunjukkan kelas seimbang 1:1 (640/160/60) dan overlap 0; benchmark 3 model (`compare_3_model.py`) menempatkan IndoBERT tertinggi (Acc `0.8750`, Macro F1 `0.8747`, F1 manual `0.9003`); eksperimen progres epoch (`tune_indobert.py`, `seed=42`) menunjukkan peningkatan Epoch 1 (`F1 uji 0.8682`, `F1 manual 0.9328`) → Epoch 4 (`Acc 0.9062`, `F1 uji 0.9040`, `F1 manual 0.9493`). |
| Empat atau lebih intent dengan routing | DONE | 4 intent final (`tanya_produk`, `pemesanan`, `keluhan`, `lain_lain`) diprediksi oleh IndoBERT dan diarahkan melalui `app/ai/intent_router.py` (dengan jalur internal & fallback aturan). |
| Embedding, vector database, dan RAG | PARTIAL (in-memory) | Menggunakan custom in-memory TF-IDF + cosine similarity (`app/ai/rag_pipeline.py`) atas `pengetahuan_produk.csv` yang dipadukan API produk live dan Gemini API (tanpa vector database eksternal seperti ChromaDB/FAISS atau model dense embedding terpisah). |
| Prompt terstruktur dan few-shot | DONE | Prompt memisahkan data pengguna dari instruksi dan memuat contoh terkontrol (`app/ai/generation.py` & `app/ai/rag_pipeline.py`). |
| Penolakan di luar konteks | DONE | `scripts/evaluate_chat.py` lulus **12/12** kasus luar topik (`out_of_domain`) dan **4/4** pengambilalihan instruksi (`guardrail`), dengan latensi lokal median `3.15 ms` dan maks `29.362 ms`. |
| Error input, timeout, kuota, dan API docs | DONE | Lulus **131/131** pengujian otomatis `pytest` (5.07s), validasi `400 INVALID_INPUT`, fallback `ReadTimeout` API produk `200 OK`, global handler `503 AI_SERVICE_UNAVAILABLE`, dan Swagger UI online (`/docs`). |
| Kontrak dengan Full-stack dan kanal UMKM | DONE | Kontrak v1 (`docs/api-contract.md`), 4 URL production, CORS terbuka untuk integrasi, dan flag `redirect_whatsapp` (Click-to-Chat WhatsApp admin). |
| Model pendukung dan model generatif lokal | NOT STARTED | Opsional; tidak diimplementasikan pada cabang final ini. |

## Roadmap

1. Memperketat `CHAT_CORS_ORIGINS` dari `*` ke domain frontend final setelah integrasi penuh tim Full-Stack selesai, serta memastikan nomor WhatsApp admin final (`CHAT_WHATSAPP_NUMBER` / API produk) telah sesuai.
2. Mengevaluasi kasus salah klasifikasi pada kelas `tanya_produk` (F1 `0.8101`), memisahkan *validation split* khusus untuk seleksi hyperparameter ketat, dan menambahkan *confusion matrix* pada `scripts/compare_3_model.py` untuk iterasi dataset berikutnya.
3. Menjalankan UAT end-to-end bersama pengelola UMKM untuk memantau kualitas jawaban Gemini, relevansi retrieval, latensi produksi (`Server-Timing`), dan stabilitas API katalog live.
4. Evaluasi opsional penggunaan vector database eksternal (mis. ChromaDB/FAISS) dengan dense embedding serta model pendukung (mis. analisis sentimen ulasan) apabila skala basis pengetahuan dan kebutuhan bisnis bertambah.

Risiko utama yang perlu dipantau adalah variasi parafrasa pelanggan di kelas `tanya_produk`, schema error Swagger bawaan yang berbeda dari runtime sejak baseline, ketergantungan pada latensi/ketersediaan API katalog eksternal (`PRODUCT_API_URL`), serta penguncian origin CORS setelah rilis final.

## Contributors and AI Disclosure

Tim A26-CS181. Pengerjaan bagian AI Engineer:
- Muhammad Enzi Herwi, untuk audit, implementasi, dokumentasi, dan pengujian, termasuk pengembangan sistem RAG (`app/ai/rag_pipeline.py`), pengembangan model chatbot dan alur orkestrasi, optimalisasi chatbot (seperti profiling latensi `Server-Timing`, cache katalog produk, dan opsi kuantisasi `bert_int8`), pemeriksaan keseimbangan data (`scripts/check_dataset_balance.py`), serta membantu pelatihan dan penyiapan model IndoBERT (`scripts/train_save_indobert.py`), dengan bantuan Codex.
- Muhammad Annora Ega Prasetyo, untuk kerangka REST API & Swagger (`RestAPI`), preprocessing data teks Bahasa Indonesia & normalisasi satuan (`Preprocessing-Data-Teks`), validasi input berlapis (`Feat/input-validation`), penanganan error global & logging server (`Feat/Error-handling`), deployment production HTTPS, verifikasi hasil audit dataset, benchmark perbandingan 3 model (`scripts/compare_3_model.py`), eksperimen tuning epoch IndoBERT (`scripts/tune_indobert.py`), pembaruan dokumentasi README, serta unit test otomatis (`pytest`), dengan bantuan Gemini untuk implementasi, pengujian, dan dokumentasi.