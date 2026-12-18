# CapstoneAE

Layanan chatbot pelanggan untuk **Gurami Konsumsi Mang Ujang**, dikembangkan oleh tim **A26-CS181** pada Asah 2026 bersama Dicoding dan GoTo.

## Business Problem and AI Objective

Calon pembeli sering perlu menghubungi pengelola untuk mengetahui produk, harga, dan ketersediaan. Chatbot membantu pembeli rumahan, pelanggan acara keluarga, dan pelaku kuliner menemukan informasi gurame konsumsi. Target model intent adalah mengarahkan pertanyaan pelanggan ke jalur yang tepat, termasuk konfirmasi pesanan dan keluhan melalui WhatsApp. Manfaat yang dituju adalah akses informasi yang lebih cepat dan berkurangnya pertanyaan berulang kepada pengelola.

## Foundation Status

- FastAPI mengarahkan request ke layanan chatbot dengan classifier berbasis aturan, preprocessing bahasa kasual, pemeriksaan permintaan sensitif, jawaban Bahasa Indonesia, dan handoff WhatsApp.
- Validasi input berlapis (`validate_chat_input`) menolak `session_id` atau pesan kosong/spasi, pesan melebihi batas 500 karakter, serta input yang hanya berisi simbol atau karakter non-alfanumerik dengan format respons seragam `400 INVALID_INPUT`.
- Penanganan error global (`app/main.py` & `app/routers/chat.py`) mencatat traceback kegagalan di sisi server melalui `logging` tanpa membocorkan detail exception internal ke pengguna (`503 AI_SERVICE_UNAVAILABLE`).
- Produk yang terverifikasi adalah gurame konsumsi berukuran besar (bobot rata-rata 500–800 gram/ekor atau sekitar 1–2 ekor/kg), dijual per kilogram. Harga, stok, ongkir, jam operasional, alamat, promosi, dan ketentuan terkini memerlukan sumber yang disetujui. Jalur pemesanan meminta pelanggan mengonfirmasi jumlah dan opsi COD atau ambil langsung dengan pengelola.
- Classifier, katalog, retrieval, dan provider dapat dipasang melalui dependency injection. Default berjalan tanpa kredensial eksternal. Histori, model terlatih, katalog aktual, provider proprietary dan RAG aktif masuk tahap berikutnya.

Lihat [Chatbot Architecture](docs/architecture.md) dan [API Contract](docs/api-contract.md).

## Stack and Project Structure

Python 3.11+, FastAPI, Pydantic, Uvicorn, pytest, dan scikit-learn untuk evaluasi offline opsional. Tes diverifikasi pada Python 3.11, 3.13, dan 3.14.

~~~text
app/
  main.py                   Application composition, global exception handlers, and health check
  schemas.py                Existing request and response schemas
  preprocessing.py          Shared Indonesian slang and unit normalization
  routers/chat.py           HTTP adapter and layered input validation
  core/config.py            Environment settings
  services/chat_service.py  Intent routing, response and handoff
  ai/                       Intent, normalization, prompts and guardrails
  integrations/catalog.py   Public product read contract
docs/                       Architecture and API contract
evaluations/datasets/       Synthetic foundation cases
scripts/                    Chat smoke evaluation and model comparison
tests/                      Unit, preprocessing, validation, error handling, and API integration tests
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

File `.env.example` mengaktifkan orkestrasi dan katalog demo. FastAPI membaca [pengetahuan produk](app/Data/pengetahuan_produk.csv) saat startup. FAQ memakai fakta tetap PI001–PI011. Untuk pertanyaan produk dan pemesanan, nilai yang tersedia dari API selalu diutamakan, termasuk stok nol. Jika ada kolom kosong, chatbot memakai PI012–PI020 untuk menjawab dengan bahasa percakapan. Harga dan stok lokal disampaikan sebagai perkiraan. Nomor contoh di CSV tidak ditampilkan atau digunakan untuk pesanan. Tautan WhatsApp menggunakan nomor dari API atau `CHAT_WHATSAPP_NUMBER`. Untuk produksi, atur `CHAT_DEMO_CATALOG=false` dan isi `PRODUCT_API_URL`.

Untuk menguji IndoBERT, pasang PyTorch dan Transformers dari `requirements-eval.txt`, siapkan checkpoint hasil `scripts/train_save_indobert.py`, lalu jalankan Uvicorn dengan `--env-file .env`. Aktifkan `CHAT_USE_ORCHESTRATOR=true`, `CHAT_PROFILE=true`, dan pilih `CHAT_INTENT_BACKEND=bert` atau `bert_int8`. Periksa `model_backend` di `POST /api/v1/chat`. Pesan sederhana bisa langsung dijawab lewat `rule`.

Durasi dalam `Server-Timing` menggunakan milidetik. `total` mengukur handler sampai balasan siap. `intent` mencakup antrean worker, `tokenize` dan `inference`. Tahap yang dilewati tidak muncul. Status cache `shared` berarti beberapa permintaan menunggu pengambilan katalog yang sama.

## Tests and Evaluation

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.evaluate_chat
.\.venv\Scripts\python.exe -m ruff check --select E,F,I --ignore E501 app scripts tests
.\.venv\Scripts\python.exe -m ruff format --check app scripts tests
~~~

Evaluasi lokal melewati **24/24 skenario sintetis**, terdiri dari **8/8** pertanyaan layanan, **12/12** pertanyaan luar topik yang ditolak dengan sopan, dan **4/4** permintaan internal atau pengambilalihan instruksi yang ditolak, serta **77/77 pengujian otomatis `pytest`** (termasuk validasi input berlapis, simulasi timeout, kuota, dan kegagalan provider/server `503`). Skrip smoke mencatat latensi lokal per eksekusi. Hasil ini mengukur perilaku fondasi pada kasus yang diketahui.

### Intent Model Comparison

Gunakan split CSV UTF-8 berkolom `text,intent` setelah data dan label ditinjau oleh Data Science. Intent kandidat didefinisikan di `app/ai/intent.py`. Simpan data privat di lokasi yang dikecualikan dari Git, misalnya `data/raw/`. Pisahkan kelompok percakapan saat membuat split jika tersedia.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m scripts.evaluate_intent --train data/raw/train.csv --test data/raw/test.csv
~~~

Runner memeriksa duplikat dengan `clean_text`, fungsi yang sama untuk classifier berbasis aturan dan fitur TF-IDF. Runner menerima label sementara `lainnya` dari dataset tim untuk evaluasi offline. TF-IDF + Logistic Regression dan TF-IDF + Linear SVM dilatih pada train saja dan memakai holdout yang sama. Output memuat distribusi kelas, akurasi, precision, recall, F1, confusion matrix, dan rata-rata waktu inferensi. Metrik utama yang diusulkan adalah macro F1, dengan kesalahan per kelas, latensi, dan kompleksitas sebagai pertimbangan. Hasil resmi dan pemilihan model menunggu dataset final.

## Data and Resource Attribution

| Source | Purpose and limitation |
| --- | --- |
| Interview dan Use Case UMKM, A26-CS181. Dokumen tim, 23 Oktober 2026. | Sumber primer kebutuhan bisnis dan batas Click-to-Chat. Harga historis dan data kontak internal dikecualikan dari jawaban dan file repo. |
| Checklist Tech Stack Asah 2026, kolom Gen AI, hlm. 1–2. | Acuan penilaian Main Quest dan Side Quest. |
| [Foundation case dataset](evaluations/datasets/foundation_cases.csv) | Contoh sintetis untuk pengujian perilaku dan guardrail. Dataset ini dibatasi untuk pengujian fondasi. |
| [Dataset sementara tim](app/Data/sample_intents.csv) | 24 contoh dengan empat label, termasuk `lainnya`, dari pembaruan preprocessing. Dipakai untuk memeriksa alur teknis. Label final, sumber dan split resmi perlu dikonfirmasi dengan Data Science. |
| Dataset final Data Science dan katalog Full-stack | Menunggu penyerahan data dan kontrak. |
| Runtime | API, validasi, dan serving ASGI. [FastAPI](https://fastapi.tiangolo.com/), [Pydantic](https://docs.pydantic.dev/), [Uvicorn](https://www.uvicorn.org/) |
| Tooling | Evaluasi, komunikasi HTTP in-process, pengujian async, lint, dan format. [scikit-learn](https://scikit-learn.org/stable/), [HTTPX](https://www.python-httpx.org/), [AnyIO](https://anyio.readthedocs.io/), [pytest](https://docs.pytest.org/), [Ruff](https://docs.astral.sh/ruff/) |

## Asah 2026 Checklist

| Main Quest | Status | Evidence or dependency |
| --- | --- | --- |
| MQ-01 Problem definition | DONE | Masalah, pengguna, tujuan model, dan manfaat tercatat di README. |
| MQ-02 Dedicated AI model | BLOCKED | Kontrak classifier dan fallback tersedia. Pelatihan menunggu data dan label dari Data Science. |
| MQ-03 Data preprocessing | PARTIAL | Preprocessing bersama dipakai pada routing dan pipeline TF-IDF. Tes tim lulus. Validasi pada dataset final masih diperlukan. |
| MQ-04 Attribution | DONE | Sumber, jenis data, dan batas penggunaan tahap ini didokumentasikan. |
| MQ-05 Proprietary model API | SCAFFOLDED | Kontrak provider dan guardrail diuji lewat mock. Menunggu vendor, kebijakan data, dan kredensial. |
| MQ-06 Model comparison | SCAFFOLDED | Runner dua model tersedia. Hasil resmi dan pemilihan model menunggu dataset. |
| MQ-07 REST serving | PARTIAL | Endpoint dan Swagger lulus uji lokal. Model terlatih, deployment dan akses backend Full-stack belum diverifikasi. |

| Relevant Side Quest | Status | Evidence or dependency |
| --- | --- | --- |
| Distribusi kelas, imbalance, tuning, dan data uji | SCAFFOLDED | Runner memakai split terpisah dan melaporkan distribusi. Penanganan imbalance dan tuning mengikuti analisis data. |
| Empat atau lebih intent dengan routing | PARTIAL | Delapan jalur internal dalam fallback. Model terlatih dan label final menunggu Data Science. |
| Embedding, vector database, dan RAG | SCAFFOLDED | Titik integrasi retrieval dan desain pipeline tersedia. Pemilihan embedding dan index masuk tahap berikutnya. |
| Prompt terstruktur dan few-shot | DONE | Prompt memisahkan data pengguna dari instruksi dan memuat contoh terkontrol. |
| Penolakan di luar konteks | DONE | 12/12 kasus sintetis ditolak pada evaluasi lokal. |
| Error input, timeout, kuota, dan API docs | DONE | Lulus 77/77 tes lokal (validasi input berlapis, global exception handler + logging, simulasi timeout/kuota/crash provider) dan Swagger tersedia. |
| Kontrak dengan Full-stack dan kanal UMKM | PARTIAL | Kontrak v1 dan flag Click-to-Chat tersedia. Verifikasi tim dan tautan aktif menunggu integrasi. |
| Model pendukung dan model generatif lokal | NOT STARTED | Opsional jika kebutuhan dan sumber dayanya disepakati. |

## Roadmap

1. Finalisasi label dan split Data Science. Jalankan perbandingan, tinjau error per kelas, kalibrasi ambang, lalu pasang model.
2. Sepakati katalog baca, tujuan Click-to-Chat, origin, dan contoh error bersama Full-stack.
3. Pasang provider proprietary dan pipeline retrieval. Ukur kualitas, relevansi, biaya, latensi, dan ketahanan guardrail.
4. Siapkan deployment, monitoring, akses dari backend Full-stack, dan UAT dengan UMKM.

Risiko utama adalah cakupan aturan terhadap parafrasa, schema error Swagger yang berbeda dari runtime sejak baseline, serta ketiadaan sumber resmi untuk memverifikasi harga dan stok saat ini.

## Contributors and AI Disclosure

Tim A26-CS181. Fondasi chatbot dikerjakan untuk bagian AI Engineer:
- Muhammad Enzi Herwi, dengan bantuan Codex untuk audit, implementasi, dokumentasi, dan pengujian.
- Muhammad Annora Ega Prasetyo, untuk kerangka REST API & Swagger (`RestAPI`), preprocessing data teks Bahasa Indonesia & normalisasi satuan (`Preprocessing-Data-Teks`), validasi input berlapis (`Feat/input-validation`), penanganan error global & logging server (`Feat/Error-handling`), serta unit test otomatis (`pytest`) dengan bantuan Gemini untuk implementasi, pengujian, dan dokumentasi.
