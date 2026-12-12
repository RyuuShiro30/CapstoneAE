import csv
from pathlib import Path
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from app.preprocessing import clean_text

DATA_DIR = Path("app/Data")


def load_rows(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def benchmark_random_forest(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    manual_rows: list[dict[str, str]],
) -> dict[str, object]:
    vec = TfidfVectorizer(
        preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True, max_features=3000
    )
    X_train = vec.fit_transform([r["teks"] for r in train_rows])
    X_test = vec.transform([r["teks"] for r in test_rows])
    X_manual = vec.transform([r["teks"] for r in manual_rows])

    y_train = [r["intent"] for r in train_rows]
    y_test = [r["intent"] for r in test_rows]
    y_manual = [r["intent"] for r in manual_rows]

    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_test = clf.predict(X_test)
    infer_ms = (time.perf_counter() - t0) / len(test_rows) * 1000
    pred_manual = clf.predict(X_manual)

    return {
        "model": "ML - Random Forest",
        "train_sec": round(train_sec, 2),
        "infer_ms": round(infer_ms, 2),
        "test_acc": round(accuracy_score(y_test, pred_test), 4),
        "test_macro_f1": round(f1_score(y_test, pred_test, average="macro"), 4),
        "manual_macro_f1": round(f1_score(y_manual, pred_manual, average="macro"), 4),
        "report": classification_report(y_test, pred_test, digits=4),
    }


def benchmark_bilstm(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    manual_rows: list[dict[str, str]],
) -> dict[str, object]:
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.random.set_seed(42)
    rng = np.random.default_rng(42)

    labels = sorted({r["intent"] for r in train_rows})
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    y_train = np.array([label2id[r["intent"]] for r in train_rows], dtype=np.int64)
    y_test = [r["intent"] for r in test_rows]
    y_manual = [r["intent"] for r in manual_rows]

    # Konversi teks -> tensor tf.string -> integer token IDs (menghindari dtype str2400 NumPy 2)
    X_train_raw = tf.constant([clean_text(r["teks"]) for r in train_rows], dtype=tf.string)
    X_test_raw = tf.constant([clean_text(r["teks"]) for r in test_rows], dtype=tf.string)
    X_manual_raw = tf.constant([clean_text(r["teks"]) for r in manual_rows], dtype=tf.string)

    seq_len = 24
    vectorizer = layers.TextVectorization(
        max_tokens=2500, output_mode="int", output_sequence_length=seq_len
    )
    vectorizer.adapt(X_train_raw)

    X_train_seq = vectorizer(X_train_raw).numpy()
    X_test_seq = vectorizer(X_test_raw).numpy()
    X_manual_seq = vectorizer(X_manual_raw).numpy()

    # Acak urutan data latih agar validation_split=0.15 mewakili seluruh 4 kelas
    perm = rng.permutation(len(X_train_seq))
    X_train_seq = X_train_seq[perm]
    y_train = y_train[perm]

    model = models.Sequential(
        [
            layers.Input(shape=(seq_len,), dtype="int64"),
            layers.Embedding(input_dim=2500, output_dim=64),
            layers.Bidirectional(layers.LSTM(32, dropout=0.3)),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(len(labels), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(3e-3),
        loss="sparse_categorical_crossentropy",
    )

    t0 = time.perf_counter()
    model.fit(
        X_train_seq, y_train, epochs=25, batch_size=32, validation_split=0.15, verbose=0
    )
    train_sec = time.perf_counter() - t0

    _ = model.predict(X_test_seq[:4], verbose=0)  # warmup
    t0 = time.perf_counter()
    probs_test = model.predict(X_test_seq, verbose=0)
    infer_ms = (time.perf_counter() - t0) / len(test_rows) * 1000

    pred_test = [id2label[int(i)] for i in probs_test.argmax(axis=1)]
    pred_manual = [
        id2label[int(i)]
        for i in model.predict(X_manual_seq, verbose=0).argmax(axis=1)
    ]

    return {
        "model": "DL - BiLSTM",
        "train_sec": round(train_sec, 2),
        "infer_ms": round(infer_ms, 2),
        "test_acc": round(accuracy_score(y_test, pred_test), 4),
        "test_macro_f1": round(f1_score(y_test, pred_test, average="macro"), 4),
        "manual_macro_f1": round(f1_score(y_manual, pred_manual, average="macro"), 4),
        "report": classification_report(y_test, pred_test, digits=4),
    }


def benchmark_indobert(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    manual_rows: list[dict[str, str]],
) -> dict[str, object]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = "indobenchmark/indobert-base-p1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = sorted({r["intent"] for r in train_rows})
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels)
    ).to(device)

    enc_train = tokenizer(
        [r["teks"] for r in train_rows],
        truncation=True,
        padding=True,
        max_length=48,
        return_tensors="pt",
    )
    y_train = torch.tensor(
        [label2id[r["intent"]] for r in train_rows], dtype=torch.long
    )
    loader = DataLoader(
        TensorDataset(enc_train["input_ids"], enc_train["attention_mask"], y_train),
        batch_size=16,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    t0 = time.perf_counter()
    model.train()
    for _ in range(4):
        for input_ids, mask, targets in loader:
            optimizer.zero_grad()
            out = model(
                input_ids=input_ids.to(device),
                attention_mask=mask.to(device),
                labels=targets.to(device),
            )
            out.loss.backward()
            optimizer.step()
    train_sec = time.perf_counter() - t0

    def predict_texts(texts: list[str]) -> tuple[list[str], float]:
        model.eval()
        enc = tokenizer(
            texts, truncation=True, padding=True, max_length=48, return_tensors="pt"
        )
        t_start = time.perf_counter()
        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            ).logits
        elapsed_ms = (time.perf_counter() - t_start) / len(texts) * 1000
        preds = [id2label[int(i)] for i in logits.argmax(dim=-1).cpu().tolist()]
        return preds, elapsed_ms

    y_test = [r["intent"] for r in test_rows]
    y_manual = [r["intent"] for r in manual_rows]

    pred_test, infer_ms = predict_texts([r["teks"] for r in test_rows])
    pred_manual, _ = predict_texts([r["teks"] for r in manual_rows])

    return {
        "model": "Transformer - IndoBERT",
        "train_sec": round(train_sec, 2),
        "infer_ms": round(infer_ms, 2),
        "test_acc": round(accuracy_score(y_test, pred_test), 4),
        "test_macro_f1": round(f1_score(y_test, pred_test, average="macro"), 4),
        "manual_macro_f1": round(f1_score(y_manual, pred_manual, average="macro"), 4),
        "report": classification_report(y_test, pred_test, digits=4),
    }


def main() -> None:
    train_rows = load_rows("intent_latih.csv")
    test_rows = load_rows("intent_uji.csv")
    manual_rows = load_rows("kalimat_uji_manual.csv")

    print("Menjalankan benchmark 1/3: Random Forest...")
    results: list[dict[str, object]] = [
        benchmark_random_forest(train_rows, test_rows, manual_rows)
    ]

    try:
        print("Menjalankan benchmark 2/3: BiLSTM...")
        results.append(benchmark_bilstm(train_rows, test_rows, manual_rows))
    except Exception as exc:
        print(f"[Info] Skip BiLSTM: {exc}")

    try:
        print("Menjalankan benchmark 3/3: IndoBERT (unduh bobot awal ~440 MB jika belum ada)...")
        results.append(benchmark_indobert(train_rows, test_rows, manual_rows))
    except Exception as exc:
        print(f"[Info] Skip IndoBERT: {exc}")

    print("\n=== RINGKASAN PERBANDINGAN MODEL ===")
    header = f"{'Model':<24} | {'Acc Uji':>8} | {'F1 Uji':>8} | {'F1 Manual':>9} | {'Latih (s)':>9} | {'Infer (ms)':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{str(r['model']):<24} | {r['test_acc']:>8.4f} | {r['test_macro_f1']:>8.4f} | "
            f"{r['manual_macro_f1']:>9.4f} | {r['train_sec']:>9.2f} | {r['infer_ms']:>10.2f}"
        )

    for r in results:
        print(f"\n--- Detail Klasifikasi: {r['model']} ---\n{r['report']}")


if __name__ == "__main__":
    main()