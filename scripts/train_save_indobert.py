import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path("app/Data")
OUTPUT_DIR = Path("models/intent_model")
MODEL_NAME = "indobenchmark/indobert-base-p1"


def main() -> None:
    with (DATA_DIR / "intent_latih.csv").open(encoding="utf-8", newline="") as f:
        train_rows = list(csv.DictReader(f))

    labels = sorted({r["intent"] for r in train_rows})
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    enc = tokenizer(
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
        TensorDataset(enc["input_ids"], enc["attention_mask"], y_train),
        batch_size=16,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    model.train()
    for epoch in range(1, 5):
        total_loss = 0.0
        for input_ids, mask, targets in loader:
            optimizer.zero_grad()
            out = model(
                input_ids=input_ids.to(device),
                attention_mask=mask.to(device),
                labels=targets.to(device),
            )
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())
        print(f"Epoch {epoch}/4 - Loss: {total_loss / len(loader):.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model IndoBERT berhasil disimpan ke: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()