import csv
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path("app/Data")
MODEL_NAME = "indobenchmark/indobert-base-p1"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rows(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate(model, tokenizer, rows, id2label, device, max_length=48):
    model.eval()
    texts = [r["teks"] for r in rows]
    y_true = [r["intent"] for r in rows]
    enc = tokenizer(
        texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).logits
    y_pred = [id2label[int(i)] for i in logits.argmax(dim=-1).cpu().tolist()]
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def main() -> None:
    set_seed(42)
    train_rows = load_rows("intent_latih.csv")
    test_rows = load_rows("intent_uji.csv")
    manual_rows = load_rows("kalimat_uji_manual.csv")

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
    y_train = torch.tensor([label2id[r["intent"]] for r in train_rows], dtype=torch.long)
    loader = DataLoader(
        TensorDataset(enc["input_ids"], enc["attention_mask"], y_train),
        batch_size=16,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

    print("Epoch | Loss   | Acc Uji | F1 Uji | F1 Manual")
    print("-" * 47)
    for epoch in range(1, 5):
        model.train()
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
        acc, f1_test = evaluate(model, tokenizer, test_rows, id2label, device)
        _, f1_manual = evaluate(model, tokenizer, manual_rows, id2label, device)
        print(
            f"{epoch:>5} | {total_loss/len(loader):.4f} |  {acc:.4f} | {f1_test:.4f} |    {f1_manual:.4f}"
        )


if __name__ == "__main__":
    main()