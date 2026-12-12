from collections import Counter
import csv
from pathlib import Path
import pytest
from app.preprocessing import clean_text

DATA_DIR = Path("app/Data")


def _read_csv(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.skipif(
    not (DATA_DIR / "intent_latih.csv").exists(),
    reason="Dataset CSV tim belum ditempatkan di app/Data/",
)
def test_official_intent_datasets_are_balanced_and_leak_free():
    train_rows = _read_csv("intent_latih.csv")
    test_rows = _read_csv("intent_uji.csv")
    manual_rows = _read_csv("kalimat_uji_manual.csv")

    assert dict(Counter(r["intent"] for r in train_rows)) == {
        "pemesanan": 160,
        "keluhan": 160,
        "lain_lain": 160,
        "tanya_produk": 160,
    }
    assert dict(Counter(r["intent"] for r in test_rows)) == {
        "pemesanan": 40,
        "keluhan": 40,
        "lain_lain": 40,
        "tanya_produk": 40,
    }
    assert dict(Counter(r["intent"] for r in manual_rows)) == {
        "pemesanan": 15,
        "keluhan": 15,
        "lain_lain": 15,
        "tanya_produk": 15,
    }

    # Pastikan 0 overlap teks ternormalisasi maupun id_kelompok antara train dan test
    train_norm = {clean_text(r["teks"]) for r in train_rows}
    test_norm = {clean_text(r["teks"]) for r in test_rows}
    assert len(train_norm.intersection(test_norm)) == 0

    group_overlap = {r["id_kelompok"] for r in train_rows}.intersection(
        {r["id_kelompok"] for r in test_rows}
    )
    assert len(group_overlap) == 0


@pytest.mark.skipif(
    not (DATA_DIR / "pengetahuan_produk.csv").exists(),
    reason="pengetahuan_produk.csv belum ditempatkan di app/Data/",
)
def test_product_knowledge_base_structure():
    kb_rows = _read_csv("pengetahuan_produk.csv")
    assert len(kb_rows) == 20
    assert dict(Counter(r["jenis"] for r in kb_rows)) == {"tetap": 11, "berubah": 9}