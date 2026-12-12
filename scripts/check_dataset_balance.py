from collections import Counter, defaultdict
import csv
from pathlib import Path
from app.preprocessing import clean_text

DATA_DIR = Path("app/Data")


def load_csv(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    train_rows = load_csv("intent_latih.csv")
    test_rows = load_csv("intent_uji.csv")
    manual_rows = load_csv("kalimat_uji_manual.csv")
    kb_rows = load_csv("pengetahuan_produk.csv")

    print(f"=== 1. DISTRIBUSI KELAS DATA LATIH ({len(train_rows)} BARIS) ===")
    for label, count in sorted(Counter(r["intent"] for r in train_rows).items()):
        print(f"  {label:<15}: {count}")

    print("\nKomposisi cara_buat (Data Latih):")
    train_cross: dict[str, Counter[str]] = defaultdict(Counter)
    for r in train_rows:
        train_cross[r["intent"]][r["cara_buat"]] += 1
    for label, counts in sorted(train_cross.items()):
        print(f"  {label:<15}: {dict(counts)}")

    print(f"\n=== 2. DISTRIBUSI KELAS DATA UJI ({len(test_rows)} BARIS) ===")
    for label, count in sorted(Counter(r["intent"] for r in test_rows).items()):
        print(f"  {label:<15}: {count}")

    print("\nKomposisi cara_buat (Data Uji):")
    test_cross: dict[str, Counter[str]] = defaultdict(Counter)
    for r in test_rows:
        test_cross[r["intent"]][r["cara_buat"]] += 1
    for label, counts in sorted(test_cross.items()):
        print(f"  {label:<15}: {dict(counts)}")

    print(f"\n=== 3. DISTRIBUSI KALIMAT UJI MANUAL ({len(manual_rows)} BARIS) ===")
    for label, count in sorted(Counter(r["intent"] for r in manual_rows).items()):
        print(f"  {label:<15}: {count}")

    train_norm = {clean_text(r["teks"]) for r in train_rows}
    test_norm = {clean_text(r["teks"]) for r in test_rows}
    group_overlap = {r["id_kelompok"] for r in train_rows}.intersection(
        {r["id_kelompok"] for r in test_rows}
    )

    print("\n=== 4. AUDIT KEBOCORAN DATA (TRAIN VS TEST) ===")
    print(f"  Overlap teks ternormalisasi : {len(train_norm.intersection(test_norm))}")
    print(f"  Overlap id_kelompok         : {len(group_overlap)}")

    print(f"\n=== 5. RINGKASAN BASIS PENGETAHUAN PRODUK ({len(kb_rows)} BARIS) ===")
    for jenis, count in sorted(Counter(r["jenis"] for r in kb_rows).items()):
        print(f"  {jenis:<15}: {count}")


if __name__ == "__main__":
    main()