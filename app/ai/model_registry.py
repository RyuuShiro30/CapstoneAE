import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.ai.intent import (
    NON_CUSTOMER_TOPICS,
    Intent,
    RuleBasedIntentClassifier,
    to_official_intent,
)
from app.core.profiling import measure
from app.preprocessing import clean_text

OFFICIAL_INTENTS = ("tanya_produk", "pemesanan", "keluhan", "lain_lain")


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    is_low_confidence: bool
    backend_used: str


class IntentPredictor(Protocol):
    """Kontrak standar untuk seluruh paradigma model klasifikasi intent."""

    def predict(self, message: str) -> IntentPrediction: ...


class SklearnIntentAdapter:
    """Adapter untuk model Machine Learning scikit-learn (.joblib): Random Forest / LogReg / SVM."""

    def __init__(self, model_path: Path, min_confidence: float = 0.45) -> None:
        import joblib

        self.min_confidence = min_confidence
        self._pipeline = joblib.load(model_path)

    def predict(self, message: str) -> IntentPrediction:
        probas = self._pipeline.predict_proba([message])[0]
        classes = list(self._pipeline.classes_)
        best_idx = int(probas.argmax())
        intent = str(classes[best_idx])
        score = float(probas[best_idx])

        if score < self.min_confidence:
            return IntentPrediction("lain_lain", round(score, 4), True, "sklearn")
        return IntentPrediction(intent, round(score, 4), False, "sklearn")


class KerasLSTMIntentAdapter:
    """Adapter untuk model Deep Learning (.keras / .h5): BiLSTM."""

    def __init__(
        self,
        model_path: Path,
        labels: tuple[str, ...] = tuple(sorted(OFFICIAL_INTENTS)),
        min_confidence: float = 0.45,
    ) -> None:
        import tensorflow as tf

        self.labels = labels
        self.min_confidence = min_confidence
        self._model = tf.keras.models.load_model(model_path)

    def predict(self, message: str) -> IntentPrediction:
        cleaned = clean_text(message)
        probs = self._model.predict([cleaned], verbose=0)[0]
        best_idx = int(probs.argmax())
        intent = self.labels[best_idx]
        score = float(probs[best_idx])

        if score < self.min_confidence:
            return IntentPrediction("lain_lain", round(score, 4), True, "lstm")
        return IntentPrediction(intent, round(score, 4), False, "lstm")


class TransformerIntentAdapter:
    """Adapter untuk model Transformer (folder checkpoint IndoBERT)."""

    def __init__(
        self,
        model_dir: Path,
        labels: tuple[str, ...] | None = None,
        min_confidence: float = 0.50,
        *,
        quantize: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.min_confidence = min_confidence
        self._torch = torch
        self._device = torch.device(
            "cuda" if not quantize and torch.cuda.is_available() else "cpu"
        )
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir)
        ).to(self._device)
        self._model.eval()
        mapping = self._model.config.id2label
        if labels is None and set(mapping.values()) == set(OFFICIAL_INTENTS):
            labels = tuple(mapping[i] for i in range(len(mapping)))
        self.labels = labels if labels is not None else tuple(sorted(OFFICIAL_INTENTS))
        if self._model.config.num_labels != len(self.labels):
            raise ValueError(
                "Jumlah label checkpoint tidak sesuai dengan kelas intent."
            )
        self._backend = "bert"
        if quantize:
            self._model = torch.ao.quantization.quantize_dynamic(
                self._model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
            )
            self._backend = "bert_int8"

    def predict(self, message: str) -> IntentPrediction:
        with measure("tokenize"):
            enc = self._tokenizer(
                message, truncation=True, max_length=48, return_tensors="pt"
            )
        with measure("inference"), self._torch.inference_mode():
            logits = self._model(
                input_ids=enc["input_ids"].to(self._device),
                attention_mask=enc["attention_mask"].to(self._device),
            ).logits
            probability, index = self._torch.softmax(logits[0], dim=-1).max(dim=0)
            score = probability.item()
            intent = self.labels[index.item()]

        if score < self.min_confidence:
            return IntentPrediction("lain_lain", round(score, 4), True, self._backend)
        return IntentPrediction(intent, round(score, 4), False, self._backend)


class PlaceholderRuleAdapter:
    """Adapter cadangan otomatis selama artefak model terlatih belum ditaruh di models/."""

    _product_terms = re.compile(
        r"\b(?:minimal|minimum|ongkos|ongkirnya|dibersihkan|pembersihan|diantar|"
        r"dianter|ditawar|nego|bibit|benih|ukuran|kolam(?:nya)?|buka|lokasinya|stoknya)\b"
    )
    _complaint_terms = re.compile(
        r"\b(?:kurang|rusak|luka|bau|busuk|kecewa|tidak sesuai|belum sampai|"
        r"tidak segar|pesanan saya salah|belum diterima|tidak datang|timbangan beda)\b"
    )

    def predict(self, message: str) -> IntentPrediction:
        text = clean_text(message)
        words = set(text.split())
        if NON_CUSTOMER_TOPICS.search(text) and not words.intersection(
            {"bibit", "benih"}
        ):
            return IntentPrediction("lain_lain", 0.75, False, "placeholder_rule")
        # Gunakan aturan domain yang sama dengan jalur dasar. Kata "harga"
        # atau "beli" saja belum cukup untuk mengenali produk toko.
        intent = RuleBasedIntentClassifier().predict(message).intent
        if intent == Intent.COMPLAINT or self._complaint_terms.search(text):
            return IntentPrediction("keluhan", 0.85, False, "placeholder_rule")
        if words.intersection({"pesanan", "booking", "batal", "batalkan", "pesannya"}):
            return IntentPrediction("pemesanan", 0.80, False, "placeholder_rule")
        has_quantity = "berapa" not in words and not words.isdisjoint(
            {"kg", "ekor", "sekilo"}
        )
        if has_quantity and words.intersection(
            {"beli", "ambil", "pesan", "siapkan", "kirim", "diambil"}
        ):
            return IntentPrediction("pemesanan", 0.80, False, "placeholder_rule")
        if "pesan" not in words and self._product_terms.search(text):
            return IntentPrediction("tanya_produk", 0.80, False, "placeholder_rule")
        if "pesan" in words and words.intersection(
            {"lewat", "cara", "besok", "sekarang", "lagi", "diantar", "diambil"}
        ):
            return IntentPrediction("pemesanan", 0.80, False, "placeholder_rule")
        return IntentPrediction(
            to_official_intent(intent), 0.80, False, "placeholder_rule"
        )


def load_intent_predictor(
    backend: str = "auto",
    model_path: str = "models/intent_model",
    min_confidence: float = 0.45,
) -> IntentPredictor:
    """Factory loader: deteksi otomatis file model di models/ atau gunakan placeholder."""
    path = Path(model_path)
    mode = backend.lower().strip()

    if mode == "sklearn":
        return SklearnIntentAdapter(path, min_confidence=min_confidence)
    if mode == "lstm":
        return KerasLSTMIntentAdapter(path, min_confidence=min_confidence)
    if mode in {"bert", "bert_int8"}:
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Checkpoint IndoBERT belum tersedia di {path}")
        return TransformerIntentAdapter(
            path, min_confidence=min_confidence, quantize=mode == "bert_int8"
        )

    if path.with_suffix(".joblib").exists():
        return SklearnIntentAdapter(
            path.with_suffix(".joblib"), min_confidence=min_confidence
        )
    if path.with_suffix(".keras").exists():
        return KerasLSTMIntentAdapter(
            path.with_suffix(".keras"), min_confidence=min_confidence
        )
    if path.is_dir() and (path / "config.json").exists():
        return TransformerIntentAdapter(path, min_confidence=min_confidence)

    return PlaceholderRuleAdapter()
