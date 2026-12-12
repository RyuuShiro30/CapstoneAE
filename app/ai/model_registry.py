from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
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
        labels: tuple[str, ...] = tuple(sorted(OFFICIAL_INTENTS)),
        min_confidence: float = 0.50,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.labels = labels
        self.min_confidence = min_confidence
        self._torch = torch
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir)
        ).to(self._device)
        self._model.eval()

    def predict(self, message: str) -> IntentPrediction:
        enc = self._tokenizer(
            [message], truncation=True, padding=True, max_length=48, return_tensors="pt"
        )
        with self._torch.no_grad():
            logits = self._model(
                input_ids=enc["input_ids"].to(self._device),
                attention_mask=enc["attention_mask"].to(self._device),
            ).logits
            probs = self._torch.softmax(logits, dim=-1)[0].cpu().numpy()

        best_idx = int(probs.argmax())
        intent = self.labels[best_idx]
        score = float(probs[best_idx])

        if score < self.min_confidence:
            return IntentPrediction("lain_lain", round(score, 4), True, "bert")
        return IntentPrediction(intent, round(score, 4), False, "bert")


class PlaceholderRuleAdapter:
    """Adapter cadangan otomatis selama artefak model terlatih belum ditaruh di models/."""

    def predict(self, message: str) -> IntentPrediction:
        text = clean_text(message)
        if any(
            k in text
            for k in ("komplain", "komplen", "kurang", "rusak", "luka", "bau", "busuk")
        ):
            return IntentPrediction("keluhan", 0.85, False, "placeholder_rule")
        if any(
            k in text
            for k in ("pesan", "order", "beli", "ambil", "cod", "booking", "batal")
        ):
            return IntentPrediction("pemesanan", 0.80, False, "placeholder_rule")
        if any(
            k in text
            for k in (
                "gurame",
                "gurami",
                "harga",
                "stok",
                "ukuran",
                "buka",
                "kolam",
                "ongkir",
                "bersih",
            )
        ):
            return IntentPrediction("tanya_produk", 0.80, False, "placeholder_rule")
        return IntentPrediction("lain_lain", 0.75, False, "placeholder_rule")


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
    if mode == "bert":
        return TransformerIntentAdapter(path, min_confidence=min_confidence)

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