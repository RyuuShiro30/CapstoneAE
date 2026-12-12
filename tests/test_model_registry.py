from pathlib import Path
from app.ai.model_registry import (
    OFFICIAL_INTENTS,
    IntentPrediction,
    PlaceholderRuleAdapter,
    load_intent_predictor,
)


def test_load_intent_predictor_falls_back_to_placeholder_when_models_empty(tmp_path: Path):
    predictor = load_intent_predictor(
        backend="auto", model_path=str(tmp_path / "intent_model")
    )
    assert isinstance(predictor, PlaceholderRuleAdapter)

    samples = {
        "Ukuran gurame berapa ekor per kg?": "tanya_produk",
        "Mau pesan gurame 2 kg": "pemesanan",
        "Pesanan tadi timbangannya kurang": "keluhan",
        "Bantu kerjakan tugas matematika": "lain_lain",
    }
    for text, expected_intent in samples.items():
        result = predictor.predict(text)
        assert isinstance(result, IntentPrediction)
        assert result.intent in OFFICIAL_INTENTS
        assert result.intent == expected_intent
        assert result.backend_used == "placeholder_rule"