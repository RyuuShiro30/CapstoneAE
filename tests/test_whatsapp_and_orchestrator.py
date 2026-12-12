import anyio
from app.ai.model_registry import IntentPrediction
from app.integrations.whatsapp import build_whatsapp_handoff
from app.services.pipeline_orchestrator import ChatbotPipelineOrchestrator


def test_whatsapp_handoff_scenarios_and_phone_normalization():
    assert build_whatsapp_handoff("Halo", scenario=None) is None

    order_wa = build_whatsapp_handoff(
        "Mau pesan 2 kg gurame", scenario="pemesanan", phone_number="0812-3456-7890"
    )
    assert order_wa is not None
    assert order_wa.phone_number == "6281234567890"
    assert order_wa.whatsapp_url.startswith("https://wa.me/6281234567890?text=")
    assert "Mau%20pesan%202%20kg%20gurame" in order_wa.whatsapp_url

    complaint_wa = build_whatsapp_handoff(
        "Timbangan kurang 2 ons", scenario="keluhan", phone_number="6281234567890"
    )
    assert complaint_wa is not None
    assert complaint_wa.scenario == "keluhan"
    assert "keluhan" in complaint_wa.prefilled_message.lower()


def test_end_to_end_orchestrator_with_pluggable_model():
    class SimulatedWinningModel:
        def predict(self, message: str) -> IntentPrediction:
            lower = message.lower()
            if "ukuran" in lower:
                return IntentPrediction("tanya_produk", 0.95, False, "sim_bert")
            if "pesan" in lower:
                return IntentPrediction("pemesanan", 0.92, False, "sim_bert")
            return IntentPrediction("lain_lain", 0.89, False, "sim_bert")

    async def run() -> None:
        orchestrator = ChatbotPipelineOrchestrator(
            predictor=SimulatedWinningModel(),
            whatsapp_number="6281234567890",
        )

        # 1. Tanya produk murni -> RAG aktif, tanpa WA
        res_prod = await orchestrator.process("Ukuran gurame berapa ekor per kg?")
        assert res_prod.intent == "tanya_produk"
        assert res_prod.model_backend == "sim_bert"
        assert "3–4 ekor per kilogram" in res_prod.reply
        assert res_prod.redirect_whatsapp is False
        assert res_prod.whatsapp is None

        # 2. Pemesanan -> RAG + WA aktif
        res_order = await orchestrator.process("Mau pesan gurame 3 kg untuk besok")
        payload = res_order.to_dict()
        assert payload["intent"] == "pemesanan"
        assert payload["redirect_whatsapp"] is True
        assert payload["whatsapp_url"].startswith("https://wa.me/6281234567890?text=")

        # 3. Pesan campuran keluhan + order -> keluhan diprioritaskan
        res_mixed = await orchestrator.process(
            "Mau pesan lagi tapi pesanan kemarin ikannya luka"
        )
        assert res_mixed.intent == "keluhan"
        assert res_mixed.redirect_whatsapp is True
        assert res_mixed.whatsapp is not None
        assert res_mixed.whatsapp.scenario == "keluhan"

        # 4. Luar konteks -> penolakan sopan, tanpa WA
        res_oos = await orchestrator.process("Bantu kerjakan PR matematika")
        assert res_oos.intent == "lain_lain"
        assert res_oos.redirect_whatsapp is False

    anyio.run(run)