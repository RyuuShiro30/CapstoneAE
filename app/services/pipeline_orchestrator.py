from dataclasses import dataclass
from typing import Any
from app.ai.guardrails import should_refuse
from app.ai.intent_router import decide_route
from app.ai.model_registry import IntentPredictor, load_intent_predictor
from app.ai.rag_pipeline import BoundedProductRAG
from app.integrations.whatsapp import WhatsAppHandoff, build_whatsapp_handoff


@dataclass(frozen=True)
class PipelineResult:
    status: str
    intent: str
    confidence: float
    model_backend: str
    reply: str
    redirect_whatsapp: bool
    whatsapp: WhatsAppHandoff | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "intent": self.intent,
            "confidence": self.confidence,
            "model_backend": self.model_backend,
            "reply": self.reply,
            "redirect_whatsapp": self.redirect_whatsapp,
            "whatsapp_url": self.whatsapp.whatsapp_url if self.whatsapp else None,
            "whatsapp_message": (
                self.whatsapp.prefilled_message if self.whatsapp else None
            ),
        }


class ChatbotPipelineOrchestrator:
    """Kerangka orkestrasi end-to-end: Guardrails -> Model Intent -> Router -> Bounded RAG -> WhatsApp."""

    def __init__(
        self,
        predictor: IntentPredictor | None = None,
        rag: BoundedProductRAG | None = None,
        whatsapp_number: str | None = None,
    ) -> None:
        self.predictor = (
            predictor if predictor is not None else load_intent_predictor()
        )
        self.rag = rag if rag is not None else BoundedProductRAG()
        self.whatsapp_number = whatsapp_number

    async def process(self, user_message: str) -> PipelineResult:
        # 0. Filter keamanan & anti prompt-injection sebelum menyentuh model/RAG
        if should_refuse(user_message):
            return PipelineResult(
                status="success",
                intent="lain_lain",
                confidence=1.0,
                model_backend="guardrail",
                reply=(
                    "Maaf, saya tidak dapat memproses permintaan tersebut. "
                    "Saya hanya membantu informasi produk, pemesanan, dan layanan "
                    "ikan gurami konsumsi Mang Ujang."
                ),
                redirect_whatsapp=False,
                whatsapp=None,
            )

        # 1. Prediksi intent (otomatis memakai model di models/ atau placeholder)
        prediction = self.predictor.predict(user_message)

        # 2. Tentukan jalur pemrosesan & prioritas keluhan
        route = decide_route(user_message, prediction.intent)

        # 3. Susun balasan (Intent-Gated RAG agar latensi web tetap rendah)
        if route.intent == "lain_lain":
            reply = (
                "Maaf, saya hanya dapat membantu informasi seputar produk, "
                "pemesanan, dan layanan ikan gurami konsumsi Mang Ujang."
            )
        elif route.intent == "keluhan":
            reply = (
                "Mohon maaf atas ketidaknyamanannya. Silakan sampaikan detail "
                "keluhan pesanan Anda langsung kepada pemilik melalui tombol WhatsApp "
                "di bawah agar segera ditindaklanjuti."
            )
        elif route.intent == "pemesanan":
            rag_context = await self.rag.answer(user_message)
            reply = (
                f"{rag_context} Untuk konfirmasi jumlah pesanan (kg) serta pilihan "
                "ambil di lokasi, COD, atau antar, silakan lanjutkan melalui WhatsApp."
            )
        else:  # tanya_produk
            reply = await self.rag.answer(user_message)

        # 4. Buat tautan Click-to-Chat WhatsApp jika rute membutuhkan eskalasi
        handoff = build_whatsapp_handoff(
            user_message=user_message,
            scenario=route.wa_scenario,
            phone_number=self.whatsapp_number,
        )

        return PipelineResult(
            status="success",
            intent=route.intent,
            confidence=prediction.confidence,
            model_backend=prediction.backend_used,
            reply=reply,
            redirect_whatsapp=route.redirect_whatsapp,
            whatsapp=handoff,
        )