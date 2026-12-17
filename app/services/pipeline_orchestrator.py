import os
from dataclasses import dataclass
from typing import Any

from app.ai.guardrails import should_refuse
from app.ai.intent_router import decide_route
from app.ai.model_registry import IntentPredictor, load_intent_predictor
from app.ai.rag_pipeline import BoundedProductRAG
from app.integrations.llm_client import load_llm_client_from_env
from app.integrations.product_api_client import (
    ProductApiClient,
    format_dynamic_answer,
    format_order_reply,
    load_product_api_client_from_env,
)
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
    """Orkestrasi end-to-end: Guardrails -> Model Intent -> Router -> API FS / RAG -> WhatsApp."""

    def __init__(
        self,
        predictor: IntentPredictor | None = None,
        rag: BoundedProductRAG | None = None,
        whatsapp_number: str | None = None,
        product_api: ProductApiClient | None = None,
    ) -> None:
        self.predictor = (
            predictor if predictor is not None else load_intent_predictor()
        )
        self.rag = (
            rag
            if rag is not None
            else BoundedProductRAG(llm_client=load_llm_client_from_env())
        )
        self.whatsapp_number = whatsapp_number
        self.product_api = product_api

    async def process(self, user_message: str) -> PipelineResult:
        # 0. Filter keamanan & anti prompt-injection sebelum menyentuh model/API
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

        # 1. Prediksi intent (otomatis memakai models/intent_model/ jika tersedia)
        prediction = self.predictor.predict(user_message)

        # 2. Tentukan jalur pemrosesan & prioritas keluhan
        route = decide_route(user_message, prediction.intent)

        # 3. Ambil data produk & nomor WA dinamis dari API FS hanya bila relevan
        snapshot = (
            await self.product_api.get_product()
            if self.product_api is not None and route.intent != "lain_lain"
            else None
        )
        active_wa_number = (
            snapshot.nomor_whatsapp
            if snapshot is not None and snapshot.nomor_whatsapp
            else self.whatsapp_number
        )

        # 4. Susun balasan (Intent-Gated RAG + data live API FS)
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
            if snapshot is not None:
                reply = format_order_reply(snapshot)
            else:
                rag_context = await self.rag.answer(user_message)
                if "whatsapp" in rag_context.lower():
                    reply = rag_context
                else:
                    reply = (
                        f"{rag_context} Untuk konfirmasi jumlah pesanan (kg) serta "
                        "pilihan ambil di lokasi, COD, atau antar, silakan lanjutkan "
                        "melalui tombol WhatsApp di bawah."
                    )
        else:  # tanya_produk
            dynamic_reply = format_dynamic_answer(user_message, snapshot)
            reply = (
                dynamic_reply
                if dynamic_reply is not None
                else await self.rag.answer(user_message)
            )
            if route.redirect_whatsapp and "whatsapp" not in reply.lower():
                reply = (
                    f"{reply} Silakan konfirmasi langsung melalui tombol WhatsApp "
                    "di bawah."
                )

        # 5. Buat tautan Click-to-Chat WhatsApp memakai nomor WA aktif dari API FS / fallback .env
        handoff = build_whatsapp_handoff(
            user_message=user_message,
            scenario=route.wa_scenario,
            phone_number=active_wa_number,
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


def create_default_orchestrator() -> ChatbotPipelineOrchestrator:
    """Factory untuk service FastAPI agar otomatis membaca .env saat startup."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(override=False)

    return ChatbotPipelineOrchestrator(
        predictor=load_intent_predictor(),
        rag=BoundedProductRAG(llm_client=load_llm_client_from_env()),
        whatsapp_number=os.getenv("CHAT_WHATSAPP_NUMBER") or None,
        product_api=load_product_api_client_from_env(),
    )