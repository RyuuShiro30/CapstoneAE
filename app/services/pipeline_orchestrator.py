import asyncio
import logging
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from app.ai.guardrails import should_refuse
from app.ai.intent_router import decide_route, normalize_price_question, simple_intent
from app.ai.model_registry import (
    IntentPrediction,
    IntentPredictor,
    load_intent_predictor,
)
from app.ai.rag_pipeline import (
    PRODUCT_CSV,
    SIZE_FACT_ID,
    UNSOLD_PRODUCT_IDS,
    BoundedProductRAG,
    faq_ids,
)
from app.core.config import is_env_enabled
from app.core.profiling import measure
from app.integrations.llm_client import load_llm_client_from_env
from app.integrations.product_api_client import (
    ProductApiClient,
    ProductSnapshot,
    format_dynamic_answer,
    format_order_reply,
    load_demo_catalog,
    load_product_api_client_from_env,
    requested_product_fields,
)
from app.integrations.whatsapp import WhatsAppHandoff, build_whatsapp_handoff

logger = logging.getLogger(__name__)

FIELD_NAMES = {
    "harga_per_kg_rp": "harga",
    "saldo_kg": "stok",
    "minimal_pemesanan_kg": "minimal pemesanan",
    "alamat": "alamat",
    "jam_operasional": "jam operasional",
    "nomor_whatsapp": "nomor WhatsApp",
}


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
        demo_catalog: ProductSnapshot | None = None,
    ) -> None:
        self.predictor = predictor if predictor is not None else load_intent_predictor()
        self.rag = (
            rag
            if rag is not None
            else BoundedProductRAG(llm_client=load_llm_client_from_env())
        )
        self.whatsapp_number = whatsapp_number or os.getenv("CHAT_WHATSAPP_NUMBER")
        self.product_api = product_api
        self.demo_catalog = demo_catalog

    async def _product_reply(
        self,
        message: str,
        fields: set[str],
        ids: list[str],
        snapshot: ProductSnapshot | None,
    ) -> str:
        if not fields:
            return await self.rag.answer(message, fact_ids=ids)

        parts = []
        answer = format_dynamic_answer(message, snapshot, fields=fields)
        if answer:
            parts.append(answer)
        missing = {
            field
            for field in fields
            if snapshot is None or getattr(snapshot, field) is None
        }
        if "nomor_whatsapp" in missing and self.whatsapp_number:
            parts.append(f"Bisa langsung WhatsApp kami di {self.whatsapp_number}.")
            missing.remove("nomor_whatsapp")
        if missing and self.demo_catalog:
            demo = format_dynamic_answer(message, self.demo_catalog, fields=missing)
            if demo:
                parts.append(demo)
            missing = {f for f in missing if getattr(self.demo_catalog, f) is None}
        if "rata_ikan_per_kg" in missing:
            # Ukuran rata-rata hasil wawancara tersedia sebagai fakta tetap.
            ids = [*ids, SIZE_FACT_ID]
        if ids:
            parts.append(await self.rag.answer(message, fact_ids=ids))
        labels = [label for field, label in FIELD_NAMES.items() if field in missing]
        if labels:
            parts.append(
                f"Saya belum bisa memastikan {' dan '.join(labels)} terbaru. "
                "Bisa cek langsung lewat WhatsApp, ya."
            )
        return " ".join(parts)

    async def process(self, user_message: str) -> PipelineResult:
        start = perf_counter()
        with measure("guardrail"):
            refused = should_refuse(user_message)
        if refused:
            return PipelineResult(
                status="success",
                intent="lain_lain",
                confidence=1.0,
                model_backend="guardrail",
                reply=(
                    "Maaf, saya hanya bisa membantu informasi produk, pemesanan, dan layanan "
                    "ikan gurami konsumsi Mang Ujang."
                ),
                redirect_whatsapp=False,
                whatsapp=None,
            )

        # Pesan ambigu tetap melewati model, di luar event loop FastAPI.
        with measure("rules"):
            query = normalize_price_question(user_message)
            simple = simple_intent(query)
        if simple == "sapaan":
            return PipelineResult(
                status="success",
                intent="tanya_produk",
                confidence=1.0,
                model_backend="rule",
                reply="Halo! Selamat datang di Gurame Mang Ujang, Kak. Mau tanya harga, cek stok, atau langsung pesan?",
                redirect_whatsapp=False,
                whatsapp=None,
            )
        if simple is not None:
            prediction = IntentPrediction(simple, 1.0, False, "rule")
        else:
            with measure("intent"):
                prediction = await asyncio.to_thread(
                    self.predictor.predict, user_message
                )
        predicted_at = perf_counter()

        with measure("routing"):
            route = decide_route(query, prediction.intent)
            ids = faq_ids(query) if route.intent == "tanya_produk" else []
            fields = set()
            # Harga dan saldo katalog hanya berlaku untuk gurami konsumsi.
            if route.intent == "tanya_produk" and UNSOLD_PRODUCT_IDS.isdisjoint(ids):
                fields = requested_product_fields(query)
            needs_product = route.intent == "pemesanan" or bool(fields)
            needs_contact = route.redirect_whatsapp and not self.whatsapp_number
        snapshot = None
        product_start = perf_counter()
        if self.product_api is not None and (needs_product or needs_contact):
            with measure("product"):
                snapshot = await self.product_api.get_product()
        elif route.redirect_whatsapp and isinstance(self.product_api, ProductApiClient):
            snapshot = self.product_api.cached_product
        product_ms = (perf_counter() - product_start) * 1000

        if route.intent == "lain_lain":
            reply = (
                "Maaf, saya hanya bisa membantu informasi seputar produk, "
                "pemesanan, dan layanan ikan gurami konsumsi Mang Ujang."
            )
        elif route.intent == "keluhan":
            reply = (
                "Maaf ya, Kak, ada kendala dengan pesanannya. Boleh kirim detail "
                "pesanan dan keluhannya lewat WhatsApp supaya bisa kami cek?"
            )
        elif route.intent == "pemesanan":
            reply = format_order_reply(snapshot, user_message, self.demo_catalog)
        else:  # tanya_produk
            reply = await self._product_reply(user_message, fields, ids, snapshot)
            if route.redirect_whatsapp and "whatsapp" not in reply.casefold():
                reply = f"{reply} Untuk konfirmasi, bisa lewat WhatsApp, ya."

        scenario = route.wa_scenario
        if (
            route.intent == "tanya_produk"
            and "whatsapp" in reply.casefold()
            and ("nomor_whatsapp" not in fields or "konfirmasi" in reply.casefold())
        ):
            scenario = "konfirmasi_produk"
        number = (snapshot.nomor_whatsapp if snapshot else None) or self.whatsapp_number
        handoff = None
        if scenario and number:
            with measure("whatsapp"):
                handoff = build_whatsapp_handoff(
                    user_message=user_message, scenario=scenario, phone_number=number
                )

        logger.info(
            "chat backend=%s intent=%s intent_ms=%.2f product_ms=%.2f total_ms=%.2f",
            prediction.backend_used,
            route.intent,
            (predicted_at - start) * 1000,
            product_ms,
            (perf_counter() - start) * 1000,
        )

        return PipelineResult(
            status="success",
            intent=route.intent,
            confidence=prediction.confidence,
            model_backend=prediction.backend_used,
            reply=reply,
            redirect_whatsapp=scenario is not None,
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

    backend = os.getenv("CHAT_INTENT_BACKEND", "auto").strip().lower() or "auto"
    if backend not in {"auto", "bert", "bert_int8"}:
        raise ValueError("CHAT_INTENT_BACKEND harus auto, bert, atau bert_int8.")
    return ChatbotPipelineOrchestrator(
        predictor=load_intent_predictor(backend=backend),
        rag=BoundedProductRAG(llm_client=load_llm_client_from_env()),
        whatsapp_number=os.getenv("CHAT_WHATSAPP_NUMBER") or None,
        product_api=load_product_api_client_from_env(),
        demo_catalog=load_demo_catalog(PRODUCT_CSV)
        if is_env_enabled("CHAT_DEMO_CATALOG")
        else None,
    )
