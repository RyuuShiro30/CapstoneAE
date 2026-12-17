import asyncio
import logging
import os
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TypeVar

from app.ai.generation import (
    GenerationProvider,
    GenerationQuotaExceeded,
    KnowledgeRetriever,
    build_product_prompt,
)
from app.ai.guardrails import should_refuse
from app.ai.intent import Intent, IntentClassifier, RuleBasedIntentClassifier
from app.core.config import Settings, is_env_enabled
from app.core.profiling import measure
from app.integrations.catalog import CatalogReader
from app.services.pipeline_orchestrator import (
    ChatbotPipelineOrchestrator,
    create_default_orchestrator,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")

ALLOWED_LEGACY_INTENTS = {"tanya_produk", "pemesanan", "keluhan"}


@dataclass(frozen=True, slots=True)
class ChatResult:
    intent: str
    reply: str
    redirect_whatsapp: bool = False
    whatsapp_url: str | None = None
    whatsapp_message: str | None = None
    confidence: float | None = None
    model_backend: str | None = None


PRODUCT_REPLY = (
    "Kami menyediakan ikan gurame konsumsi berukuran besar, dijual per kilogram."
)
APPROVED_PRODUCT_REPLIES = {
    "product": PRODUCT_REPLY,
    "unit": "Penjualan ikan gurame dihitung berdasarkan berat dalam kilogram.",
}
REFUSAL_REPLY = (
    "Maaf, saya hanya bisa membantu seputar produk dan pemesanan "
    "Gurami Konsumsi Mang Ujang."
)

RESPONSES = {
    Intent.PRICE: ChatResult(
        "tanya_produk",
        "Saya belum bisa memastikan harga gurame terbaru. "
        "Silakan konfirmasi harga per kilogram melalui WhatsApp pengelola.",
        True,
    ),
    Intent.STOCK: ChatResult(
        "tanya_produk",
        "Saya belum bisa memastikan stok gurame saat ini. "
        "Silakan cek ketersediaan melalui WhatsApp pengelola.",
        True,
    ),
    Intent.POLICY: ChatResult(
        "tanya_produk",
        "Informasi tersebut perlu dikonfirmasi langsung melalui WhatsApp pengelola.",
        True,
    ),
    Intent.ORDER: ChatResult(
        "pemesanan",
        "Silakan konfirmasi jumlah kilogram dan pilihan COD atau ambil langsung "
        "melalui WhatsApp pengelola.",
        True,
    ),
    Intent.COMPLAINT: ChatResult(
        "keluhan",
        "Mohon maaf atas ketidaknyamanannya. Silakan hubungi pengelola melalui "
        "WhatsApp agar keluhan Anda bisa ditangani.",
        True,
    ),
    Intent.GREETING: ChatResult(
        "tanya_produk",
        "Halo! Saya bisa membantu seputar produk dan pemesanan Gurami Konsumsi Mang Ujang.",
    ),
    Intent.OUT_OF_SCOPE: ChatResult("tanya_produk", REFUSAL_REPLY),
}


class ChatService:
    """Route customer messages without depending on HTTP or vendor APIs."""

    def __init__(
        self,
        settings: Settings,
        *,
        classifier: IntentClassifier | None = None,
        catalog: CatalogReader | None = None,
        retriever: KnowledgeRetriever | None = None,
        generation: GenerationProvider | None = None,
        orchestrator: ChatbotPipelineOrchestrator | None = None,
    ) -> None:
        self.settings = settings
        self.classifier = (
            classifier if classifier is not None else RuleBasedIntentClassifier()
        )
        self.catalog = catalog
        self.retriever = retriever
        self.generation = generation

        has_legacy_adapter = any(
            adapter is not None
            for adapter in (classifier, catalog, retriever, generation)
        )
        if orchestrator is not None:
            self.orchestrator: ChatbotPipelineOrchestrator | None = orchestrator
        elif not has_legacy_adapter and is_env_enabled("CHAT_USE_ORCHESTRATOR"):
            self.orchestrator = create_default_orchestrator()
        else:
            self.orchestrator = None

    async def respond(self, message: str) -> ChatResult:
        """Return a public reply for a single, stateless customer message."""
        if self.orchestrator is not None:
            return await self._respond_with_orchestrator(message)

        with measure("guardrail"):
            refused = should_refuse(message)
        if refused:
            return RESPONSES[Intent.OUT_OF_SCOPE]

        with measure("intent"):
            prediction = await asyncio.to_thread(self.classifier.predict, message)
        if prediction.confidence is not None and not (
            self.settings.intent_min_confidence <= prediction.confidence <= 1
        ):
            return ChatResult(
                "tanya_produk",
                "Boleh diperjelas? Saya bisa membantu soal produk, harga, stok, atau pemesanan.",
            )

        intent = prediction.intent
        if intent == Intent.PRODUCT:
            return await self._respond_to_product_question(message)
        if intent in {Intent.PRICE, Intent.STOCK} and self.catalog is not None:
            return await self._respond_from_catalog(intent, self.catalog)
        return RESPONSES[intent]

    async def _respond_with_orchestrator(self, message: str) -> ChatResult:
        assert self.orchestrator is not None
        # Beri ruang waktu lebih longgar dari external_timeout_seconds agar fallback RAG
        # tetap berjalan saat LLM API butuh waktu hingga LLM_TIMEOUT_SEC.
        orchestrator_timeout = max(
            self.settings.external_timeout_seconds,
            float(os.getenv("LLM_TIMEOUT_SEC") or "8") + 3.0,
        )
        pipeline_result = await self._within_budget(
            self.orchestrator.process(message),
            "orchestrator",
            timeout=orchestrator_timeout,
        )
        if pipeline_result is None:
            return ChatResult(
                "tanya_produk",
                "Maaf, layanan asisten sedang sibuk. Silakan coba lagi sebentar "
                "atau hubungi pengelola melalui WhatsApp.",
                True,
            )

        # Jaga kompatibilitas bila schemas.py baru mengizinkan 3 label intent.
        # Ubah CHAT_ALLOW_LAIN_LAIN_INTENT=true setelah schemas.py mendukung "lain_lain".
        intent = pipeline_result.intent
        if intent not in ALLOWED_LEGACY_INTENTS and not is_env_enabled(
            "CHAT_ALLOW_LAIN_LAIN_INTENT"
        ):
            intent = "tanya_produk"

        return ChatResult(
            intent=intent,
            reply=pipeline_result.reply,
            redirect_whatsapp=pipeline_result.redirect_whatsapp,
            whatsapp_url=(
                pipeline_result.whatsapp.whatsapp_url
                if pipeline_result.whatsapp
                else None
            ),
            whatsapp_message=(
                pipeline_result.whatsapp.prefilled_message
                if pipeline_result.whatsapp
                else None
            ),
            confidence=pipeline_result.confidence,
            model_backend=pipeline_result.model_backend,
        )

    async def _respond_to_product_question(self, message: str) -> ChatResult:
        replies = APPROVED_PRODUCT_REPLIES
        if self.retriever is not None:
            with measure("retrieval"):
                ranked = await self._within_budget(
                    self.retriever.retrieve_reply_ids(message), "knowledge retrieval"
                )
            retrieved = {key: replies[key] for key in ranked or () if key in replies}
            if retrieved:
                replies = retrieved

        selected = next(iter(replies))
        if self.generation is not None:
            with measure("prompt"):
                prompt = build_product_prompt(message, replies)
            with measure("llm"):
                proposed = await self._within_budget(
                    self.generation.generate(prompt), "generation"
                )
            if isinstance(proposed, str) and proposed.strip() in replies:
                selected = proposed.strip()
        return ChatResult("tanya_produk", replies[selected])

    async def _respond_from_catalog(
        self, intent: Intent, catalog: CatalogReader
    ) -> ChatResult:
        with measure("product"):
            snapshot = await self._within_budget(
                catalog.get_current_product(), "catalog"
            )
        if snapshot is not None:
            if intent == Intent.PRICE and snapshot.price_idr_per_kg is not None:
                amount = f"{snapshot.price_idr_per_kg:,}".replace(",", ".")
                return ChatResult(
                    "tanya_produk", f"Harga gurame saat ini Rp{amount} per kilogram."
                )
            if intent == Intent.STOCK and snapshot.in_stock is not None:
                availability = "tersedia" if snapshot.in_stock else "sedang habis"
                return ChatResult("tanya_produk", f"Stok gurame {availability}.")
        return RESPONSES[intent]

    async def _within_budget(
        self,
        operation: Awaitable[T],
        component: str,
        *,
        timeout: float | None = None,
    ) -> T | None:
        # Optional read-only adapters get one attempt. The fallback stays available.
        budget = self.settings.external_timeout_seconds if timeout is None else timeout
        try:
            return await asyncio.wait_for(operation, timeout=budget)
        except TimeoutError:
            logger.warning("Chat %s timed out", component)
        except GenerationQuotaExceeded:
            logger.warning("Chat %s quota exceeded", component)
        except Exception as exc:
            logger.warning("Chat %s unavailable (%s)", component, type(exc).__name__)
        return None
