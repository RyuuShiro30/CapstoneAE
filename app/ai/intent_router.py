from dataclasses import dataclass
import re
from app.preprocessing import clean_text

COMPLAINT_PRIORITY_PATTERN = re.compile(
    r"\b(?:"
    r"komplain|komplen|kurang|rusak|luka|mati|bau|busuk|"
    r"telat|terlambat|dirugikan|beda timbangan|kecewa"
    r")\b"
)

WHATSAPP_ESCALATION_PATTERN = re.compile(
    r"\b(?:"
    r"tawar|nego|ongkir|cod|antar|bersih|dibersihkan|batal|batalkan"
    r")\b"
)


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    use_rag: bool
    redirect_whatsapp: bool
    wa_scenario: str | None


def decide_route(message: str, predicted_intent: str) -> RouteDecision:
    """Menentukan jalur pemrosesan (RAG / WhatsApp / penolakan sopan) dari hasil prediksi intent."""
    normalized = clean_text(message)

    # Prioritas tertinggi sesuai aturan dataset: keluhan didahulukan meski disertai niat pesan
    if predicted_intent == "keluhan" or COMPLAINT_PRIORITY_PATTERN.search(normalized):
        return RouteDecision(
            intent="keluhan",
            use_rag=False,
            redirect_whatsapp=True,
            wa_scenario="keluhan",
        )

    if predicted_intent == "pemesanan":
        return RouteDecision(
            intent="pemesanan",
            use_rag=True,
            redirect_whatsapp=True,
            wa_scenario="pemesanan",
        )

    if predicted_intent == "tanya_produk":
        needs_owner_confirm = bool(WHATSAPP_ESCALATION_PATTERN.search(normalized))
        return RouteDecision(
            intent="tanya_produk",
            use_rag=True,
            redirect_whatsapp=needs_owner_confirm,
            wa_scenario="konfirmasi_produk" if needs_owner_confirm else None,
        )

    return RouteDecision(
        intent="lain_lain",
        use_rag=False,
        redirect_whatsapp=False,
        wa_scenario=None,
    )