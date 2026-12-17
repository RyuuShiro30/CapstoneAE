import re
from dataclasses import dataclass

from app.ai.intent import GREETING, NON_CUSTOMER_TOPICS
from app.preprocessing import clean_text

# Hanya pesan utuh yang jelas. Pesan campuran tetap diperiksa classifier.
SIMPLE_PRODUCT_QUESTION = re.compile(
    r"(?:(?:berapa|kalau|masih|ada|apakah|bisa|jual|cek) )*"
    r"(?:(?:harga(?:nya)?|stok(?:nya)?|bibit|benih)(?: (?:ikan )?guram[ie](?:nya)?)?"
    r"|(?:ikan )?guram[ie](?:nya)? (?:bakar|goreng|olahan|pepes|bibit|harga(?:nya)?|masih ada|tersedia)"
    r"|ongkos kirim|ongkirnya|biaya (?:antar|kirim|pembersihan)|dibersihkan)"
    r"(?: (?:masih ada|per kg|sekilo|berapa|tidak|nggak|ya|hari ini|sekarang|tersedia))*"
)
SALUTATION = re.compile(
    r"^(?:admin|gan|pak|bu|bos|lur) | (?:admin(?: e)?|gan|pak|bu|bos|lur|nggih)$"
)


def simple_intent(message: str) -> str | None:
    text = SALUTATION.sub("", clean_text(message))
    if GREETING.fullmatch(text):
        return "sapaan"
    if NON_CUSTOMER_TOPICS.search(text) and not re.search(
        r"\b(?:jual|beli|pesan|bibit|benih)\b", text
    ):
        return "lain_lain"
    if SIMPLE_PRODUCT_QUESTION.fullmatch(text):
        return "tanya_produk"
    return None


COMPLAINT_PRIORITY_PATTERN = re.compile(
    r"\b(?:"
    r"komplain|komplen|kurang|rusak|luka|mati|bau|busuk|"
    r"telat|terlambat|dirugikan|beda timbangan|kecewa"
    r")\b"
)

WHATSAPP_ESCALATION_PATTERN = re.compile(
    r"\b(?:"
    r"tawar|ditawar|nego|ongkir(?:nya)?|ongkos kirim|cod|antar|diantar|dianter|"
    r"biaya (?:pengiriman|kirim)|bersih|bersihkan|dibersihkan|pembersihan|batal|batalkan"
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
    if (
        predicted_intent == "keluhan"
        or COMPLAINT_PRIORITY_PATTERN.search(normalized)
        or (predicted_intent != "lain_lain" and "keluhan" in normalized.split())
    ):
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
