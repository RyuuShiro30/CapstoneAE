from dataclasses import dataclass
import os
from urllib.parse import quote

DEFAULT_WHATSAPP_NUMBER = "6281234567890"


@dataclass(frozen=True)
class WhatsAppHandoff:
    phone_number: str
    scenario: str
    prefilled_message: str
    whatsapp_url: str


def _normalize_phone_number(raw_phone: str) -> str:
    digits = "".join(ch for ch in raw_phone if ch.isdigit())
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    return digits or DEFAULT_WHATSAPP_NUMBER


def build_whatsapp_handoff(
    user_message: str,
    scenario: str | None,
    phone_number: str | None = None,
) -> WhatsAppHandoff | None:
    """Membuat tautan Click-to-Chat WhatsApp dengan draf pesan otomatis sesuai konteks."""
    if not scenario:
        return None

    target_phone = phone_number or os.getenv(
        "CHAT_WHATSAPP_NUMBER", DEFAULT_WHATSAPP_NUMBER
    )
    clean_phone = _normalize_phone_number(target_phone)
    cleaned_user_msg = user_message.strip()

    if scenario == "keluhan":
        template = (
            "Halo Mang Ujang, saya ingin menyampaikan keluhan terkait pesanan gurami:\n"
            f'"{cleaned_user_msg}"\n'
            "Mohon bantuannya untuk tindak lanjut. Terima kasih."
        )
    elif scenario == "pemesanan":
        template = (
            "Halo Mang Ujang, saya ingin memesan ikan gurami konsumsi:\n"
            f'"{cleaned_user_msg}"\n'
            "Mohon info ketersediaan stok, total harga, dan opsi ambil langsung/COD/antar. Terima kasih."
        )
    else:
        template = (
            "Halo Mang Ujang, saya ingin menanyakan detail layanan/produk gurami:\n"
            f'"{cleaned_user_msg}"\n'
            "Terima kasih."
        )

    return WhatsAppHandoff(
        phone_number=clean_phone,
        scenario=scenario,
        prefilled_message=template,
        whatsapp_url=f"https://wa.me/{clean_phone}?text={quote(template)}",
    )