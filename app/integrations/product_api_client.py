import asyncio
import csv
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.core.profiling import record_cache
from app.preprocessing import clean_text

logger = logging.getLogger(__name__)

_PRICE_RE = re.compile(
    r"\b(harga(?:nya)?|rp|rupiah|berapa per kg|(?:sekilo|1 ?kg) berapa(?! ekor)|biaya (?:ikan|guram[ei]))\b"
)
_SERVICE_PRICE_RE = re.compile(
    r"\bharga(?:nya)? (?:jasa|ongkos|ongkir|pengiriman|kirim|antar|pembersihan|bersih)\b"
)
_STOCK_RE = re.compile(
    r"\b(stok(?:nya)?|saldo|tersedia|ketersediaan|masih ada|habis)\b"
)
_MIN_ORDER_RE = re.compile(r"\b(minimal|minim|minimum|paling sedikit)\b")
_SIZE_RE = re.compile(
    r"\b(ekor|ukuran|ukurannya|besar|berat|rata-rata|rata2|rata|isi berapa)\b"
)
_ADDRESS_RE = re.compile(
    r"\b(alamat(?:nya)?|lokasi(?:nya)?|dimana|di mana|tempat|daerah|kota|kolam(?:nya)?)\b"
)
_HOURS_RE = re.compile(r"\b(jam|buka|tutup|operasional|jadwal)\b")

_PRODUCT_FIELDS = {
    "harga_per_kg_rp": _PRICE_RE,
    "saldo_kg": _STOCK_RE,
    "minimal_pemesanan_kg": _MIN_ORDER_RE,
    "rata_ikan_per_kg": _SIZE_RE,
    "alamat": _ADDRESS_RE,
    "jam_operasional": _HOURS_RE,
    "nomor_whatsapp": re.compile(r"\b(?:nomor|no|kontak) (?:wa|whatsapp)\b"),
}


def requested_product_fields(user_message: str) -> set[str]:
    """Gunakan aturan yang sama untuk memilih API dan menyusun jawaban."""
    text = _SERVICE_PRICE_RE.sub("", clean_text(user_message))
    fields = {
        field for field, pattern in _PRODUCT_FIELDS.items() if pattern.search(text)
    }
    if (
        "saldo_kg" in fields
        and "ekor" in text
        and not re.search(r"\b(?:ukuran|rata|per kg|sekilo)\b", text)
    ):
        fields.discard("rata_ikan_per_kg")
    if re.search(
        r"\b(?:antar|diantar|kirim|ongkirnya|pengiriman|cod)\b", text
    ) and not re.search(r"\b(?:alamat(?:nya)?|lokasi(?:nya)?|kolam(?:nya)?)\b", text):
        fields.discard("alamat")
    return fields


def _to_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def _format_idr(amount: float) -> str:
    return f"Rp{round(amount):,}".replace(",", ".")


def _format_decimal_id(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


@dataclass(frozen=True)
class ProductSnapshot:
    nama_produk: str | None = None
    deskripsi: str | None = None
    harga_per_kg_rp: float | None = None
    rata_ikan_per_kg: float | None = None
    minimal_pemesanan_kg: float | None = None
    saldo_kg: float | None = None
    url_foto: str | None = None
    nomor_whatsapp: str | None = None
    alamat: str | None = None
    jam_operasional: str | None = None
    tanggal_update: str | None = None
    sumber_data: str | None = None
    ref_sumber: str | None = None
    saldo_ekor: float | None = None


def load_demo_catalog(path: Path) -> ProductSnapshot:
    """Baca sekali saat startup. ID membedakan stok kilogram dan ekor."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        values = {
            row["id_info"]: row["nilai"].strip()
            for row in csv.DictReader(source)
            if row["jenis"] == "berubah" and row["nilai"].strip()
        }

    def number(key: str) -> float | None:
        return float(values[key]) if key in values else None

    return ProductSnapshot(
        nama_produk=values.get("PI012"),
        harga_per_kg_rp=number("PI013"),
        rata_ikan_per_kg=number("PI014"),
        saldo_kg=number("PI015"),
        saldo_ekor=number("PI016"),
        minimal_pemesanan_kg=number("PI017"),
        alamat=values.get("PI018"),
        nomor_whatsapp=values.get("PI019"),
        jam_operasional=values.get("PI020"),
        sumber_data="sintetis",
    )


class ProductApiClient:
    """Klien HTTP read-only untuk mengambil data produk & WA dinamis dari backend FS."""

    def __init__(
        self,
        url: str,
        *,
        timeout_sec: float = 2.5,
        cache_ttl_sec: float = 30.0,
    ) -> None:
        self.url = url.strip()
        self.timeout_sec = timeout_sec
        self.cache_ttl_sec = cache_ttl_sec
        self._cached: ProductSnapshot | None = None
        self._cached_at: float = 0.0
        self._refresh: asyncio.Task[ProductSnapshot | None] | None = None

    @property
    def cached_product(self) -> ProductSnapshot | None:
        if time.monotonic() - self._cached_at < self.cache_ttl_sec:
            return self._cached
        return None

    async def get_product(self) -> ProductSnapshot | None:
        if self.cache_ttl_sec <= 0:
            record_cache("disabled")
            return await self._fetch_product()
        cached = self.cached_product
        if cached is not None:
            record_cache("hit")
            return cached
        # Semua penanya berbagi satu fetch. Pembatalan satu chat tidak
        # membatalkan fetch yang masih dibutuhkan chat lain.
        if self._refresh is None or self._refresh.done():
            record_cache("miss")
            self._refresh = asyncio.create_task(self._fetch_product())
        else:
            record_cache("shared")
        return await asyncio.shield(self._refresh)

    async def _fetch_product(self) -> ProductSnapshot | None:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.get(self.url)
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data") if isinstance(payload, dict) else None
            produk = data.get("produk") if isinstance(data, dict) else None
            if not isinstance(produk, dict):
                logger.warning("Respons /api/v1/product tidak memuat data.produk")
                return None

            snapshot = ProductSnapshot(
                nama_produk=_clean_text(produk.get("nama_produk")),
                deskripsi=_clean_text(produk.get("deskripsi")),
                harga_per_kg_rp=_to_number(produk.get("harga_per_kg_rp")),
                rata_ikan_per_kg=_to_number(produk.get("rata_ikan_per_kg")),
                minimal_pemesanan_kg=_to_number(produk.get("minimal_pemesanan_kg")),
                saldo_kg=_to_number(produk.get("saldo_kg")),
                url_foto=_clean_text(produk.get("url_foto")),
                nomor_whatsapp=_clean_text(produk.get("nomor_whatsapp")),
                alamat=_clean_text(produk.get("alamat")),
                jam_operasional=_clean_text(produk.get("jam_operasional")),
                tanggal_update=_clean_text(produk.get("tanggal_update")),
                sumber_data=_clean_text(produk.get("sumber_data")),
                ref_sumber=_clean_text(produk.get("ref_sumber")),
            )
            self._cached = snapshot
            self._cached_at = time.monotonic()
            return snapshot
        except Exception as exc:
            logger.warning("Gagal mengambil /api/v1/product (%s)", type(exc).__name__)
            return None


def format_dynamic_answer(
    user_message: str,
    snapshot: ProductSnapshot | None,
    *,
    fields: set[str] | None = None,
) -> str | None:
    """Bangun jawaban faktual langsung dari API FS agar angka tidak dikarang LLM."""
    if snapshot is None:
        return None

    if fields is None:
        fields = requested_product_fields(user_message)
    estimate = snapshot.sumber_data == "sintetis"
    facts: list[str] = []
    if "harga_per_kg_rp" in fields and snapshot.harga_per_kg_rp is not None:
        price = _format_idr(snapshot.harga_per_kg_rp)
        name = snapshot.nama_produk or "Gurame segar"
        if name.casefold() in {"ikan gurame segar", "gurame segar"}:
            name = "Gurame segarnya"
        qualifier = "sekitar " if estimate else ""
        facts.append(f"{name} {qualifier}{price} per kg, Kak.")
    if "saldo_kg" in fields and snapshot.saldo_kg is not None:
        if snapshot.saldo_kg > 0:
            stock = _format_decimal_id(snapshot.saldo_kg)
            count = (
                f" atau sekitar {_format_decimal_id(snapshot.saldo_ekor)} ekor"
                if snapshot.saldo_ekor is not None
                else ""
            )
            prefix = "Perkiraan stoknya" if estimate else "Stoknya masih ada"
            facts.append(f"{prefix} {stock} kg{count}.")
        else:
            facts.append("Maaf, guramenya sedang habis.")
    if "minimal_pemesanan_kg" in fields and snapshot.minimal_pemesanan_kg is not None:
        facts.append(
            f"Bisa pesan mulai dari {_format_decimal_id(snapshot.minimal_pemesanan_kg)} kg."
        )
    if "rata_ikan_per_kg" in fields and snapshot.rata_ikan_per_kg is not None:
        facts.append(
            f"Rata-rata {_format_decimal_id(snapshot.rata_ikan_per_kg)} ekor per kg, tergantung ukuran ikannya."
        )
    if "alamat" in fields and snapshot.alamat:
        facts.append(f"Kami di {snapshot.alamat}.")
    if "jam_operasional" in fields and snapshot.jam_operasional:
        hours = snapshot.jam_operasional.replace("Senin–Minggu, ", "setiap hari pukul ")
        facts.append(f"Kami buka {hours}.")
    if "nomor_whatsapp" in fields and snapshot.nomor_whatsapp:
        if estimate:
            facts.append(
                "Nomor WhatsApp kami belum tersedia di sini. Mau tanya apa? Saya bantu dulu, ya."
            )
        else:
            facts.append(f"Bisa langsung WhatsApp kami di {snapshot.nomor_whatsapp}.")
    return " ".join(facts) if facts else None


# Hitung hanya untuk satu jumlah yang jelas, tanpa rentang atau pilihan berat.
_ORDER_WEIGHT = re.compile(
    r"(?:saya |aku )?(?:mau |ingin |bisa )?(?:pesan|pesen|beli|order|ambil) "
    r"(?:(?:ikan )?guram[ei] )?(\d{1,5}(?:[.,]\d{1,2})?)\s*(?:kg|kilo|kilogram)"
    r"(?: (?:ya|min|kak|dong))?[.!?]*",
    re.IGNORECASE,
)


def format_order_reply(
    snapshot: ProductSnapshot | None,
    message: str = "",
    fallback: ProductSnapshot | None = None,
) -> str:
    """Berikan perkiraan biaya ikan saja. Pesanan tetap dikonfirmasi terpisah."""
    live = snapshot or ProductSnapshot()
    local = fallback or ProductSnapshot()
    stock = live.saldo_kg if live.saldo_kg is not None else local.saldo_kg
    price = (
        live.harga_per_kg_rp
        if live.harga_per_kg_rp is not None
        else local.harga_per_kg_rp
    )
    minimum = (
        live.minimal_pemesanan_kg
        if live.minimal_pemesanan_kg is not None
        else local.minimal_pemesanan_kg
    )
    if stock is not None and stock <= 0:
        return "Maaf, Kak, guramenya sedang habis. Untuk jadwal stok berikutnya, bisa tanya lewat WhatsApp, ya."
    match = _ORDER_WEIGHT.fullmatch(message.strip())
    if match:
        kg = float(match[1].replace(",", "."))
        if minimum is not None and kg < minimum:
            return f"Minimal pesannya {_format_decimal_id(minimum)} kg, Kak. Mau ambil {_format_decimal_id(minimum)} kg dulu?"
        if stock is not None and kg > stock:
            return (
                f"Untuk {_format_decimal_id(kg)} kg, stoknya belum cukup, Kak. "
                f"Perkiraan stoknya {_format_decimal_id(stock)} kg. Bisa cek tambahan stok lewat WhatsApp, ya."
            )
        if kg > 0 and price is not None:
            return (
                f"Untuk {_format_decimal_id(kg)} kg, perkiraan harga ikannya {_format_idr(kg * price)}, Kak. "
                "Kalau diantar, ongkirnya terpisah. Untuk memastikan stok dan totalnya, "
                "bisa konfirmasi lewat WhatsApp, ya."
            )
    if price is not None:
        return (
            f"Patokan harga guramenya {_format_idr(price)} per kg, Kak. "
            "Mau ambil berapa kilo? Jumlah dan cara pengambilannya bisa dikonfirmasi lewat WhatsApp."
        )
    return "Mau pesan berapa kilo, Kak? Untuk konfirmasi stok dan harga, bisa lewat WhatsApp, ya."


def load_product_api_client_from_env() -> ProductApiClient | None:
    """Aktif jika PRODUCT_API_URL diisi di .env; jika kosong, kembali ke mode statis."""
    url = os.getenv("PRODUCT_API_URL", "").strip()
    if not url:
        return None
    timeout_sec = float(os.getenv("PRODUCT_API_TIMEOUT_SEC") or "2.5")
    cache_ttl_sec = float(os.getenv("PRODUCT_API_CACHE_TTL_SEC") or "30")
    return ProductApiClient(
        url,
        timeout_sec=timeout_sec,
        cache_ttl_sec=cache_ttl_sec,
    )
