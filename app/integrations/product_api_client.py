import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.profiling import record_cache
from app.preprocessing import clean_text

logger = logging.getLogger(__name__)

_PRICE_RE = re.compile(
    r"\b(harga(?:nya)?|rp|rupiah|berapa per kg|sekilo berapa|biaya (?:ikan|guram[ei]))\b"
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
}


def requested_product_fields(user_message: str) -> set[str]:
    """Gunakan aturan yang sama untuk memilih API dan menyusun jawaban."""
    text = _SERVICE_PRICE_RE.sub("", clean_text(user_message))
    fields = {
        field for field, pattern in _PRODUCT_FIELDS.items() if pattern.search(text)
    }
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
    user_message: str, snapshot: ProductSnapshot | None
) -> str | None:
    """Bangun jawaban faktual langsung dari API FS agar angka tidak dikarang LLM."""
    if snapshot is None:
        return None

    fields = requested_product_fields(user_message)
    nama = snapshot.nama_produk or "ikan gurame konsumsi"
    facts: list[str] = []

    if "harga_per_kg_rp" in fields and snapshot.harga_per_kg_rp is not None:
        facts.append(
            f"Harga {nama} saat ini {_format_idr(snapshot.harga_per_kg_rp)} per kg."
        )
    if "saldo_kg" in fields and snapshot.saldo_kg is not None:
        if snapshot.saldo_kg > 0:
            facts.append(
                f"Stok yang tercatat saat ini {_format_decimal_id(snapshot.saldo_kg)} kg."
            )
        else:
            facts.append("Stok yang tercatat saat ini sedang habis.")
    if "minimal_pemesanan_kg" in fields and snapshot.minimal_pemesanan_kg is not None:
        facts.append(
            f"Minimal pemesanan {_format_decimal_id(snapshot.minimal_pemesanan_kg)} kg."
        )
    if "rata_ikan_per_kg" in fields and snapshot.rata_ikan_per_kg is not None:
        facts.append(
            f"Rata-rata isi sekitar {_format_decimal_id(snapshot.rata_ikan_per_kg)} ekor per kg."
        )
    if "alamat" in fields and snapshot.alamat:
        facts.append(f"Lokasi usaha berada di {snapshot.alamat}.")
    if "jam_operasional" in fields and snapshot.jam_operasional:
        facts.append(f"Jam operasional: {snapshot.jam_operasional}.")

    return " ".join(facts) if facts else None


def format_order_reply(snapshot: ProductSnapshot | None) -> str:
    """Susun balasan pemesanan dari fakta API FS (menghindari duplikasi kalimat WA)."""
    if snapshot is None:
        return (
            "Silakan konfirmasi jumlah kilogram, ketersediaan stok, harga, dan "
            "pilihan ambil di lokasi, COD, atau antar melalui WhatsApp pengelola."
        )
    nama = snapshot.nama_produk or "ikan gurame konsumsi"
    if snapshot.saldo_kg is not None and snapshot.saldo_kg <= 0:
        return (
            f"Stok {nama} saat ini tercatat sedang habis. "
            "Silakan konfirmasi jadwal ketersediaan berikutnya melalui tombol WhatsApp di bawah."
        )

    parts: list[str] = []
    if snapshot.harga_per_kg_rp is not None:
        parts.append(f"harga {_format_idr(snapshot.harga_per_kg_rp)}/kg")
    if snapshot.saldo_kg is not None:
        parts.append(f"stok tercatat {_format_decimal_id(snapshot.saldo_kg)} kg")
    if snapshot.minimal_pemesanan_kg is not None:
        parts.append(
            f"minimal pemesanan {_format_decimal_id(snapshot.minimal_pemesanan_kg)} kg"
        )

    if parts:
        description = (
            f"Saat ini {nama} tersedia dengan"
            if snapshot.saldo_kg is not None
            else f"Informasi {nama} saat ini,"
        )
        return (
            f"{description} {', '.join(parts)}. "
            "Untuk konfirmasi jumlah pesanan serta pilihan ambil di lokasi, COD, atau antar, "
            "silakan lanjutkan melalui tombol WhatsApp di bawah."
        )
    return (
        "Untuk konfirmasi ketersediaan stok, harga terbaru, jumlah pesanan (kg), "
        "serta pilihan ambil di lokasi, COD, atau antar, silakan lanjutkan melalui "
        "tombol WhatsApp di bawah."
    )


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
