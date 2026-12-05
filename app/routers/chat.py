from fastapi import APIRouter, HTTPException, status
from app.schemas import ChatRequest, ChatResponse, ErrorResponse
from app.preprocessing import clean_text

router = APIRouter(prefix="/api/v1", tags=["Chatbot"])

MAX_MESSAGE_LENGTH = 500


def raise_invalid_input(message: str, detail: str) -> None:
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={
            "status": "error",
            "error_code": "INVALID_INPUT",
            "message": message,
            "detail": detail,
        },
    )


def validate_chat_input(payload: ChatRequest) -> str:
    # 1. Validasi session_id tidak boleh kosong/spasi
    if not payload.session_id or not payload.session_id.strip():
        raise_invalid_input(
            message="Session ID tidak valid.",
            detail="Field 'session_id' tidak boleh kosong atau hanya berisi spasi.",
        )

    # 2. Validasi pesan mentah tidak boleh kosong/spasi
    raw_message = payload.message.strip()
    if not raw_message:
        raise_invalid_input(
            message="Input pesan tidak valid.",
            detail="Field 'message' tidak boleh kosong atau hanya berisi spasi.",
        )

    # 3. Validasi batas panjang karakter
    if len(raw_message) > MAX_MESSAGE_LENGTH:
        raise_invalid_input(
            message=f"Pesan terlalu panjang (maksimal {MAX_MESSAGE_LENGTH} karakter).",
            detail=f"Panjang pesan saat ini {len(raw_message)} karakter.",
        )

    # 4. Validasi hasil preprocessing (menolak input yang hanya berisi simbol/emoji)
    cleaned_text = clean_text(raw_message)
    if not cleaned_text:
        raise_invalid_input(
            message="Pesan tidak mengandung kata atau angka yang dapat diproses.",
            detail="Input hanya berisi simbol atau karakter non-alfanumerik.",
        )

    return cleaned_text


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def chat_endpoint(payload: ChatRequest):
    # Jalankan validasi berlapis sebelum memanggil layanan AI
    user_text = validate_chat_input(payload)

    try:
        if "keluhan" in user_text:
            return ChatResponse(
                intent="keluhan",
                reply="Mohon maaf atas ketidaknyamanannya. Pesan Anda akan diteruskan langsung kepada pengelola Gurami Konsumsi Mang Ujang.",
                redirect_whatsapp=True,
            )

        if "pesan" in user_text or "beli" in user_text:
            return ChatResponse(
                intent="pemesanan",
                reply="Baik, untuk pemesanan ikan gurame silakan lanjutkan konfirmasi jumlah kg dan metode COD/ambil di lokasi melalui WhatsApp kami.",
                redirect_whatsapp=True,
            )

        return ChatResponse(
            intent="tanya_produk",
            reply="Halo! Selamat datang di Gurami Konsumsi Mang Ujang. Kami menyediakan ikan gurame konsumsi ukuran besar dijual per kilogram. Ada yang bisa dibantu?",
            redirect_whatsapp=False,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "error",
                "error_code": "AI_SERVICE_UNAVAILABLE",
                "message": "Maaf, layanan asisten AI sedang sibuk. Silakan coba beberapa saat lagi atau hubungi pengelola via WhatsApp.",
                "detail": str(exc),
            },
        )