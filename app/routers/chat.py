import logging

from fastapi import APIRouter, HTTPException, Request, Response, status

from app.core.config import is_env_enabled
from app.core.profiling import measure, profile_chat
from app.preprocessing import clean_text
from app.schemas import ChatRequest, ChatResponse, ErrorResponse

logger = logging.getLogger(__name__)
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
    if not payload.session_id or not payload.session_id.strip():
        raise_invalid_input(
            message="Session ID tidak valid.",
            detail="Field 'session_id' tidak boleh kosong atau hanya berisi spasi.",
        )

    raw_message = payload.message.strip()
    if not raw_message:
        raise_invalid_input(
            message="Input pesan tidak valid.",
            detail="Field 'message' tidak boleh kosong atau hanya berisi spasi.",
        )

    if len(raw_message) > MAX_MESSAGE_LENGTH:
        raise_invalid_input(
            message=f"Pesan terlalu panjang (maksimal {MAX_MESSAGE_LENGTH} karakter).",
            detail=f"Panjang pesan saat ini {len(raw_message)} karakter.",
        )

    if not clean_text(raw_message):
        raise_invalid_input(
            message="Pesan tidak mengandung kata atau angka yang dapat diproses.",
            detail="Input hanya berisi simbol atau karakter non-alfanumerik.",
        )

    return raw_message


@router.post(
    "/chat",
    response_model=ChatResponse,
    response_model_exclude_none=True,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def chat_endpoint(request: Request, payload: ChatRequest, response: Response):
    try:
        with profile_chat(is_env_enabled("CHAT_PROFILE")) as profile:
            with measure("validation"):
                validated_message = validate_chat_input(payload)
            result = await request.app.state.chat_service.respond(validated_message)
        if profile is not None:
            response.headers["Server-Timing"] = profile.header()
        return result
    except HTTPException:
        raise
    except Exception:
        logger.exception("Terjadi kegagalan layanan saat memproses /api/v1/chat")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "error",
                "error_code": "AI_SERVICE_UNAVAILABLE",
                "message": "Maaf, layanan asisten AI sedang sibuk. Silakan coba beberapa saat lagi atau hubungi pengelola via WhatsApp.",
                "detail": "Terjadi gangguan internal pada layanan chatbot.",
            },
        )
