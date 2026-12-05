import logging
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import Settings
from app.routers import chat
from app.services.chat_service import ChatService

logger = logging.getLogger(__name__)


async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "status": "error",
            "error_code": "INVALID_INPUT",
            "message": "Input yang dikirim tidak valid atau pesan kosong.",
            "detail": [
                {field: error[field] for field in ("type", "loc", "msg")}
                for error in exc.errors()
            ],
        },
    )


async def http_exception_handler(
    _request: Request, exc: HTTPException
) -> JSONResponse:
    if (
        exc.status_code == status.HTTP_400_BAD_REQUEST
        and isinstance(exc.detail, dict)
        and "error_code" in exc.detail
    ):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


async def unhandled_exception_handler(
    _request: Request, _exc: Exception
) -> JSONResponse:
    logger.exception("Unhandled server exception tertangkap di level aplikasi")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "error",
            "error_code": "AI_SERVICE_UNAVAILABLE",
            "message": "Maaf, layanan sedang mengalami gangguan sementara. Silakan coba kembali beberapa saat lagi.",
            "detail": "Kesalahan internal pada server.",
        },
    )


async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "gurami-mang-ujang-ai"}


def create_app(
    settings: Settings | None = None, *, chat_service: ChatService | None = None
) -> FastAPI:
    """Create the existing API with a reusable chatbot service."""
    settings = settings if settings is not None else Settings.from_env()
    application = FastAPI(
        title="AI Chatbot API - Gurami Konsumsi Mang Ujang",
        description=(
            "REST API layanan AI Customer Service Chatbot untuk "
            "UMKM Gurami Konsumsi Mang Ujang."
        ),
        version="1.0.0",
    )
    application.state.chat_service = (
        chat_service if chat_service is not None else ChatService(settings)
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_exception_handler(
        RequestValidationError, validation_exception_handler
    )
    application.add_exception_handler(HTTPException, http_exception_handler)
    application.add_exception_handler(Exception, unhandled_exception_handler)
    application.get("/health", tags=["System"], response_model=None)(health_check)
    application.include_router(chat.router)
    return application


app = create_app()