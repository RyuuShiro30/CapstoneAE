import os
from typing import Any

import httpx

from app.ai.generation import GenerationQuotaExceeded


class ProprietaryLLMClient:
    """Adapter REST ringan untuk API proprietary (Gemini / OpenAI) dengan timeout aman."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        timeout_sec: float = 8.0,
    ) -> None:
        self.provider = provider.strip().lower()
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_sec = timeout_sec

    async def generate(
        self,
        prompt: Any,
        *,
        max_tokens: int = 120,
        temperature: float = 0.2,
    ) -> str:
        if hasattr(prompt, "system") and hasattr(prompt, "user"):
            system_text = str(prompt.system)
            user_text = str(prompt.user)
        else:
            system_text = ""
            user_text = str(prompt)

        if self.provider == "gemini":
            return await self._call_gemini(
                system_text, user_text, max_tokens=max_tokens, temperature=temperature
            )
        if self.provider == "openai":
            return await self._call_openai(
                system_text, user_text, max_tokens=max_tokens, temperature=temperature
            )
        raise ValueError(f"LLM_PROVIDER tidak didukung: {self.provider}")

    async def _call_gemini(
        self,
        system_text: str,
        user_text: str,
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        # Biarkan ajakan WhatsApp diatur oleh pipeline_orchestrator.py
        # agar selalu sinkron dengan tombol WA (redirect_whatsapp) di UI.
        extra_rule = (
            "Aturan prioritas: Jangan menyebutkan atau mengajak pengguna menghubungi "
            "WhatsApp dalam balasan, karena tombol WhatsApp diatur terpisah oleh sistem."
        )
        combined_system = (
            f"{system_text}\n{extra_rule}" if system_text else extra_rule
        )
        payload["system_instruction"] = {"parts": [{"text": combined_system}]}

        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=payload)

        if resp.status_code == 429:
            raise GenerationQuotaExceeded("Kuota Gemini API tercapai.")
        resp.raise_for_status()

        data = resp.json()
        candidates = data.get("candidates") or []
        parts = (
            (candidates[0].get("content") or {}).get("parts") or []
            if candidates
            else []
        )
        text = "".join(
            p["text"] for p in parts if isinstance(p.get("text"), str)
        ).strip()
        if not text:
            raise RuntimeError("Respons Gemini kosong.")
        return text

    async def _call_openai(
        self,
        system_text: str,
        user_text: str,
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        messages: list[dict[str, str]] = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": user_text})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=payload)

        if resp.status_code == 429:
            raise GenerationQuotaExceeded("Kuota OpenAI API tercapai.")
        resp.raise_for_status()

        data = resp.json()
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = msg.get("content")
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            raise RuntimeError("Respons OpenAI kosong.")
        return text


def load_llm_client_from_env() -> ProprietaryLLMClient | None:
    """Mengembalikan client API jika env lengkap, atau None agar fallback lokal."""
    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
    timeout_sec = float(os.getenv("LLM_TIMEOUT_SEC") or "8")

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "").strip()
        if api_key and model:
            return ProprietaryLLMClient(
                "gemini", api_key, model, timeout_sec=timeout_sec
            )
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_MODEL", "").strip()
        if api_key and model:
            return ProprietaryLLMClient(
                "openai", api_key, model, timeout_sec=timeout_sec
            )

    return None