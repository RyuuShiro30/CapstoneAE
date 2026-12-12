from pathlib import Path
import anyio
import pytest
from app.ai.rag_pipeline import (
    BOUNDED_SYSTEM_PROMPT,
    MAX_OUTPUT_TOKENS,
    MAX_RAG_CHUNKS,
    BoundedProductRAG,
)

KB_PATH = Path("app/Data/pengetahuan_produk.csv")


@pytest.mark.skipif(
    not KB_PATH.exists(),
    reason="pengetahuan_produk.csv belum tersedia di app/Data/",
)
def test_rag_retrieves_verified_facts_and_handles_synonyms():
    rag = BoundedProductRAG(KB_PATH)

    size_facts = rag.retrieve("Ukuran gurame berapa ekor per kg?")
    assert len(size_facts) > 0
    assert "3–4 ekor per kilogram" in size_facts[0].teks

    olahan_facts = rag.retrieve("Apakah jual gurame bakar atau pepes?")
    assert len(olahan_facts) > 0
    assert "tidak menjual gurami olahan" in olahan_facts[0].teks

    bibit_facts = rag.retrieve("Jual bibit gurami nggak?")
    assert len(bibit_facts) > 0
    assert "tidak menjual bibit" in bibit_facts[0].teks


@pytest.mark.skipif(
    not KB_PATH.exists(),
    reason="pengetahuan_produk.csv belum tersedia di app/Data/",
)
def test_rag_static_only_mode_excludes_dynamic_demo_rows():
    rag_static = BoundedProductRAG(KB_PATH, include_dynamic_demo=False)
    results = rag_static.retrieve("Berapa harga gurame per kg?")
    assert len(results) > 0
    assert all(item.jenis == "tetap" for item in results)


@pytest.mark.skipif(
    not KB_PATH.exists(),
    reason="pengetahuan_produk.csv belum tersedia di app/Data/",
)
def test_rag_bounded_prompt_and_llm_fallback():
    class StubLLM:
        def __init__(self) -> None:
            self.last_prompt = ""
            self.last_max_tokens = 0

        async def generate(
            self, prompt: str, *, max_tokens: int = 120, temperature: float = 0.2
        ) -> str:
            self.last_prompt = prompt
            self.last_max_tokens = max_tokens
            return "Ukuran gurame konsumsi berkisar 3–4 ekor per kg."

    class FailingLLM:
        async def generate(
            self, prompt: str, *, max_tokens: int = 120, temperature: float = 0.2
        ) -> str:
            raise TimeoutError("LLM timeout")

    async def run() -> None:
        stub = StubLLM()
        rag_with_llm = BoundedProductRAG(KB_PATH, llm_client=stub)
        reply = await rag_with_llm.answer("Ukuran guramenya berapa ekor per kg?")

        assert "3–4 ekor per kg" in reply
        assert BOUNDED_SYSTEM_PROMPT in stub.last_prompt
        assert stub.last_max_tokens == MAX_OUTPUT_TOKENS
        assert len(rag_with_llm.retrieve("gurami")) <= MAX_RAG_CHUNKS

        # Jika LLM timeout, sistem otomatis jatuh aman ke teks terverifikasi
        rag_fallback = BoundedProductRAG(KB_PATH, llm_client=FailingLLM())
        fallback_reply = await rag_fallback.answer("Ukuran guramenya berapa ekor per kg?")
        assert "3–4 ekor per kilogram" in fallback_reply

    anyio.run(run)