from app.ai.intent_router import decide_route


def test_route_tanya_produk_without_wa_escalation():
    decision = decide_route("Ukuran gurame berapa ekor per kg?", "tanya_produk")
    assert decision.intent == "tanya_produk"
    assert decision.use_rag is True
    assert decision.redirect_whatsapp is False
    assert decision.wa_scenario is None


def test_route_tanya_produk_with_policy_confirmation_triggers_wa():
    decision = decide_route("Kalau minta dibersihkan kena biaya berapa?", "tanya_produk")
    assert decision.intent == "tanya_produk"
    assert decision.use_rag is True
    assert decision.redirect_whatsapp is True
    assert decision.wa_scenario == "konfirmasi_produk"


def test_route_pemesanan_uses_rag_and_redirects_wa():
    decision = decide_route("Mau pesan gurame 3 kg untuk besok", "pemesanan")
    assert decision.intent == "pemesanan"
    assert decision.use_rag is True
    assert decision.redirect_whatsapp is True
    assert decision.wa_scenario == "pemesanan"


def test_route_complaint_overrides_order_intent():
    decision = decide_route(
        "Mau pesan lagi tapi pesanan kemarin timbangannya kurang",
        "pemesanan",
    )
    assert decision.intent == "keluhan"
    assert decision.use_rag is False
    assert decision.redirect_whatsapp is True
    assert decision.wa_scenario == "keluhan"


def test_route_lain_lain_bypasses_rag_and_wa():
    decision = decide_route("Bantu kerjakan tugas matematika", "lain_lain")
    assert decision.intent == "lain_lain"
    assert decision.use_rag is False
    assert decision.redirect_whatsapp is False
    assert decision.wa_scenario is None