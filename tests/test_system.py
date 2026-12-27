"""
RehberNabız (SKET-AI) — Kapsamlı Otomatik Doğrulama Test Paketi (Pytest)
Test Kapsamı:
1. KVKK Psödonimizasyon & Otomatik PII Maskeleme (TCKN, Telefon, E-posta, Ad-Soyad, Okul No)
2. Sıfır-Ham-Ses (Zero-Retention Audio) ve Sıfır-PII Veritabanı Şeması Doğrulaması
3. Ses Akustik Öznitelik Çıkarımı (librosa) & Çok Modlu Analiz (Metin + Ses)
4. Boylamsal EWMA + Trend Önceliklendirme & Tek-Günlük Sıçrama (False-Positive) Filtreleme
5. Kriz Güvenlik Katmanı & KVKK Madde 7 (Kalıcı Silme Hakkı)
6. FastAPI Uçtan Uca REST API Testleri
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.database import DB_PATH, get_kvkk_db_stats
from backend.main import app
from ml.analyzer import MultimodalAnxietyAnalyzer, compute_longitudinal_priority
from ml.audio_features import ACOUSTIC_FEATURE_NAMES, extract_acoustic_features, synthesize_demo_wav
from ml.dataset_builder import build_multimodal_dataset, split_group_stratified
from ml.kvkk import generate_anonymous_code, pseudonymize_identifier, sanitize_pii

client = TestClient(app)


def test_kvkk_pii_redaction_all_entities():
    raw = (
        "Benim adım Ali Kaya, okul numaram 1453, T.C. 12345678901, "
        "tel 0532 555 44 33, mail ali.kaya@ortaokul.edu.tr ve @alikaya_lgs."
    )
    res = sanitize_pii(raw)
    assert res.pii_detected is True
    assert "12345678901" not in res.sanitized_text
    assert "0532" not in res.sanitized_text
    assert "ali.kaya@ortaokul.edu.tr" not in res.sanitized_text
    assert "Ali Kaya" not in res.sanitized_text
    assert "1453" not in res.sanitized_text
    assert "@alikaya_lgs" not in res.sanitized_text
    types = {r["type"] for r in res.redactions}
    assert {"TC_KIMLIK", "TELEFON", "EPOSTA", "AD_SOYAD", "OKUL_NO", "SOSYAL_MEDYA"}.issubset(types)


def test_kvkk_pseudonymization_format_and_determinism():
    code1 = pseudonymize_identifier("ogrenci-secret-01", grade_level="8")
    code2 = pseudonymize_identifier("ogrenci-secret-01", grade_level="8")
    code3 = generate_anonymous_code(grade_level="7")
    assert code1 == code2
    assert code1.startswith("OGR-8-")
    assert code3.startswith("OGR-7-")
    assert "ogrenci-secret-01" not in code1


def test_zero_leakage_dataset_splits():
    df = build_multimodal_dataset(n_samples=1800, seed=2204)
    tr, va, te = split_group_stratified(df)
    assert len(tr) == 1200
    assert len(va) == 240
    assert len(te) == 360
    assert set(tr["group_id"]).isdisjoint(set(te["group_id"]))
    assert set(va["group_id"]).isdisjoint(set(te["group_id"]))
    assert set(te["label"].unique()) == {0, 1, 2}


def test_acoustic_feature_extraction_in_memory():
    wav_low = synthesize_demo_wav(stress_level=0, duration_sec=2.0, seed=10)
    wav_high = synthesize_demo_wav(stress_level=2, duration_sec=2.0, seed=10)
    f_low = extract_acoustic_features(wav_low)
    f_high = extract_acoustic_features(wav_high)

    for name in ACOUSTIC_FEATURE_NAMES:
        assert name in f_low
        assert name in f_high
    assert f_high["pitch_mean_hz"] > f_low["pitch_mean_hz"]
    assert f_high["pitch_jitter_proxy"] > f_low["pitch_jitter_proxy"]


def test_longitudinal_ewma_distinguishes_spike_from_persistent_escalation():
    escalating = [22.0, 30.0, 44.0, 58.0, 72.0, 84.0, 90.0]
    one_day_spike = [20.0, 22.0, 18.0, 24.0, 82.0]

    p_esc = compute_longitudinal_priority(escalating)
    p_spk = compute_longitudinal_priority(one_day_spike)

    assert p_esc["priority_score"] > p_spk["priority_score"]
    assert p_esc["priority_tier"] == "Yüksek Öncelik"
    assert p_spk["spike_only"] is True
    assert p_spk["priority_tier"] != "Yüksek Öncelik"


def test_crisis_safety_layer_triggers_urgent():
    analyzer = MultimodalAnxietyAnalyzer(auto_train=True)
    res = analyzer.analyze(text="Artık dayanacak gücüm kalmadı, yaşamak istemiyorum.")
    assert res["crisis_flag"] is True
    assert res["risk_level"] == 2
    assert res["anxiety_score"] >= 96.0
    assert res["student_feedback"]["tone"] == "acil_destek"


def test_api_end_to_end_multimodal_and_kvkk_erasure():
    # 1. Sağlık ve KVKK şema kontrolü
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["kvkk_zero_audio_retention"] is True

    # 2. Açık rıza olmadan kayıt reddi
    r_no_consent = client.post("/api/student/register", json={"grade_level": "8", "consent_given": False})
    assert r_no_consent.status_code == 400

    # 3. Anonim kod üretimi
    r_reg = client.post("/api/student/register", json={"grade_level": "8", "consent_given": True})
    assert r_reg.status_code == 200
    anon_id = r_reg.json()["anon_id"]

    # 4. Çok modlu (metin + WAV ses) gönderimi ve PII maskeleme
    wav_bytes = synthesize_demo_wav(stress_level=2, duration_sec=2.0, seed=99)
    r_multi = client.post(
        "/api/analyze/multimodal",
        data={
            "anon_id": anon_id,
            "grade_level": "8",
            "text": "Benim adım Mehmet Demir 0533 999 88 77 LGS denemesinde kalbim çok çarpıyor ve nefesim daralıyor.",
            "consent_given": "true",
            "save_to_history": "true",
        },
        files={"audio": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
    )
    assert r_multi.status_code == 200
    body = r_multi.json()
    assert body["modality"] == "multimodal"
    assert body["raw_audio_stored"] is False
    assert body["pii_detected"] is True
    assert "Mehmet Demir" not in body["sanitized_text"]
    assert "0533" not in body["sanitized_text"]

    # 5. Rehberlik kuyruğunda görünme & profil detayı
    r_prof = client.get(f"/api/counselor/student/{anon_id}")
    assert r_prof.status_code == 200
    assert len(r_prof.json()["entries"]) == 1

    # 6. KVKK denetimi: sıfır ham ses ve sıfır kimlik sütunu
    r_audit = client.get("/api/kvkk/audit")
    assert r_audit.status_code == 200
    db_ver = r_audit.json()["database_verification"]
    assert db_ver["raw_audio_files_stored"] == 0
    assert db_ver["identity_columns_in_schema"] == []

    # 7. KVKK Madde 7 — Kalıcı Silme Hakkı
    r_del = client.delete(f"/api/kvkk/student/{anon_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True

    r_after = client.get(f"/api/counselor/student/{anon_id}")
    assert r_after.status_code == 404


def test_ollama_hybrid_fusion_and_offline_fallback(monkeypatch):
    # 1. /api/ollama/status uç noktası her durumda 200 döner
    r_st = client.get("/api/ollama/status")
    assert r_st.status_code == 200
    assert "available" in r_st.json()

    analyzer = MultimodalAnxietyAnalyzer(auto_train=True)

    # 2. Ollama çevrimdışıyken yerel ML fallback hatasız çalışır
    monkeypatch.setattr("ml.analyzer.analyze_text_with_ollama", lambda text: None)
    r_off = analyzer.analyze(text="LGS denemesinde kalbim çok çarpıyor ve ellerim titriyor.", use_ollama=True)
    assert r_off["ollama_used"] is False
    assert "Yerel ML" in r_off["ai_engine"]

    # 3. Ollama aktifken hibrit füzyon + kişiselleştirilmiş 10-14 yaş mesajı üretir
    monkeypatch.setattr(
        "ml.analyzer.analyze_text_with_ollama",
        lambda text: {
            "model": "qwen2.5:1.5b",
            "risk_level": 0,
            "anxiety_score": 18.0,
            "subdimensions": {
                "bilissel_kuruntu": 20.0,
                "somatik_belirti": 15.0,
                "kacinma_tukenmislik": 14.0,
                "sosyal_aile_baskisi": 18.0,
            },
            "key_cues": ["artık panik yapmıyorum", "kontrol bende"],
            "student_headline": "Harika bir denge yakalamışsın!",
            "student_message": "LGS hazırlığında sakin kalabilmen çok değerli.",
            "student_tip": "Düzenli uyku ve kısa molaları sürdür.",
            "counselor_hint": "Olumlu baş etme becerisi gözleniyor.",
        },
    )
    r_on = analyzer.analyze(
        text="Eskiden LGS denemesi öncesi kalbim çok çarpardı ama artık hiç panik yapmıyorum, kontrol bende.",
        use_ollama=True,
    )
    assert r_on["ollama_used"] is True
    assert "qwen2.5:1.5b" in r_on["ai_engine"]
    assert r_on["student_feedback"]["headline"] == "Harika bir denge yakalamışsın!"
    assert r_on["counselor_hint"] == "Olumlu baş etme becerisi gözleniyor."

