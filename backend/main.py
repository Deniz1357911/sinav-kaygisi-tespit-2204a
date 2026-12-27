"""
RehberNabız (SKET-AI) — Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısı Erken Tespit ve Rehberlik Destek Sistemi
FastAPI REST API & Statik Arayüz Sunucusu (KVKK Uyumlu, Sıfır-PII, Sıfır-Ham-Ses)
"""

from __future__ import annotations

from pathlib import Path
import socket
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database import (
    DB_PATH,
    add_counselor_action,
    delete_student_data,
    fetch_all_students_with_entries,
    fetch_student_detail,
    get_kvkk_db_stats,
    init_db,
    save_entry,
)
from backend.seed_demo import seed_demo_school
from ml.analyzer import (
    MultimodalAnxietyAnalyzer,
    compute_longitudinal_priority,
    load_colab_results,
)
from ml.audio_features import synthesize_demo_wav
from ml.kvkk import (
    build_kvkk_compliance_report,
    generate_anonymous_code,
    sanitize_pii,
)
from ml.ollama_engine import get_ollama_status

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="RehberNabız (SKET-AI) — Ortaokul (LGS) Sınav Kaygısı Erken Tespit Sistemi",
    description="TÜBİTAK 2204-A | Ortaokul Öğrencilerinde (LGS Hazırlık) Ses ve Metin Analiziyle KVKK Uyumlu Sınav Kaygısı Erken Tespit ve Rehberlik Destek Sistemi",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = MultimodalAnxietyAnalyzer(auto_train=True)
init_db(DB_PATH)
# İlk açılışta veritabanı boşsa gerçekçi demo okul kohortunu yükle
if get_kvkk_db_stats(DB_PATH)["total_anonymous_profiles"] == 0:
    seed_demo_school(analyzer, DB_PATH, reset=False)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# --- Pydantic Şemaları ---
class RegisterRequest(BaseModel):
    grade_level: str = Field(default="8", description="Sınıf düzeyi (5, 6, 7, 8)")
    consent_given: bool = Field(..., description="KVKK Aydınlatma ve Açık Rıza onayı")
    parent_consent_confirmed: bool = Field(default=True, description="18 yaş altı veli onamı teyidi")


class TextAnalysisRequest(BaseModel):
    anon_id: str = Field(..., min_length=4, max_length=32)
    grade_level: str = Field(default="8")
    text: str = Field(..., min_length=5, max_length=2500)
    consent_given: bool = Field(default=True)
    save_to_history: bool = Field(default=True)
    use_ollama: bool = Field(default=True)


class DemoVoiceRequest(BaseModel):
    anon_id: str = Field(..., min_length=4, max_length=32)
    grade_level: str = Field(default="8")
    stress_level: int = Field(default=2, ge=0, le=2)
    text: Optional[str] = Field(default=None)
    consent_given: bool = Field(default=True)
    save_to_history: bool = Field(default=True)
    use_ollama: bool = Field(default=True)


class CounselorActionRequest(BaseModel):
    action_type: str = Field(..., min_length=2, max_length=80)
    note: str = Field(default="", max_length=600)
    new_status: Optional[str] = Field(default=None, max_length=60)


class PIITestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)


# --- Statik Ana Sayfa ---
@app.get("/", include_in_schema=False)
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return {"message": "RehberNabız API çalışıyor. Frontend henüz yüklenmedi."}
    return FileResponse(str(index_path))


def _detect_lan_urls(port: int = 8000) -> List[str]:
    urls = [f"http://127.0.0.1:{port}"]
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            urls.append(f"http://{ip}:{port}")
    except Exception:
        pass
    return urls


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "RehberNabız SKET-AI (Ortaokul / LGS — Yerel Ağ & Ollama)",
        "kvkk_zero_audio_retention": True,
        "local_only_no_cloud": True,
        "local_model_ready": analyzer.text_pipeline is not None and analyzer.acoustic_pipeline is not None,
        "ollama": get_ollama_status(),
        "lan_urls": _detect_lan_urls(),
        "colab_results_loaded": load_colab_results() is not None,
    }


@app.get("/api/ollama/status")
def ollama_status() -> Dict[str, Any]:
    return get_ollama_status()


@app.post("/api/student/register")
def register_anonymous_student(req: RegisterRequest) -> Dict[str, Any]:
    if not req.consent_given:
        raise HTTPException(
            status_code=400,
            detail="KVKK Aydınlatma Metni ve Açık Rıza onayı olmadan anonim kod oluşturulamaz.",
        )
    anon_id = generate_anonymous_code(grade_level=req.grade_level)
    return {
        "anon_id": anon_id,
        "grade_level": req.grade_level,
        "kvkk_notice": "Bu kod kimlik bilginizle sistemde eşleştirilmez. Yalnızca rehberlik servisindeki çevrimdışı kasa defterine not edebilirsiniz.",
    }


@app.post("/api/analyze/text")
def analyze_text_entry(req: TextAnalysisRequest) -> Dict[str, Any]:
    if not req.consent_given:
        raise HTTPException(status_code=400, detail="KVKK açık rıza onayı zorunludur.")
    result = analyzer.analyze(text=req.text, use_ollama=req.use_ollama)
    entry_id = None
    if req.save_to_history:
        entry_id = save_entry(
            anon_id=req.anon_id.strip().upper(),
            grade_level=req.grade_level,
            analysis=result,
            db_path=DB_PATH,
        )
    return {"entry_id": entry_id, "anon_id": req.anon_id.strip().upper(), **result}


@app.post("/api/analyze/multimodal")
async def analyze_multimodal_entry(
    anon_id: str = Form(...),
    grade_level: str = Form("8"),
    text: Optional[str] = Form(None),
    consent_given: bool = Form(True),
    save_to_history: bool = Form(True),
    use_ollama: bool = Form(True),
    audio: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    if not consent_given:
        raise HTTPException(status_code=400, detail="KVKK açık rıza onayı zorunludur.")

    audio_bytes: Optional[bytes] = None
    if audio is not None:
        audio_bytes = await audio.read()
        if len(audio_bytes) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Ses kaydı 12 MB sınırını aşıyor.")

    if (not text or not text.strip()) and not audio_bytes:
        raise HTTPException(status_code=400, detail="En az bir metin veya ses kaydı sağlanmalıdır.")

    try:
        result = analyzer.analyze(text=text, audio_bytes=audio_bytes, use_ollama=use_ollama)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        # Ham ses belleği referansını açıkça serbest bırak
        audio_bytes = None

    entry_id = None
    clean_id = anon_id.strip().upper()
    if save_to_history:
        entry_id = save_entry(
            anon_id=clean_id,
            grade_level=grade_level,
            analysis=result,
            db_path=DB_PATH,
        )
    return {"entry_id": entry_id, "anon_id": clean_id, **result}


@app.post("/api/analyze/demo-voice")
def analyze_demo_voice(req: DemoVoiceRequest) -> Dict[str, Any]:
    """Mikrofon erişimi olmadan gerçek akustik sinyal işleme (librosa) demosunu çalıştırır."""
    if not req.consent_given:
        raise HTTPException(status_code=400, detail="KVKK açık rıza onayı zorunludur.")
    wav_bytes = synthesize_demo_wav(stress_level=req.stress_level, duration_sec=3.0, seed=2204 + req.stress_level * 11)
    result = analyzer.analyze(text=req.text, audio_bytes=wav_bytes, use_ollama=req.use_ollama)
    del wav_bytes

    entry_id = None
    clean_id = req.anon_id.strip().upper()
    if req.save_to_history:
        entry_id = save_entry(
            anon_id=clean_id,
            grade_level=req.grade_level,
            analysis=result,
            db_path=DB_PATH,
        )
    return {"entry_id": entry_id, "anon_id": clean_id, **result}


@app.get("/api/counselor/queue")
def get_counselor_queue(
    grade: Optional[str] = None,
    tier: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Rehber öğretmen risk önceliklendirme (triyaj) kuyruğunu ve okul geneli
    anonim özet istatistiklerini döndürür.
    """
    students = fetch_all_students_with_entries(DB_PATH)
    queue: List[Dict[str, Any]] = []
    grade_buckets: Dict[str, List[float]] = {"5": [], "6": [], "7": [], "8": []}
    tier_counts = {"ACİL": 0, "Yüksek Öncelik": 0, "Takip": 0, "Normal": 0}
    spike_filtered_count = 0

    for s in students:
        entries = s["entries"]
        if not entries:
            continue
        scores = [float(e["anxiety_score"]) for e in entries]
        crisis_flags = [bool(e["crisis_flag"]) for e in entries]
        prio = compute_longitudinal_priority(scores, crisis_flags)

        latest = entries[-1]
        g = str(s["grade_level"])
        grade_buckets.setdefault(g, []).append(prio["priority_score"])
        tier_counts[prio["priority_tier"]] = tier_counts.get(prio["priority_tier"], 0) + 1
        if prio["spike_only"]:
            spike_filtered_count += 1

        if grade and grade != "ALL" and g != grade:
            continue
        if tier and tier != "ALL" and prio["priority_tier"] != tier:
            continue

        top_subdim = max(latest["subdimensions"].items(), key=lambda x: x[1])[0] if latest["subdimensions"] else "bilissel_kuruntu"
        queue.append(
            {
                "anon_id": s["anon_id"],
                "grade_level": g,
                "counselor_status": s["counselor_status"],
                "entry_count": len(entries),
                "latest_date": latest["created_at"],
                "latest_score": latest["anxiety_score"],
                "latest_modality": latest["modality"],
                "latest_risk_label": latest["risk_label"],
                "dominant_subdimension": top_subdim,
                "recent_scores": scores[-7:],
                "top_xai_terms": latest["xai_terms"][:4],
                **prio,
            }
        )

    queue.sort(key=lambda x: (x["has_crisis"], x["priority_score"], x["trend_slope"]), reverse=True)

    grade_summary = []
    for g in ["5", "6", "7", "8"]:
        vals = grade_buckets.get(g, [])
        avg = round(sum(vals) / len(vals), 1) if vals else 0.0
        high_n = sum(1 for v in vals if v >= 72.0)
        grade_summary.append({"grade": f"{g}. Sınıf", "grade_code": g, "student_count": len(vals), "avg_priority": avg, "high_risk_count": high_n})

    return {
        "summary": {
            "total_students": sum(tier_counts.values()),
            "urgent_or_high": tier_counts["ACİL"] + tier_counts["Yüksek Öncelik"],
            "tier_counts": tier_counts,
            "spike_filtered_count": spike_filtered_count,
            "grade_summary": grade_summary,
        },
        "queue": queue,
    }


@app.get("/api/counselor/student/{anon_id}")
def get_student_profile(anon_id: str) -> Dict[str, Any]:
    detail = fetch_student_detail(anon_id.strip().upper(), DB_PATH)
    if not detail:
        raise HTTPException(status_code=404, detail="Anonim öğrenci kodu bulunamadı.")
    scores = [float(e["anxiety_score"]) for e in detail["entries"]]
    crisis_flags = [bool(e["crisis_flag"]) for e in detail["entries"]]
    prio = compute_longitudinal_priority(scores, crisis_flags)
    return {**detail, "longitudinal": prio}


@app.post("/api/counselor/student/{anon_id}/action")
def record_counselor_action(anon_id: str, req: CounselorActionRequest) -> Dict[str, Any]:
    clean_id = anon_id.strip().upper()
    if not fetch_student_detail(clean_id, DB_PATH):
        raise HTTPException(status_code=404, detail="Anonim öğrenci kodu bulunamadı.")
    status_map = {
        "Görüşme Planlandı": "Görüşme Planlandı",
        "Görüşme Yapıldı": "Görüşme Yapıldı",
        "Takibe Alındı": "Takipte",
        "Veli Bilgilendirildi": "Veli İletişimi",
    }
    new_status = req.new_status or status_map.get(req.action_type, "Takipte")
    return add_counselor_action(
        anon_id=clean_id,
        action_type=req.action_type,
        note=req.note,
        new_status=new_status,
        db_path=DB_PATH,
    )


@app.get("/api/kvkk/audit")
def kvkk_audit() -> Dict[str, Any]:
    return {
        "compliance": build_kvkk_compliance_report(),
        "database_verification": get_kvkk_db_stats(DB_PATH),
    }


@app.post("/api/kvkk/test-pii")
def test_pii_redaction(req: PIITestRequest) -> Dict[str, Any]:
    res = sanitize_pii(req.text)
    return {
        "original_length": len(req.text),
        "sanitized_text": res.sanitized_text,
        "pii_detected": res.pii_detected,
        "redactions": res.redactions,
    }


@app.delete("/api/kvkk/student/{anon_id}")
def erase_student_data(anon_id: str) -> Dict[str, Any]:
    deleted = delete_student_data(anon_id.strip().upper(), DB_PATH)
    if not deleted:
        raise HTTPException(status_code=404, detail="Silinecek anonim profil bulunamadı.")
    return {"deleted": True, "anon_id": anon_id.strip().upper(), "law_reference": "6698 Sayılı KVKK Madde 7"}


@app.get("/api/model/metrics")
def get_model_metrics() -> Dict[str, Any]:
    return {
        "local_production_model": analyzer.local_metrics,
        "colab_gpu_experiments": load_colab_results(),
    }


@app.post("/api/demo/reset")
def reset_demo_school() -> Dict[str, Any]:
    n = seed_demo_school(analyzer, DB_PATH, reset=True)
    return {"reset": True, "seeded_entries": n}
