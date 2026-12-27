"""
Yerel Ağ (On-Premise) Ollama LLM Analiz Motoru — %100 Çevrimdışı & KVKK Uyumlu.

Hiçbir öğrenci verisi buluta veya harici API'ye gönderilmez; tüm çıkarım okul
bilgisayarındaki yerel Ollama servisi (`http://127.0.0.1:11434`) üzerinden çalışır.
Varsayılan hafif Türkçe destekli model: `qwen2.5:1.5b` (~1 GB, GPU'suz okul PC'lerinde de çalışır).
Ollama kapalıysa veya erişilemezse sistem hatasız biçimde yerel ML motoruna geri döner (graceful fallback).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import requests

OLLAMA_BASE_URL = os.environ.get("SKET_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.environ.get("SKET_OLLAMA_MODEL", "qwen2.5:1.5b")

# Öncelik sırasına göre hafif ve Türkçe'de başarılı yerel modeller
PREFERRED_MODELS = [
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "qwen2.5:7b",
    "gemma3:4b",
    "gemma3:1b",
    "gemma2:2b",
    "llama3.2:3b",
    "llama3.2:1b",
]


def get_ollama_status(timeout: float = 1.5) -> Dict[str, Any]:
    """Yerel Ollama servisinin çalışıp çalışmadığını ve kurulu modelleri kontrol eder."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return {
                "available": False,
                "base_url": OLLAMA_BASE_URL,
                "active_model": None,
                "installed_models": [],
                "reason": f"HTTP {resp.status_code}",
            }
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        active = _select_best_model(models)
        return {
            "available": active is not None,
            "service_running": True,
            "base_url": OLLAMA_BASE_URL,
            "active_model": active,
            "recommended_model": DEFAULT_OLLAMA_MODEL,
            "installed_models": models,
            "reason": "Hazır" if active else f"Ollama açık ancak model yok (`ollama pull {DEFAULT_OLLAMA_MODEL}` gerekli).",
        }
    except Exception:
        return {
            "available": False,
            "service_running": False,
            "base_url": OLLAMA_BASE_URL,
            "active_model": None,
            "recommended_model": DEFAULT_OLLAMA_MODEL,
            "installed_models": [],
            "reason": "Yerel Ollama servisi çalışmıyor — yerel ML motoru aktif.",
        }


def _select_best_model(installed: List[str]) -> Optional[str]:
    if not installed:
        return None
    if DEFAULT_OLLAMA_MODEL in installed:
        return DEFAULT_OLLAMA_MODEL
    for pref in PREFERRED_MODELS:
        for m in installed:
            if m == pref or m.startswith(pref.split(":")[0] + ":"):
                return m
    return installed[0]


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", raw_text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def analyze_text_with_ollama(
    sanitized_text: str,
    model_name: Optional[str] = None,
    timeout: float = 18.0,
) -> Optional[Dict[str, Any]]:
    """
    PII maskelenmiş ortaokul/LGS öğrenci metnini yerel Ollama LLM ile bağlamsal olarak analiz eder.
    Türkçe olumsuzlama ("eskiden çarpardı ama artık sakinim") ve örtük ifadeleri yakalar;
    10-14 yaşa uygun yargısız öğrenci geri bildirimi ve rehber öğretmen önerisi üretir.
    """
    if not sanitized_text or not sanitized_text.strip():
        return None

    status = get_ollama_status(timeout=1.2)
    if not status.get("available"):
        return None

    chosen_model = model_name or status["active_model"]
    if not chosen_model:
        return None

    system_prompt = (
        "Sen bir ortaokul (5-8. sınıf, 10-14 yaş, LGS hazırlık) rehberlik destek asistanı analiz motorusun. "
        "KESİNLİKLE tıbbi veya psikiyatrik tanı koyma. Sadece verilen anonim öğrenci metnindeki sınav kaygısı "
        "düzeyini bağlamsal olarak (Türkçe olumsuzlama ve zıtlıklara dikkat ederek) değerlendir.\n"
        "SADECE geçerli bir JSON nesnesi döndür, başka hiçbir açıklama yazma:\n"
        "{\n"
        '  "risk_level": 0 veya 1 veya 2 (0=Düşük, 1=Orta, 2=Yüksek),\n'
        '  "anxiety_score": 5 ile 98 arası sayı,\n'
        '  "subdimensions": {\n'
        '    "bilissel_kuruntu": 0-100 sayı,\n'
        '    "somatik_belirti": 0-100 sayı,\n'
        '    "kacinma_tukenmislik": 0-100 sayı,\n'
        '    "sosyal_aile_baskisi": 0-100 sayı\n'
        "  },\n"
        '  "key_cues": ["metinden en fazla 4 kısa anahtar ifade"],\n'
        '  "student_headline": "10-14 yaşa uygun sıcak, yargısız kısa başlık (tanı koymadan)",\n'
        '  "student_message": "Öğrenciye 1-2 cümlelik destekleyici, cesaretlendirici Türkçe mesaj",\n'
        '  "student_tip": "1 cümlelik pratik rahatlama veya çalışma önerisi",\n'
        '  "counselor_hint": "Rehber öğretmene 1 cümlelik pedagojik görüşme ipucu"\n'
        "}"
    )

    payload = {
        "model": chosen_model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.15, "num_predict": 320},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Öğrenci anonim günlüğü:\n{sanitized_text}"},
        ],
    }

    try:
        resp = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=timeout)
        if resp.status_code != 200:
            return None
        content = resp.json().get("message", {}).get("content", "")
        parsed = _extract_json_object(content)
        if not parsed:
            return None

        risk_level = int(parsed.get("risk_level", 1))
        risk_level = max(0, min(2, risk_level))
        score = float(parsed.get("anxiety_score", {0: 22.0, 1: 54.0, 2: 84.0}[risk_level]))
        score = round(max(4.0, min(98.0, score)), 1)

        raw_sub = parsed.get("subdimensions") or {}
        subdims = {}
        for k in ("bilissel_kuruntu", "somatik_belirti", "kacinma_tukenmislik", "sosyal_aile_baskisi"):
            try:
                v = float(raw_sub.get(k, score))
            except Exception:
                v = score
            subdims[k] = round(max(5.0, min(98.0, v)), 1)

        cues = parsed.get("key_cues") or []
        if not isinstance(cues, list):
            cues = []
        cues = [str(c).strip() for c in cues if str(c).strip()][:5]

        return {
            "model": chosen_model,
            "risk_level": risk_level,
            "anxiety_score": score,
            "subdimensions": subdims,
            "key_cues": cues,
            "student_headline": str(parsed.get("student_headline") or "").strip(),
            "student_message": str(parsed.get("student_message") or "").strip(),
            "student_tip": str(parsed.get("student_tip") or "").strip(),
            "counselor_hint": str(parsed.get("counselor_hint") or "").strip(),
        }
    except Exception:
        return None
