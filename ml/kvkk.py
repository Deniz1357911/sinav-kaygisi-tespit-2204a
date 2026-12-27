"""
KVKK Uyumlu Mahremiyet, Psödonimizasyon ve PII Maskeleme Modülü
6698 Sayılı Kişisel Verilerin Korunması Kanunu (KVKK) ilkelerine (veri minimizasyonu,
amaçla sınırlılık, psödonimizasyon, sıfır ham ses saklama) uygun tasarım.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from dataclasses import dataclass
from typing import Dict, List, Tuple


# Salt çalışma zamanında ortam değişkeninden okunur; demo için güvenli yerel anahtar
_DEFAULT_SALT = os.environ.get("SKET_KVKK_SALT", "sket-2204a-local-kvkk-salt-v1")


@dataclass
class SanitizationResult:
    sanitized_text: str
    redactions: List[Dict[str, str]]
    pii_detected: bool


# KVKK Madde 4 & 12: Öğrencinin yanlışlıkla paylaştığı kişisel verileri maskeleyen kurallar
_PII_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    # T.C. Kimlik Numarası (11 haneli, 0 ile başlamayan)
    ("TC_KIMLIK", re.compile(r"\b[1-9]\d{10}\b"), "[TC_MASKELENDİ]"),
    # Türkiye telefon numaraları (+90, 05xx, 5xx)
    (
        "TELEFON",
        re.compile(r"(?:\+?90\s*)?(?:0\s*)?5\d{2}[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}\b"),
        "[TELEFON_MASKELENDİ]",
    ),
    # E-posta adresleri
    (
        "EPOSTA",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[EPOSTA_MASKELENDİ]",
    ),
    # Açık ad-soyad beyanı ("benim adım Ahmet Yılmaz", "adım Ayşe", "ismim Mehmet Demir")
    (
        "AD_SOYAD",
        re.compile(
            r"(?i)\b(benim\s+adım|adım|ismim|ben)\s+([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,})?)\b"
        ),
        r"\1 [AD_MASKELENDİ]",
    ),
    # Okul numarası beyanı ("okul numaram 1234", "no: 452")
    (
        "OKUL_NO",
        re.compile(r"(?i)\b(okul\s+numaram|numaram|öğrenci\s+no|no\s*:?)\s*(\d{2,6})\b"),
        r"\1 [NO_MASKELENDİ]",
    ),
    # Sosyal medya kullanıcı adı (@kullanici)
    ("SOSYAL_MEDYA", re.compile(r"(?<!\w)@[A-Za-z0-9_.]{3,30}\b"), "[HESAP_MASKELENDİ]"),
]


def generate_anonymous_code(grade_level: str = "8", school_seed: str | None = None) -> str:
    """
    Öğrenciye kimlik bilgisinden tamamen bağımsız, kriptografik olarak rastgele
    bir anonim kod üretir (ör. OGR-8-7F3A9B).
    Gerçek eşleştirme yalnızca rehberlik servisinin çevrimdışı defterinde tutulur.
    """
    raw = f"{school_seed or secrets.token_hex(16)}:{secrets.token_hex(16)}"
    digest = hmac.new(
        _DEFAULT_SALT.encode("utf-8"),
        raw.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:6].upper()
    clean_grade = re.sub(r"[^0-9A-Za-z]", "", str(grade_level))[:3] or "8"
    return f"OGR-{clean_grade}-{digest}"


def pseudonymize_identifier(raw_identifier: str, grade_level: str = "8") -> str:
    """
    Deterministik tek-yönlü tuzlanmış HMAC-SHA256 psödonimizasyon.
    Ham kimlik bilgisi asla veritabanına yazılmaz; yalnızca tek yönlü özet kod kullanılır.
    """
    normalized = raw_identifier.strip().lower().encode("utf-8")
    digest = hmac.new(
        _DEFAULT_SALT.encode("utf-8"),
        normalized,
        hashlib.sha256,
    ).hexdigest()[:6].upper()
    clean_grade = re.sub(r"[^0-9A-Za-z]", "", str(grade_level))[:3] or "8"
    return f"OGR-{clean_grade}-{digest}"


def sanitize_pii(text: str) -> SanitizationResult:
    """
    Öğrenci metninde yanlışlıkla girilmiş olabilecek kişisel verileri (TCKN, telefon,
    e-posta, ad-soyad, okul numarası, sosyal medya hesabı) kayıt ve analiz öncesinde maskeler.
    """
    if not text:
        return SanitizationResult(sanitized_text="", redactions=[], pii_detected=False)

    sanitized = text
    redactions: List[Dict[str, str]] = []

    for label, pattern, replacement in _PII_PATTERNS:
        matches = list(pattern.finditer(sanitized))
        if matches:
            for m in matches:
                redactions.append({"type": label, "length": str(len(m.group(0)))})
            sanitized = pattern.sub(replacement, sanitized)

    return SanitizationResult(
        sanitized_text=sanitized,
        redactions=redactions,
        pii_detected=len(redactions) > 0,
    )


def build_kvkk_compliance_report() -> Dict[str, object]:
    """KVKK teknik ve idari tedbirler denetim özetini döndürür."""
    return {
        "law": "6698 Sayılı Kişisel Verilerin Korunması Kanunu (KVKK)",
        "principles": [
            {
                "id": "pseudonymization",
                "title": "Tek Yönlü Psödonimizasyon (Anonim Kodlama)",
                "status": "ACTIVE",
                "detail": "Öğrenci ad-soyad, TCKN veya okul numarası veritabanında tutulmaz; yalnızca HMAC-SHA256 tabanlı OGR-XX-XXXXXX kodu saklanır.",
            },
            {
                "id": "zero_audio_retention",
                "title": "Sıfır Ham Ses Depolama (Zero-Retention Audio)",
                "status": "ACTIVE",
                "detail": "Ses kayıtları yalnızca RAM'de geçici olarak işlenip akustik sayısal vektöre dönüştürülür; ham ses dosyası diske yazılmaz.",
            },
            {
                "id": "pii_redaction",
                "title": "Otomatik Kişisel Veri (PII) Maskeleme",
                "status": "ACTIVE",
                "detail": "Metin içindeki telefon, e-posta, TCKN, ad-soyad ve okul no ifadeleri NLP analizinden önce otomatik maskelenir.",
            },
            {
                "id": "non_diagnostic",
                "title": "Klinik Tanı Reddi & Karar Destek Sınırı",
                "status": "ACTIVE",
                "detail": "Sistem tıbbi/psikiyatrik teşhis koymaz; yalnızca okul rehber öğretmenine erken görüşme önceliklendirmesi sunar.",
            },
            {
                "id": "explicit_consent",
                "title": "Açık Rıza, Aydınlatma Metni ve Veli Onamı",
                "status": "ACTIVE",
                "detail": "Ortaokul (10–14 yaş) 18 yaş altı öğrenciler için veli bilgilendirilmiş onamı ve öğrenci açık rıza onayı olmadan veri girişi engellenir.",
            },
            {
                "id": "retention_limit",
                "title": "Sınırlı Saklama & Silme Hakkı (KVKK Md. 7)",
                "status": "ACTIVE",
                "detail": "Anonim metinler yalnızca özet psikometrik skorlara dönüştürülür; öğrenci talebiyle anonim koda ait tüm kayıtlar tek tıkla silinebilir.",
            },
        ],
    }
