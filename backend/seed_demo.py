"""
Gerçekçi Kalabalık Lise Demo Kohortu Oluşturucu (36 Anonim Öğrenci, 8-10 Günlük Boylamsal Kayıt).
TÜBİTAK 2204-A jüri sunumunda rehber öğretmen risk önceliklendirme kuyruğunu,
EWMA trend tespitini ve tek günlük geçici sıçrama (false positive) ayrımını canlı gösterir.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random

from backend.database import DB_PATH, add_counselor_action, clear_all_data, init_db, save_entry
from ml.analyzer import MultimodalAnxietyAnalyzer
from ml.audio_features import synthesize_demo_wav
from ml.kvkk import pseudonymize_identifier

ESCALATING_SERIES = [
    "Bu hafta çalışma programıma sadık kalabildim, kendimi dengeli hissediyorum.",
    "TYT deneme sınavı yaklaşıyor, hafif bir gerginlik başladı ama idare ediyorum.",
    "Son denemede netlerim düştü, kafamda ya yetiştiremezsem düşüncesi dönüyor.",
    "Gece yatarken konuları düşünmekten uyuyamıyorum, ailemin beklentisi beni geriyor.",
    "Deneme sınavında kalbim çok hızlı attı, bildiğim sorularda bile zihnim bulandı.",
    "Artık sınav kelimesini duyunca nefesim daralıyor, ellerim titriyor ve uyuyamıyorum.",
    "Tamamen tükendim ve çaresiz hissediyorum, masaya oturunca ağlama krizine giriyorum.",
]

HIGH_PERSISTENT_SERIES = [
    "Sınav yaklaştıkça göğsümde şiddetli bir sıkışma ve uyku bozukluğu yaşıyorum.",
    "Deneme sınavında kağıda bakınca zihnim tamamen boşaldı, panik atak gibi oldum.",
    "Ailemin yüzüne bakamayacağım korkusuyla geceleri terleyerek uyanıyorum.",
    "Ne kadar çalışsam da kesin başarısız olacağım, ellerim titrediği için kalem tutamıyorum.",
    "Artık denemelere girmek istemiyorum, okuldan kaçmak geliyor içimden, çok çaresizim.",
    "Günlerdir yemek yiyemiyorum, boğazım düğümleniyor ve kendimi tamamen yetersiz görüyorum.",
]

SPIKE_ONLY_SERIES = [
    "Bugün kütüphanede verimli çalıştım, planlı ilerlemek bana iyi geliyor, genel olarak ruh halim gayet dengeli.",
    "Biyoloji notlarımı özetledim, uyku düzenim iyi, sakin ve kontrollü hissediyorum, aşırı stres yok.",
    "Matematik testlerinde hızım artıyor, sınav stresini dengeli yönetiyorum, kendime güveniyorum.",
    "Ailem destek oluyor, genel olarak ruh halim gayet iyi ve bu sürece hazır hissediyorum.",
    "Bugün denemede kağıda baktığımda zihnim tamamen boşaldı, kalbim göğsümden çıkacak gibi çarpıyor, nefesim daralıyor, ellerim titriyor ve ağlama krizine girdim, tamamen tükendim.",
]

MODERATE_SERIES = [
    "Son iki haftadır deneme netlerim yerinde sayıyor, odaklanmakta zorlanıyorum.",
    "Arkadaşlarımın netlerini duyunca kendimi geride kalmış hissediyorum.",
    "Sınav sabahları midemde hafif bir kasılma oluyor, biraz huzursuzum.",
    "Çalışıyorum ama konular tam oturmuyor gibi, ailemi hayal kırıklığına uğratmak istemiyorum.",
    "Ara sıra kalbim hızlı atıyor, derin nefes alınca yatışıyor ama stresim arttı.",
    "Haftaya deneme var, şimdiden gerildim ve geceleri hemen uyuyamıyorum.",
]

LOW_SERIES = [
    "Bugün TYT matematik denemesi çözdüm, yanlışlarımı analiz edip eksiklerimi gördüm.",
    "Bu hafta çalışma programıma sadık kaldım, kendimi bu sürece hazır hissediyorum.",
    "Yarınki yazılıya düzenli tekrar yaptım, kaygılı değilim sadece biraz yorgunum.",
    "Deneme öncesi hafif heyecan vardı ama bu heyecan beni motive etti, kontrol bende.",
    "Sınavın hayatımın sonu olmadığını biliyorum, uyku düzenim ve moralim gayet iyi.",
    "Konuları bitirdikçe içim rahatlıyor, akşam yürüyüş yapıp dinleneceğim.",
]


def seed_demo_school(analyzer: MultimodalAnxietyAnalyzer, db_path: Path = DB_PATH, reset: bool = False) -> int:
    init_db(db_path)
    if reset:
        clear_all_data(db_path)

    rng = random.Random(2204)
    now = datetime.now(timezone.utc)

    # 30 gerçekçi anonim öğrenci kohortu:
    # 4 hızla yükselen (erken tespit hedefleri!), 3 süreğen yüksek risk, 2 tek-günlük sıçrama (false positive testi),
    # 9 orta risk, 12 düşük risk
    profiles = (
        [("escalating", g) for g in ["12", "12", "11", "12"]]
        + [("high", g) for g in ["12", "12", "11"]]
        + [("spike_only", g) for g in ["11", "10"]]
        + [("moderate", g) for g in ["12", "12", "11", "11", "11", "10", "10", "9", "12"]]
        + [("low", g) for g in ["12", "12", "11", "11", "10", "10", "10", "9", "9", "9", "11", "12"]]
    )

    total_entries = 0
    for idx, (ptype, grade) in enumerate(profiles, start=1):
        anon_id = pseudonymize_identifier(f"demo-lise-ogrenci-{idx:03d}", grade_level=grade)

        if ptype == "escalating":
            texts = ESCALATING_SERIES
            audio_levels = [0, 0, 1, 1, 2, 2, 2]
        elif ptype == "high":
            texts = HIGH_PERSISTENT_SERIES
            audio_levels = [2, 2, 2, 2, 2, 2]
        elif ptype == "spike_only":
            texts = SPIKE_ONLY_SERIES
            audio_levels = [0, 0, 0, 0, 2]
        elif ptype == "moderate":
            texts = MODERATE_SERIES[:5]
            audio_levels = [1, 1, 1, 1, 1]
        else:
            texts = LOW_SERIES[:5]
            audio_levels = [0, 0, 0, 0, 0]

        n_days = len(texts)
        for day_i, text in enumerate(texts):
            ts = (now - timedelta(days=(n_days - 1 - day_i), hours=rng.randint(1, 5))).isoformat()
            # Son 2 kayıttan birinde çok modlu (ses + metin) kayıt ekle
            use_audio = day_i == n_days - 1 and idx % 2 == 1
            audio_bytes = None
            if use_audio:
                audio_bytes = synthesize_demo_wav(
                    stress_level=audio_levels[day_i],
                    duration_sec=2.2,
                    seed=2204 + idx * 17 + day_i,
                )

            analysis = analyzer.analyze(text=text, audio_bytes=audio_bytes)
            save_entry(
                anon_id=anon_id,
                grade_level=grade,
                analysis=analysis,
                created_at=ts,
                db_path=db_path,
            )
            total_entries += 1

        if ptype == "high" and idx == 5:
            add_counselor_action(
                anon_id=anon_id,
                action_type="Görüşme Planlandı",
                note="Anonim kod rehberlik defterinden doğrulandı; Salı 3. ders bireysel destek görüşmesi planlandı.",
                new_status="Görüşme Planlandı",
                db_path=db_path,
            )

    return total_entries
