"""
Çok Modlu Sınav Kaygısı Analiz, Açıklanabilirlik (XAI) ve Boylamsal Risk Önceliklendirme Motoru.

Bileşenler:
1. Metin NLP Analizi: Kalibre TF-IDF + Lojistik Regresyon + Psikometrik Alt Boyut Puanlayıcı + Kriz Güvenlik Katmanı
2. Ses Akustik Analizi: 23 Boyutlu Prozodi/MFCC Öznitelik Vektörü + Random Forest / MLP Akustik Sınıflandırıcı
3. Çok Modlu Füzyon: Metin + Ses güven-ağırlıklı birleştirme (Late Fusion)
4. Açıklanabilir Yapay Zeka (XAI): Kelime/ifade bazlı risk katkısı çıkarımı
5. Boylamsal Triyaj (EWMA + Eğim): 14 günlük zaman serisinde yükselen trend & ani sıçrama ayrımı
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.audio_features import (
    ACOUSTIC_FEATURE_NAMES,
    extract_acoustic_features,
    interpret_acoustic_indicators,
)
from ml.dataset_builder import RISK_LABELS, build_multimodal_dataset, split_group_stratified
from ml.kvkk import sanitize_pii
from ml.ollama_engine import analyze_text_with_ollama, get_ollama_status

MODELS_DIR = Path(__file__).resolve().parent / "models"
BUNDLE_PATH = MODELS_DIR / "sket_multimodal_bundle.joblib"
COLAB_RESULTS_PATH = Path(__file__).resolve().parent / "colab_results.json"

# Klinik güvenlik katmanı — acil rehberlik / 112 yönlendirme gerektiren kritik ifadeler
CRISIS_PATTERNS = [
    r"\bintihar\b",
    r"\bkendime\s+zarar\b",
    r"\byaşamak\s+istemiyorum\b",
    r"\bölmek\s+istiyorum\b",
    r"\bhayatıma\s+son\b",
    r"\bher\s+şeyi\s+bitirmek\s+istiyorum\b",
]

# Psikometrik 4 alt boyut sözlükleri (Westside + Spielberger TAI + CTAS uyarlaması)
SUBDIMENSION_LEXICON: Dict[str, List[Tuple[str, float]]] = {
    "bilissel_kuruntu": [
        ("başarısız", 0.9), ("unutuyorum", 0.85), ("boşaldı", 0.9), ("donup", 0.85),
        ("yetişmeyecek", 0.75), ("yetiştiremezsem", 0.75), ("kafam", 0.45), ("zihnim", 0.55),
        ("mahvolacak", 0.95), ("karışıyor", 0.75), ("ikilem", 0.6), ("odaklanamıyorum", 0.8),
        ("yanlış", 0.45), ("korku", 0.75), ("panik", 0.85), ("felç", 0.95), ("yetersiz", 0.85),
    ],
    "somatik_belirti": [
        ("çarpıyor", 0.9), ("çarpıntı", 0.9), ("kalbim", 0.7), ("nefes", 0.75),
        ("titri", 0.85), ("titreme", 0.85), ("uyuyamıyorum", 0.85), ("uykusuz", 0.8),
        ("midem", 0.75), ("terli", 0.7), ("terleme", 0.75), ("başım", 0.55), ("dönüyor", 0.7),
        ("göğsümde", 0.85), ("boğazım", 0.8), ("kabus", 0.85), ("yemek yiyemiyorum", 0.85),
    ],
    "kacinma_tukenmislik": [
        ("tükendim", 0.95), ("çaresiz", 0.9), ("ağlama", 0.85), ("ağlamaya", 0.85),
        ("kaçmak", 0.85), ("koptum", 0.85), ("ertele", 0.65), ("bırak", 0.65),
        ("umudum", 0.8), ("çöküntü", 0.95), ("dayanacak", 0.85), ("yıprandım", 0.85),
        ("motivasyon", 0.55), ("girmek istemiyorum", 0.9), ("bitiremedim", 0.7),
    ],
    "sosyal_aile_baskisi": [
        ("aile", 0.65), ("ailem", 0.7), ("annem", 0.7), ("babam", 0.7),
        ("kıyas", 0.85), ("komşu", 0.8), ("beklenti", 0.75), ("hayal kırıklığı", 0.9),
        ("yüzüne bakamayacağım", 0.95), ("baskı", 0.85), ("arkadaş", 0.45), ("öğretmen", 0.45),
    ],
}

POSITIVE_PROTECTIVE_TERMS = [
    "rahat", "dengeli", "güven", "planlı", "kontrol bende", "hazır", "verimli",
    "motive", "yolunda", "gurur", "kaygılı değilim", "panik yapmıyorum", "sakin",
]

SUBDIMENSION_LABELS_TR = {
    "bilissel_kuruntu": "Bilişsel Kuruntu",
    "somatik_belirti": "Duyuşsal / Somatik",
    "kacinma_tukenmislik": "Kaçınma ve Tükenmişlik",
    "sosyal_aile_baskisi": "Sosyal / Aile Baskısı",
}


class MultimodalAnxietyAnalyzer:
    """Yerel üretim (fast CPU inference) + Colab doğrulama metrikleriyle senkronize analiz motoru."""

    def __init__(self, auto_train: bool = True):
        self.text_pipeline: Optional[Pipeline] = None
        self.acoustic_pipeline: Optional[Pipeline] = None
        self.fusion_weights: Dict[str, float] = {"text": 0.70, "audio": 0.30}
        self.local_metrics: Dict[str, object] = {}

        if BUNDLE_PATH.exists():
            self._load_bundle()
        elif auto_train:
            self.train_and_save()

    def _load_bundle(self) -> None:
        bundle = joblib.load(BUNDLE_PATH)
        self.text_pipeline = bundle["text_pipeline"]
        self.acoustic_pipeline = bundle["acoustic_pipeline"]
        self.fusion_weights = bundle.get("fusion_weights", {"text": 0.70, "audio": 0.30})
        self.local_metrics = bundle.get("local_metrics", {})

    def train_and_save(self, seed: int = 2204) -> Dict[str, object]:
        """Sızıntısız grup-bölünmüş veri setiyle yerel hızlı metin + ses modellerini eğitir ve kaydeder."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        df = build_multimodal_dataset(n_samples=1800, seed=seed)
        train_df, val_df, test_df = split_group_stratified(df)

        # 1. Metin NLP Pipeline (TF-IDF + Calibrated L2 Logistic Regression)
        self.text_pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=8000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=2.5,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        self.text_pipeline.fit(train_df["text"], train_df["label"])

        # 2. Akustik Ses Pipeline (StandardScaler + RandomForest)
        self.acoustic_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=12,
                        min_samples_leaf=3,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        X_tr_a = train_df[ACOUSTIC_FEATURE_NAMES].values
        X_va_a = val_df[ACOUSTIC_FEATURE_NAMES].values
        X_te_a = test_df[ACOUSTIC_FEATURE_NAMES].values
        self.acoustic_pipeline.fit(X_tr_a, train_df["label"])

        # 3. Validation üzerinde optimal füzyon ağırlığını belirle
        p_va_text = self.text_pipeline.predict_proba(val_df["text"])
        p_va_audio = self.acoustic_pipeline.predict_proba(X_va_a)
        best_w = 0.70
        best_f1 = -1.0
        for w in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            p_f = w * p_va_text + (1.0 - w) * p_va_audio
            f1 = f1_score(val_df["label"], np.argmax(p_f, axis=1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_w = w
        self.fusion_weights = {"text": best_w, "audio": round(1.0 - best_w, 2)}

        # 4. Bağımsız Test değerlendirmesi
        y_te = test_df["label"].values
        p_te_text = self.text_pipeline.predict_proba(test_df["text"])
        p_te_audio = self.acoustic_pipeline.predict_proba(X_te_a)
        p_te_fused = best_w * p_te_text + (1.0 - best_w) * p_te_audio

        def eval_probs(probs: np.ndarray) -> Dict[str, float]:
            preds = np.argmax(probs, axis=1)
            return {
                "accuracy": round(float(accuracy_score(y_te, preds)), 4),
                "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
                "roc_auc": round(float(roc_auc_score(y_te, probs, multi_class="ovr")), 4),
            }

        self.local_metrics = {
            "text_only_tfidf_lr": eval_probs(p_te_text),
            "audio_only_rf": eval_probs(p_te_audio),
            "multimodal_fusion_local": eval_probs(p_te_fused),
            "fusion_weights": self.fusion_weights,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
        }

        joblib.dump(
            {
                "text_pipeline": self.text_pipeline,
                "acoustic_pipeline": self.acoustic_pipeline,
                "fusion_weights": self.fusion_weights,
                "local_metrics": self.local_metrics,
            },
            BUNDLE_PATH,
        )
        return self.local_metrics

    @staticmethod
    def _probs_to_score(probs: np.ndarray) -> float:
        """3 sınıf olasılığını (P_düşük, P_orta, P_yüksek) 0-100 arası sürekli kaygı skoruna çevirir."""
        # Beklenen değer haritalaması: Düşük=16, Orta=52, Yüksek=92
        score = float(probs[0] * 16.0 + probs[1] * 52.0 + probs[2] * 92.0)
        return round(float(np.clip(score, 2.0, 99.0)), 1)

    @staticmethod
    def _detect_crisis(text: str) -> bool:
        t = text.lower()
        return any(re.search(pat, t) for pat in CRISIS_PATTERNS)

    def _score_subdimensions(self, text: str, base_score: float) -> Dict[str, float]:
        t = text.lower()
        protective_hits = sum(1 for term in POSITIVE_PROTECTIVE_TERMS if term in t)
        base_norm = (base_score / 100.0) * 0.65
        out: Dict[str, float] = {}
        for dim, kw_weights in SUBDIMENSION_LEXICON.items():
            kw_sum = sum(w for kw, w in kw_weights if kw in t)
            raw = base_norm + min(0.55, kw_sum * 0.28) - min(0.25, protective_hits * 0.08)
            out[dim] = round(float(np.clip(raw * 100.0, 5.0, 98.0)), 1)
        return out

    def _explain_text(self, text: str, probs: np.ndarray) -> List[Dict[str, object]]:
        """
        Açıklanabilir Yapay Zeka (XAI): TF-IDF + Lojistik Regresyon katsayılarından
        metindeki her kelime/ikili grubun yüksek/düşük risk kararına katkısını çıkarır.
        """
        assert self.text_pipeline is not None
        vec: TfidfVectorizer = self.text_pipeline.named_steps["tfidf"]
        clf: LogisticRegression = self.text_pipeline.named_steps["clf"]

        x_vec = vec.transform([text])
        feature_names = vec.get_feature_names_out()
        # Risk yönü katsayısı = (Yüksek sınıf katsayısı - Düşük sınıf katsayısı)
        risk_weights = clf.coef_[2] - clf.coef_[0]

        cx = x_vec.tocoo()
        contributions: List[Tuple[str, float]] = []
        for idx, val in zip(cx.col, cx.data):
            term = str(feature_names[idx])
            contrib = float(val * risk_weights[idx])
            contributions.append((term, contrib))

        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        top = contributions[:8]
        return [
            {
                "term": term,
                "impact": round(val, 3),
                "direction": "risk_artirici" if val > 0 else "koruyucu",
            }
            for term, val in top
        ]

    @staticmethod
    def _build_student_feedback(risk_level: int, crisis_flag: bool, subdims: Dict[str, float]) -> Dict[str, object]:
        """Öğrenciye klinik teşhis içermeyen, yargısız, destekleyici geri bildirim üretir."""
        if crisis_flag:
            return {
                "tone": "acil_destek",
                "headline": "Şu an çok ağır bir yük taşıyor gibisin — yalnız değilsin.",
                "message": "Yazdıklarında çok zorlayıcı ifadeler fark ettik. Lütfen bugün okul rehber öğretmeninle, güvendiğin bir yetişkinle veya acil durumda 112 / ALO 183 ile hemen iletişime geç.",
                "tip": "Derin ve yavaş nefes al; şu an yanında olabilecek güvendiğin bir kişiye ulaşman en doğru adım.",
            }
        if risk_level == 2:
            top_dim = max(subdims.items(), key=lambda x: x[1])[0]
            return {
                "tone": "oncelikli_destek",
                "headline": "Son günlerde sınav yükün oldukça artmış görünüyor.",
                "message": f"Paylaşımında özellikle '{SUBDIMENSION_LABELS_TR[top_dim]}' alanında yoğun bir zorlanma fark edildi. Bu bir tanı değildir; ancak okul rehber öğretmeninle kısa bir destek görüşmesi yapman seni rahatlatabilir.",
                "tip": "4-7-8 Nefes Tekniği: 4 sn burnundan nefes al, 7 sn tut, 8 sn yavaşça ver (3 tekrar).",
            }
        if risk_level == 1:
            return {
                "tone": "destekleyici_takip",
                "headline": "Hafif-orta düzeyde sınav gerginliği yaşıyorsun — bu çok anlaşılır.",
                "message": "Çalışma temposunu küçük parçalara bölmek ve kısa molalar eklemek zihnini toparlamana yardımcı olabilir. Dilersen rehberlik servisinden çalışma planı desteği isteyebilirsin.",
                "tip": "25 dk odaklanma + 5 dk ekransız mola (Pomodoro) tekniğini bugün dene.",
            }
        return {
            "tone": "olumlu",
            "headline": "Ruh halin ve sınav yaklaşımın dengeli görünüyor!",
            "message": "Düzenli çalışma ve kendine güvenme alışkanlığını koruman harika. Günlük kısa paylaşımlarına devam edebilirsin.",
            "tip": "Uyku düzenini ve kısa yürüyüş molalarını koruyarak bu dengeyi sürdür.",
        }

    def analyze(
        self,
        text: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        use_ollama: bool = False,
    ) -> Dict[str, object]:
        """
        Metin, ses veya her ikisini (çok modlu) KVKK uyumlu biçimde analiz eder.
        - Metin varsa önce PII maskelenir.
        - use_ollama=True ve yerel Ollama servisi açıksa (%100 çevrimdışı) hibrit bağlamsal analiz uygulanır.
        - Ses varsa yalnızca RAM'de akustik öznitelikler çıkarılır, ham ses saklanmaz.
        """
        if not text and not audio_bytes:
            raise ValueError("Analiz için en az bir metin veya ses kaydı sağlanmalıdır.")

        assert self.text_pipeline is not None and self.acoustic_pipeline is not None

        sanitized_text = ""
        pii_redactions: List[Dict[str, str]] = []
        pii_detected = False
        crisis_flag = False
        text_probs: Optional[np.ndarray] = None
        text_score: Optional[float] = None
        xai_terms: List[Dict[str, object]] = []
        ollama_res: Optional[Dict[str, object]] = None

        if text and text.strip():
            san = sanitize_pii(text.strip())
            sanitized_text = san.sanitized_text
            pii_redactions = san.redactions
            pii_detected = san.pii_detected
            crisis_flag = self._detect_crisis(sanitized_text)

            text_probs = self.text_pipeline.predict_proba([sanitized_text])[0]
            text_score = self._probs_to_score(text_probs)
            xai_terms = self._explain_text(sanitized_text, text_probs)

            if use_ollama:
                ollama_res = analyze_text_with_ollama(sanitized_text)
                if ollama_res is not None:
                    # Yerel Ollama bağlamsal çıktısını olasılık vektörüne yumuşak eşle ve yerel ML ile hibrit birleştir
                    ol_lvl = int(ollama_res["risk_level"])
                    ol_probs = np.array([0.08, 0.08, 0.08], dtype=np.float64)
                    ol_probs[ol_lvl] = 0.84
                    text_probs = 0.55 * ol_probs + 0.45 * text_probs
                    text_probs = text_probs / np.sum(text_probs)
                    text_score = round(0.55 * float(ollama_res["anxiety_score"]) + 0.45 * float(text_score), 1)

        audio_features: Optional[Dict[str, float]] = None
        audio_indicators: List[Dict[str, str]] = []
        audio_probs: Optional[np.ndarray] = None
        audio_score: Optional[float] = None

        if audio_bytes:
            audio_features = extract_acoustic_features(audio_bytes)
            vec_a = np.array([[audio_features[col] for col in ACOUSTIC_FEATURE_NAMES]], dtype=np.float32)
            audio_probs = self.acoustic_pipeline.predict_proba(vec_a)[0]
            audio_score = self._probs_to_score(audio_probs)
            audio_indicators = interpret_acoustic_indicators(audio_features)

        # Çok modlu füzyon
        if text_probs is not None and audio_probs is not None:
            modality = "multimodal"
            wt = self.fusion_weights["text"]
            wa = self.fusion_weights["audio"]
            final_probs = wt * text_probs + wa * audio_probs
        elif text_probs is not None:
            modality = "text_only"
            final_probs = text_probs
        else:
            modality = "audio_only"
            assert audio_probs is not None
            final_probs = audio_probs

        risk_level = int(np.argmax(final_probs))
        anxiety_score = self._probs_to_score(final_probs)
        if ollama_res is not None and audio_probs is None:
            anxiety_score = round(0.55 * float(ollama_res["anxiety_score"]) + 0.45 * anxiety_score, 1)
        elif ollama_res is not None and audio_score is not None:
            anxiety_score = round(0.60 * float(text_score or anxiety_score) + 0.40 * float(audio_score), 1)
        confidence = round(float(np.max(final_probs)), 3)

        if crisis_flag:
            risk_level = 2
            anxiety_score = max(anxiety_score, 96.0)

        subdims = self._score_subdimensions(sanitized_text, anxiety_score)
        if ollama_res is not None and isinstance(ollama_res.get("subdimensions"), dict):
            ol_sub = ollama_res["subdimensions"]
            for k in subdims:
                if k in ol_sub:
                    subdims[k] = round(0.55 * float(ol_sub[k]) + 0.45 * float(subdims[k]), 1)

        if audio_features and not sanitized_text:
            subdims["somatik_belirti"] = round(min(98.0, anxiety_score * 1.05), 1)

        feedback = self._build_student_feedback(risk_level, crisis_flag, subdims)
        counselor_hint = ""
        ai_engine = "Yerel ML (TF-IDF + Librosa)"
        if ollama_res is not None:
            ai_engine = f"Yerel Ollama ({ollama_res['model']}) + Yerel ML"
            counselor_hint = str(ollama_res.get("counselor_hint") or "")
            if not crisis_flag:
                if ollama_res.get("student_headline"):
                    feedback["headline"] = ollama_res["student_headline"]
                if ollama_res.get("student_message"):
                    feedback["message"] = ollama_res["student_message"]
                if ollama_res.get("student_tip"):
                    feedback["tip"] = ollama_res["student_tip"]

        return {
            "modality": modality,
            "ai_engine": ai_engine,
            "ollama_used": ollama_res is not None,
            "counselor_hint": counselor_hint,
            "risk_level": risk_level,
            "risk_label": RISK_LABELS[risk_level],
            "anxiety_score": anxiety_score,
            "confidence": confidence,
            "probabilities": {
                "dusuk": round(float(final_probs[0]), 4),
                "orta": round(float(final_probs[1]), 4),
                "yuksek": round(float(final_probs[2]), 4),
            },
            "text_score": text_score,
            "audio_score": audio_score,
            "subdimensions": subdims,
            "crisis_flag": crisis_flag,
            "sanitized_text": sanitized_text,
            "pii_detected": pii_detected,
            "pii_redactions": pii_redactions,
            "raw_audio_stored": False,
            "xai_terms": xai_terms,
            "acoustic_features": audio_features,
            "acoustic_indicators": audio_indicators,
            "student_feedback": feedback,
            "disclaimer": "Bu sonuç tıbbi/klinik bir tanı değildir; yalnızca okul rehberlik servisine erken destek önceliklendirmesi sağlayan karar destek çıktısıdır.",
        }


def compute_longitudinal_priority(scores: List[float], crisis_flags: Optional[List[bool]] = None, alpha: float = 0.35) -> Dict[str, object]:
    """
    Boylamsal (Zaman Serisi) Risk Önceliklendirme Algoritması (EWMA + Trend Eğimi):
    - Tek günlük ani sınav gerginliği ile süreğen yükselen kaygıyı ayırt eder.
    - Öncelik Skoru = 0.65 * EWMA + 0.25 * Son_Skor + max(0, 1.8 * 7_Gunluk_Egim)
    """
    if not scores:
        return {
            "ewma_score": 0.0,
            "trend_slope": 0.0,
            "trend_label": "Veri Yok",
            "priority_score": 0.0,
            "priority_tier": "Düşük",
            "persistent_high_days": 0,
            "spike_only": False,
        }

    ewma = float(scores[0])
    for s in scores[1:]:
        ewma = alpha * float(s) + (1.0 - alpha) * ewma

    recent = scores[-7:]
    if len(recent) >= 2:
        x = np.arange(len(recent), dtype=np.float64)
        slope = float(np.polyfit(x, np.array(recent, dtype=np.float64), 1)[0])
    else:
        slope = 0.0

    persistent_high_days = sum(1 for s in scores[-5:] if s >= 68.0)
    has_crisis = any(crisis_flags[-3:]) if crisis_flags else False

    # Tek günlük geçici sıçrama kontrolü (önceki günler düşük, sadece bugün ani yüksek)
    spike_only = False
    if len(scores) >= 3 and scores[-1] >= 70.0 and float(np.mean(scores[:-1][-4:])) < 40.0 and not has_crisis:
        spike_only = True

    priority_score = 0.65 * ewma + 0.25 * float(scores[-1]) + max(0.0, slope * 2.2)
    if persistent_high_days >= 3:
        priority_score += 8.0
    if spike_only:
        priority_score -= 10.0
    if has_crisis:
        priority_score = 100.0

    priority_score = round(float(np.clip(priority_score, 0.0, 100.0)), 1)

    if slope >= 2.2:
        trend_label = "Hızla Yükseliyor"
    elif slope >= 0.8:
        trend_label = "Artış Eğiliminde"
    elif slope <= -1.2:
        trend_label = "Azalma Eğiliminde"
    else:
        trend_label = "Durağan"

    if has_crisis:
        tier = "ACİL"
    elif priority_score >= 72.0:
        tier = "Yüksek Öncelik"
    elif priority_score >= 48.0:
        tier = "Takip"
    else:
        tier = "Normal"

    return {
        "ewma_score": round(ewma, 1),
        "trend_slope": round(slope, 2),
        "trend_label": trend_label,
        "priority_score": priority_score,
        "priority_tier": tier,
        "persistent_high_days": persistent_high_days,
        "spike_only": spike_only,
        "has_crisis": has_crisis,
    }


def load_colab_results() -> Optional[Dict[str, object]]:
    if COLAB_RESULTS_PATH.exists():
        try:
            return json.loads(COLAB_RESULTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None
