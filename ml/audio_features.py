"""
Ses Akustik ve Prozodi Öznitelik Çıkarım Modülü (Zero-Retention In-Memory)
Ham ses kayıtlarını diske kaydetmeden yalnızca bellek (RAM) üzerinde analiz ederek
sınav kaygısı/stres ile ilişkili akustik biyobelirteçleri (F0/Pitch, Jitter/Shimmer
vekilleri, RMS enerji, konuşma/duraklama oranı, MFCC, spektral merkez) çıkarır.

Literatür temeli:
- Kappen et al. (2022), Scientific Reports (DOI: 10.1038/s41598-022-26375-9)
- Teferra et al. (2022), JMIR Mental Health (DOI: 10.2196/36828)
"""

from __future__ import annotations

import io
import math
import struct
import wave
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf


ACOUSTIC_FEATURE_NAMES: List[str] = [
    "duration_sec",
    "pitch_mean_hz",
    "pitch_std_hz",
    "pitch_range_hz",
    "pitch_jitter_proxy",
    "rms_mean",
    "rms_std",
    "shimmer_proxy",
    "pause_ratio",
    "speech_rate_proxy",
    "zcr_mean",
    "spectral_centroid_hz",
    "spectral_rolloff_hz",
    "spectral_bandwidth_hz",
    "hnr_proxy",
    "mfcc_1_mean",
    "mfcc_2_mean",
    "mfcc_3_mean",
    "mfcc_4_mean",
    "mfcc_5_mean",
    "mfcc_1_std",
    "mfcc_2_std",
    "mfcc_3_std",
]


def _load_audio_from_bytes(audio_bytes: bytes, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """WAV/FLAC/OGG baytlarını RAM üzerinden yükler; asla diske yazmaz."""
    buf = io.BytesIO(audio_bytes)
    try:
        y, sr = sf.read(buf, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return y.astype(np.float32), sr
    except Exception:
        # Yedek: standart PCM WAV okuyucu
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)
        if sr != target_sr and len(samples) > 0:
            samples = librosa.resample(samples, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return samples.astype(np.float32), sr


def extract_acoustic_features(audio_bytes: bytes, target_sr: int = 16000) -> Dict[str, float]:
    """
    Bellekteki ses baytlarından 23 boyutlu akustik öznitelik sözlüğü çıkarır.
    İşlem sonunda ham sinyal referansı temizlenir (KVKK Zero-Retention).
    """
    y, sr = _load_audio_from_bytes(audio_bytes, target_sr=target_sr)
    if len(y) < int(sr * 0.25):
        raise ValueError("Ses kaydı analiz için çok kısa (en az 0.25 saniye olmalı).")

    # DC offset ve normalizasyon
    y = y - np.mean(y)
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y_norm = y / peak
    else:
        y_norm = y

    duration_sec = float(len(y_norm) / sr)

    # 1. Enerji (RMS) ve duraklama oranı
    rms = librosa.feature.rms(y=y_norm, frame_length=1024, hop_length=256)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    silence_thresh = max(0.03, rms_mean * 0.35)
    pause_ratio = float(np.mean(rms < silence_thresh))

    # Shimmer vekili (ardışık çerçeve genlik dalgalanması)
    if len(rms) > 2 and rms_mean > 1e-6:
        shimmer_proxy = float(np.mean(np.abs(np.diff(rms))) / (rms_mean + 1e-6))
    else:
        shimmer_proxy = 0.0

    # 2. Konuşma temposu / hece başlangıç hızı vekili (onset rate)
    onset_env = librosa.onset.onset_strength(y=y_norm, sr=sr, hop_length=256)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=256)
    active_dur = max(0.3, duration_sec * (1.0 - min(0.85, pause_ratio)))
    speech_rate_proxy = float(len(onsets) / active_dur)

    # 3. Temel Frekans (F0 / Pitch) & Jitter vekili (YIN algoritması)
    try:
        f0 = librosa.yin(y_norm, fmin=75, fmax=420, sr=sr, frame_length=1024, hop_length=256)
        voiced_mask = (rms >= silence_thresh) & np.isfinite(f0) & (f0 > 78) & (f0 < 410)
        voiced_f0 = f0[voiced_mask]
    except Exception:
        voiced_f0 = np.array([], dtype=np.float32)

    if len(voiced_f0) >= 3:
        pitch_mean_hz = float(np.mean(voiced_f0))
        pitch_std_hz = float(np.std(voiced_f0))
        pitch_range_hz = float(np.percentile(voiced_f0, 90) - np.percentile(voiced_f0, 10))
        pitch_jitter_proxy = float(np.mean(np.abs(np.diff(voiced_f0))) / (pitch_mean_hz + 1e-6))
    else:
        pitch_mean_hz = 165.0
        pitch_std_hz = 18.0
        pitch_range_hz = 40.0
        pitch_jitter_proxy = 0.025

    # 4. Spektral öznitelikler & ZCR & HNR vekili
    zcr = librosa.feature.zero_crossing_rate(y=y_norm, frame_length=1024, hop_length=256)[0]
    centroid = librosa.feature.spectral_centroid(y=y_norm, sr=sr, hop_length=256)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y_norm, sr=sr, hop_length=256)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_norm, sr=sr, hop_length=256)[0]

    # Harmonik / gürültü ayrışımı ile HNR vekili
    y_harm, y_perc = librosa.effects.hpss(y_norm)
    harm_e = float(np.mean(y_harm ** 2)) + 1e-8
    perc_e = float(np.mean(y_perc ** 2)) + 1e-8
    hnr_proxy = float(10.0 * math.log10(harm_e / perc_e))

    # 5. MFCC (İlk 5 katsayı özetleri)
    mfccs = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=13, hop_length=256)

    features = {
        "duration_sec": round(duration_sec, 3),
        "pitch_mean_hz": round(pitch_mean_hz, 2),
        "pitch_std_hz": round(pitch_std_hz, 2),
        "pitch_range_hz": round(pitch_range_hz, 2),
        "pitch_jitter_proxy": round(pitch_jitter_proxy, 4),
        "rms_mean": round(rms_mean, 4),
        "rms_std": round(rms_std, 4),
        "shimmer_proxy": round(shimmer_proxy, 4),
        "pause_ratio": round(pause_ratio, 4),
        "speech_rate_proxy": round(speech_rate_proxy, 3),
        "zcr_mean": round(float(np.mean(zcr)), 4),
        "spectral_centroid_hz": round(float(np.mean(centroid)), 2),
        "spectral_rolloff_hz": round(float(np.mean(rolloff)), 2),
        "spectral_bandwidth_hz": round(float(np.mean(bandwidth)), 2),
        "hnr_proxy": round(hnr_proxy, 3),
        "mfcc_1_mean": round(float(np.mean(mfccs[0])), 3),
        "mfcc_2_mean": round(float(np.mean(mfccs[1])), 3),
        "mfcc_3_mean": round(float(np.mean(mfccs[2])), 3),
        "mfcc_4_mean": round(float(np.mean(mfccs[3])), 3),
        "mfcc_5_mean": round(float(np.mean(mfccs[4])), 3),
        "mfcc_1_std": round(float(np.std(mfccs[0])), 3),
        "mfcc_2_std": round(float(np.std(mfccs[1])), 3),
        "mfcc_3_std": round(float(np.std(mfccs[2])), 3),
    }

    # Ham ses dizilerini bellekten açıkça serbest bırak
    del y, y_norm, y_harm, y_perc
    return features


def synthesize_demo_wav(stress_level: int = 0, duration_sec: float = 4.0, seed: int = 42) -> bytes:
    """
    Test ve demo amaçlı sentetik insan konuşması benzeri (formant + hece zarfı + F0 modülasyonlu)
    WAV baytları üretir.
    stress_level: 0 (sakin/düşük), 1 (orta gerginlik), 2 (yüksek kaygı/titreme & tereddüt).
    """
    rng = np.random.default_rng(seed)
    sr = 16000
    n = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)

    if stress_level == 0:
        base_f0 = 155.0 + rng.normal(0, 8.0)
        f0_var = 10.0
        jitter_amp = 0.008
        syl_rate = 3.2
        pause_prob = 0.16
        shimmer = 0.05
        noise_lvl = 0.015
    elif stress_level == 1:
        base_f0 = 185.0 + rng.normal(0, 10.0)
        f0_var = 24.0
        jitter_amp = 0.025
        syl_rate = 4.5
        pause_prob = 0.30
        shimmer = 0.14
        noise_lvl = 0.032
    else:
        base_f0 = 225.0 + rng.normal(0, 12.0)
        f0_var = 45.0
        jitter_amp = 0.055
        syl_rate = 5.8
        pause_prob = 0.44
        shimmer = 0.28
        noise_lvl = 0.065

    # Yavaş prozodi eğrisi + mikro jitter
    inst_f0 = (
        base_f0
        + f0_var * np.sin(2 * np.pi * 1.1 * t)
        + (base_f0 * jitter_amp) * rng.standard_normal(n)
    )
    inst_f0 = np.clip(inst_f0, 85.0, 380.0)
    phase = 2 * np.pi * np.cumsum(inst_f0) / sr

    # Harmonik ses kaynağı (vokal trakt taklidi)
    signal = (
        0.55 * np.sin(phase)
        + 0.28 * np.sin(2 * phase)
        + 0.14 * np.sin(3 * phase)
        + 0.07 * np.sin(4 * phase)
    )

    # Hece zarfı + tereddüt duraklamaları
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * syl_rate * t))
    envelope = envelope * (1.0 + shimmer * np.sin(2 * np.pi * 13.0 * t))

    # Rastgele duraklama segmentleri
    seg_len = int(sr * 0.25)
    for start in range(0, n, seg_len):
        if rng.random() < pause_prob:
            envelope[start : start + seg_len] *= 0.03

    y = signal * envelope + noise_lvl * rng.standard_normal(n)
    peak = np.max(np.abs(y))
    if peak > 1e-6:
        y = 0.8 * y / peak

    pcm = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
    return buf.getvalue()


def interpret_acoustic_indicators(features: Dict[str, float]) -> List[Dict[str, str]]:
    """Rehber öğretmen için açıklanabilir akustik gösterge etiketleri üretir."""
    indicators: List[Dict[str, str]] = []

    if features.get("pitch_mean_hz", 160) > 205 or features.get("pitch_std_hz", 18) > 34:
        indicators.append(
            {
                "metric": "Temel Frekans (F0 / Pitch)",
                "level": "Yüksek",
                "explanation": f"Ses perdesi yüksek/değişken ({features.get('pitch_mean_hz')} Hz, σ={features.get('pitch_std_hz')} Hz) — vokal gerginlik göstergesi.",
            }
        )
    elif features.get("pitch_mean_hz", 160) > 178:
        indicators.append(
            {
                "metric": "Temel Frekans (F0 / Pitch)",
                "level": "Orta",
                "explanation": f"Ses perdesinde hafif yükselme ({features.get('pitch_mean_hz')} Hz).",
            }
        )
    else:
        indicators.append(
            {
                "metric": "Temel Frekans (F0 / Pitch)",
                "level": "Normal",
                "explanation": f"Ses perdesi dengeli aralıkta ({features.get('pitch_mean_hz')} Hz).",
            }
        )

    if features.get("pause_ratio", 0.2) > 0.36:
        indicators.append(
            {
                "metric": "Duraklama / Tereddüt Oranı",
                "level": "Yüksek",
                "explanation": f"Kayıtta %{round(features.get('pause_ratio', 0) * 100)} sessizlik/duraklama — bilişsel zorlanma veya tereddüt işareti.",
            }
        )
    elif features.get("pause_ratio", 0.2) > 0.25:
        indicators.append(
            {
                "metric": "Duraklama / Tereddüt Oranı",
                "level": "Orta",
                "explanation": f"Kayıtta %{round(features.get('pause_ratio', 0) * 100)} duraklama gözlemlendi.",
            }
        )
    else:
        indicators.append(
            {
                "metric": "Duraklama / Tereddüt Oranı",
                "level": "Normal",
                "explanation": f"Akıcı konuşma ritmi (duraklama %{round(features.get('pause_ratio', 0) * 100)}).",
            }
        )

    if features.get("pitch_jitter_proxy", 0.02) > 0.045 or features.get("shimmer_proxy", 0.1) > 0.22:
        indicators.append(
            {
                "metric": "Ses Titremesi (Jitter/Shimmer)",
                "level": "Yüksek",
                "explanation": "Mikro-frekans ve genlik dalgalanmaları yükselmiş (ses titremesi / somatik heyecan).",
            }
        )
    else:
        indicators.append(
            {
                "metric": "Ses Titremesi (Jitter/Shimmer)",
                "level": "Normal",
                "explanation": "Ses genliği ve frekans kararlılığı olağan düzeyde.",
            }
        )

    return indicators
