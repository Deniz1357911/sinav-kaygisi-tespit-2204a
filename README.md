# RehberNabız (SKET-AI) — Lise Öğrencilerinde Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi

[![TÜBİTAK 2204-A](https://img.shields.io/badge/TÜBİTAK-2204--A%20Yazılım-185c52?style=for-the-badge)](tubitak_2204a/TUBITAK_2204A_Proje_Raporu.md)
[![KVKK 6698](https://img.shields.io/badge/KVKK%206698-Zero--Retention%20%26%20No--PII-256c4b?style=for-the-badge)](tubitak_2204a/Veli_Onam_ve_KVKK_Aydinlatma_Metni.md)
[![BERTurk + Ses](https://img.shields.io/badge/BERTurk%20%2B%20Ses-Macro--F1%20%2597.50-265985?style=for-the-badge)](notebooks/sinav_kaygisi_colab_egitim.ipynb)
[![Pytest](https://img.shields.io/badge/Pytest-7%2F7%20Geçti-185c52?style=for-the-badge)](tests/test_system.py)

> **Hızlı İndirme (GitHub Releases):**
> - **Tek Tıkla Otomatik Kurulum (Windows 10/11):** [Releases sayfasından `RehberNabiz_Setup.exe`](../../releases/latest) dosyasını indirip çalıştırın — Python 3.12 ortamını, tüm yapay zeka/ses kütüphanelerini otomatik indirip kurar ve uygulamayı tarayıcınızda başlatır.
> - **Kapsamlı Sistem Mimarisi & Kullanım Kılavuzu (PDF):** [`RehberNabiz_Sistem_Mimari_ve_Kullanim_Kilavuzu.pdf`](docs/RehberNabiz_Sistem_Mimari_ve_Kullanim_Kilavuzu.pdf) *(aynı zamanda GitHub Release varlığı olarak ayrı eklenmiştir)*.

---

## Problem ve Çözüm Özeti

Kalabalık liselerde rehber öğretmen başına düşen öğrenci sayısının yüksek olması (çoğu okulda 400–700+ öğrenci), özellikle YKS (TYT/AYT) sürecindeki 11. ve 12. sınıf öğrencilerinde yüksek sınav kaygısının akademik düşüş veya tükenmişlik gelişmeden önce erken fark edilmesini güçleştirmektedir. Geleneksel ölçekler (Westside, Spielberger) tek seferliktir ve sosyal beğenirlik yanlılığına açıktır.

**RehberNabız (SKET-AI)**, öğrencilerin gönüllü paylaştığı anonim günlük metinleri ve 10–20 saniyelik kısa ses kayıtlarını **çok modlu doğal dil işleme (NLP) + ses akustik analizi** ile değerlendirerek rehber öğretmenlere **6698 Sayılı KVKK uyumlu** bir risk önceliklendirme (triyaj) karar desteği sunar.

> **Klinik ve Etik Sınır:** Sistem **kesinlikle tıbbi veya psikiyatrik tanı koymaz**; yalnızca okul rehberlik servisinin sınırlı görüşme kapasitesini en yüksek ve süreğen risk altındaki öğrencilere erken dönemde yönlendirmesine yardımcı olur.

---

## Sistem Mimarisi ve 6698 Sayılı KVKK Mahremiyet Tasarımı

![KVKK Uyumlu Sistem Mimarisi](ml/figures/fig5_kvkk_architecture.png)

- **Çift Anahtarlı Psödonimizasyon (KVKK Md. 4):** Veritabanında ad, soyad, T.C. kimlik veya okul numarası sütunu bulunmaz (`identity_columns = []`). Öğrenciye yalnızca tek yönlü tuzlanmış `HMAC-SHA256` anonim kodu (`OGR-12-7F3A9B`) atanır; gerçek eşleştirme anahtarı yalnızca okul rehberlik servisinin çevrimdışı kasa defterinde tutulur.
- **Sıfır Ham Ses Depolama (Zero-Retention Audio):** Ham ses dosyaları diske asla yazılmaz (`CHECK (raw_audio_stored = 0)` SQLite kısıtı). Ses yalnızca RAM üzerinde (`io.BytesIO` + `librosa`) 23 akustik biyobelirtece (F0/Pitch, Jitter, Shimmer, Duraklama Oranı, RMS, HNR, MFCC) dönüştürülüp bellekten silinir.
- **6 Katmanlı Otomatik PII Maskeleme:** Öğrenci metninde yanlışlıkla TCKN, cep telefonu, e-posta, ad-soyad, okul no veya sosyal medya hesabı yazarsa NLP ve kayıt öncesinde otomatik maskelenir (`[TC_MASKELENDİ]`, `[TELEFON_MASKELENDİ]` vb.).
- **KVKK Madde 7 (Kalıcı Silme Hakkı):** `DELETE /api/kvkk/student/{anon_id}` uç noktası ve rehberlik panelindeki tek tıkla silme butonuyla anonim koda ait tüm kayıtlar kalıcı olarak silinir.
- **Kriz Güvenlik Katmanı:** Kendine zarar verme veya ağır kriz ifadelerinde anında `ACİL` uyarısı ve 112 / ALO 183 yönlendirmesi tetiklenir.

---

## Google Colab NVIDIA L4 GPU Bilimsel Deney Bulguları

Tüm deneyler **1.800 örneklik sıfır şablon sızıntılı** (Eğitim `1.200`, Doğrulama `240`, Test `360` cümle havuzları %100 ayrık + Türkçe olumsuzlama zor negatifleri + bastırılmış metin/stresli ses vakaları) veri seti üzerinde Google Colab **NVIDIA L4 GPU (23.66 GB VRAM)** ile yürütülmüştür.

### 1. Çok Modlu Ablasyon Tablosu (Ayrık Test Seti, n=360)

| Model / Modalite | Doğruluk (Accuracy) | Macro-F1 | Weighted-F1 | Macro ROC-AUC | Yüksek Risk Recall | Yüksek Risk Precision |
|---|---:|---:|---:|---:|---:|---:|
| Sadece Ses (23 Akustik Öznitelik — HistGB) | %88.06 | %88.10 | %88.10 | 0.9504 | %90.00 | %89.26 |
| Sadece Metin (TF-IDF + Lojistik Regresyon) | %74.44 | %72.90 | %72.90 | 0.9304 | %100.00 | %74.07 |
| Çok Modlu Füzyon (TF-IDF + Ses, w=0.60/0.40) | %90.83 | %90.81 | %90.81 | 0.9814 | %95.83 | %89.15 |
| Sadece Metin (BERTurk Fine-Tuned, L4 `bf16`) | %96.94 | %96.94 | %96.94 | 0.9976 | %100.00 | %95.24 |
| **Çok Modlu Füzyon (BERTurk + Ses, w=0.60/0.40)** | **%97.50** | **%97.50** | **%97.50** | **0.9978** | **%100.00** | **%96.77** |

![Çok Modlu Ablasyon Grafiği](ml/figures/fig1_model_ablation.png)

- **Bağlamsal BERTurk Kazanımı:** TF-IDF eğitim kalıplarında %99.78 CV almasına karşın görülmemiş olumsuzlamalı test metinlerinde %72.90 Macro-F1'e düşmüş (33 Düşük→Yüksek yanlış alarm); ince ayarlı **BERTurk** ise **+24.04 puan artışla** %96.94 Macro-F1 elde etmiş ve Düşük→Yüksek yanlış alarmları **sıfıra** indirmiştir.
- **Gerçek Zamanlı Performans:** 4 sn sesin RAM-içi 23 akustik çıkarımı `253.9 ms`, BERTurk çıkarımı L4 GPU'da `13.04 ms` (CPU'da `61.79 ms`), `openai/whisper-small` Türkçe STT ise `RTF = 0.224` (**4.5x gerçek zamanlı**).

### 2. 300 Öğrencilik Kalabalık Lise 14 Günlük EWMA Triyaj Simülasyonu

| Triyaj Yöntemi (300 Öğrenci, 14 Gün) | 3-Gün Erken Tespit | 20-Koşulu Monte Carlo | 1-Gün Sıçrama Yanlış Alarmı | Triyaj Kesinliği | Ort. Süre | Toplam Sevk |
|---|---:|---:|---:|---:|---:|---:|
| Yöntem A: Rastgele Görüşme (10/gün) | %13.33 | %15.0 ± 7.9 | %0.71 | %7.14 | 3.70 gün | 140 |
| Yöntem B: Tek Günlük Ham Skor (≥65) | %96.67 | %99.5 ± 1.2 | %53.19 | %27.78 | 2.17 gün | 108 |
| **Yöntem C: Önerilen EWMA (α=0.35) + 7 Günlük Eğim** | **%100.00** | **%100.0 ± 0.0** | **%2.13** | **%73.17** | **1.83 gün** | **41** |

- Rehber öğretmen sevk yükünde tek günlük ham eşiğe göre **%62.04**, rastgele seçime göre **%70.71** azalma; tek günlük eşiğe göre **%85.90 yanlış alarm düşüşü**.

![300 Öğrenci EWMA Simülasyonu](ml/figures/fig4_longitudinal_simulation.png)

---

## Kurulum ve Çalıştırma

### Seçenek 1 — Tek Tıkla Otomatik Windows Kurulumu (Önerilen)
1. [GitHub Releases](../../releases/latest) sayfasından **`RehberNabiz_Setup.exe`** dosyasını indirin ve çalıştırın.
2. Kurulum sihirbazı proje dosyalarını çıkarır, `uv` ve **Python 3.12** sanal ortamını otomatik kurar, tüm kütüphaneleri (`requirements.txt`) indirir, yerel modeli ve 30 anonim profillik demo okul veritabanını hazırlar, Masaüstü kısayolu oluşturur ve uygulamayı tarayıcınızda (`http://127.0.0.1:8000`) başlatır.

### Seçenek 2 — Kaynak Koddan Manuel Kurulum
```powershell
git clone https://github.com/Deniz1357911/sinav-kaygisi-tespit-2204a.git
cd sinav-kaygisi-tespit-2204a
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\pytest.exe -v
.\start_app.bat
```

### Kurulum Sihirbazını Yeniden Derlemek (Windows)
```powershell
powershell -ExecutionPolicy Bypass -File installer\build_setup.ps1
```

---

## Proje Klasör Haritası

```text
sinav-kaygisi-tespit-2204a/
├── backend/                  # FastAPI REST API, sıfır-PII SQLite DB ve 30-öğrenci demo kohortu
├── frontend/                 # Öğrenci günlüğü/canlı WAV ses, Rehberlik EWMA paneli, KVKK & Bulgular UI
├── ml/                       # KVKK/PII, librosa 23-öznitelik, v2 veri seti, analyzer, Colab JSON & 300 DPI grafikler
├── docs/                     # Kapsamlı Sistem Mimarisi & Kullanım Kılavuzu PDF + üretici betik
├── installer/                # C# WinForms tek-dosya otomatik kurulum sihirbazı (RehberNabiz_Setup.exe kaynağı)
├── notebooks/                # Google Colab NVIDIA L4 GPU çalıştırılmış eğitim ve ablasyon defteri (.ipynb)
├── tests/                    # 7/7 geçen Pytest doğrulama paketi
├── tubitak_2204a/            # Resmi 2204-A Proje Raporu (.docx/.md), Özet, Veli Onam & KVKK, Poster, Jüri Q&A
├── requirements.txt
└── start_app.bat
```

## Temel Akademik Kaynaklar
- Cassady, J. C., & Johnson, R. E. (2002). *Contemporary Educational Psychology*, 27(2), 270–295.
- Driscoll, R. (2007). *Westside Test Anxiety Scale Validation*. ERIC ED495968.
- Kappen, M., et al. (2022). *Scientific Reports*, 12, 22022. https://doi.org/10.1038/s41598-022-26375-9
- Schweter, S. (2020). *BERTurk - BERT models for Turkish*. Zenodo. https://doi.org/10.5281/zenodo.3770924
- Teferra, B. G., et al. (2022). *JMIR Mental Health*, 9(7), e36828. https://doi.org/10.2196/36828
- Totan, T., & Yavuz, Y. (2009). *Mehmet Akif Ersoy Üniversitesi Eğitim Fakültesi Dergisi*, 9(17), 95–109.
- 6698 Sayılı Kişisel Verilerin Korunması Kanunu (KVKK) & MEB Rehberlik Hizmetleri Yönetmeliği.
