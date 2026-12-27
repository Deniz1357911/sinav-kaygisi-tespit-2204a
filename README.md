# RehberNabız (SKET-AI) — Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi

[![TÜBİTAK 2204-A](https://img.shields.io/badge/TÜBİTAK-2204--A%20Yazılım-185c52?style=for-the-badge)](tubitak_2204a/Proje_Raporu_Odabasi_75_Yil_Ortaokulu.md)
[![Hedef Kitle](https://img.shields.io/badge/Ortaokul%205--8.%20Sınıf-LGS%20Hazırlık%20%26%20PIKTES-1f4f63?style=for-the-badge)](tubitak_2204a/Kurum_Tanitimi_ve_Basvuru_Metinleri.md)
[![KVKK 6698](https://img.shields.io/badge/KVKK%206698-Zero--Retention%20%26%20No--PII-256c4b?style=for-the-badge)](tubitak_2204a/Veli_Onam_ve_KVKK_Aydinlatma_Metni.md)
[![Pytest](https://img.shields.io/badge/Pytest-8%2F8%20Geçti-185c52?style=for-the-badge)](tests/test_system.py)
[![Yerel Ollama](https://img.shields.io/badge/Ollama%20Yerel%20Ağ-qwen2.5%3A1.5b%20%28Çevrimdışı%29-265985?style=for-the-badge)](ml/ollama_engine.py)

> **Önemli Belgeler ve Hızlı Erişim:**
> - **Kurum Tanıtımı, Zayıf Yönler & Daha Az Fırsat Başvuru Metinleri (Odabaşı 75. Yıl Ortaokulu):** [`Kurum_Tanitimi_ve_Basvuru_Metinleri.md`](tubitak_2204a/Kurum_Tanitimi_ve_Basvuru_Metinleri.md)
> - **Tam Proje Raporu Metni (Odabaşı 75. Yıl Ortaokulu — LGS & Kapsayıcı Eğitim):** [`Proje_Raporu_Odabasi_75_Yil_Ortaokulu.md`](tubitak_2204a/Proje_Raporu_Odabasi_75_Yil_Ortaokulu.md)
> - **Tek Tıkla Otomatik Kurulum (Windows 10/11):** [Releases sayfasından `RehberNabiz_Setup.exe`](../../releases/latest)
> - **Kapsamlı Sistem Mimarisi & Kullanım Kılavuzu (PDF):** [`RehberNabiz_Sistem_Mimari_ve_Kullanim_Kilavuzu.pdf`](docs/RehberNabiz_Sistem_Mimari_ve_Kullanim_Kilavuzu.pdf)

---

## Kurum Bağlamı ve Kapsayıcı Eğitim Odak Noktası (Odabaşı 75. Yıl Ortaokulu)

- **Kurum Profili (Net Sayılar):** Hatay'ın Antakya ilçesinde MEB'e bağlı **Odabaşı 75. Yıl Ortaokulu** — **612 öğrenci**, **38 öğretmen**, **3 PIKTES eğitmeni** ve **3 yönetici**.
- **Hedef Kitle:** 5–8. sınıflarda öğrenim gören **10–14 yaş** aralığındaki ortaokul öğrencileri (özellikle **LGS hazırlık** sürecindeki 7. ve 8. sınıflar) ve **3 PIKTES eğitmeni** desteğiyle eğitim gören **geçici koruma altındaki Suriyeli öğrenciler**.
- **Kurumun Uygulama Alanındaki Zayıf Yönleri (Neden Bu Proje?):**
  - Dijital araçların farklı branşlarda öğrencinin araştırma, veri analizi, çözüm üretme ve kaygı takibi süreçlerinde sistematik kullanılamaması;
  - 612 öğrencilik kalabalık yapıda ve deprem sonrası Hatay/Antakya koşullarında LGS sınav kaygısını erken yakalayacak veri tabanlı triyaj altyapısının bulunmaması;
  - Tek seferlik statik anketlerin dinamik kaygı yükselişlerini ve dil bariyeri yaşayan Suriyeli öğrencilerin ihtiyaçlarını kaçırması.
- **Daha Az Fırsata Sahip Öğrenciler (Fewer Opportunities) İçin Destekler:**
  - Evinde bilgisayar/internet veya özel LGS desteği bulunmayan öğrenciler için okul içi ücretsiz erişim;
  - Yazılı Türkçe ifadede zorlanan **Suriyeli öğrenciler** için **3 PIKTES eğitmeni** yönlendirmesi ve uzun metin yazmadan duygu/stres aktarımı sağlayan **kısa ses kaydı (akustik analiz)** desteği;
  - Çekingenlik veya damgalanma korkusu yaşayan öğrenciler için kimliksiz (`OGR-8-XXXXXX`), ham ses saklamayan **6698 Sayılı KVKK uyumlu** güvenli katılım.

> **Klinik ve Etik Sınır:** Sistem **kesinlikle tıbbi veya psikiyatrik tanı koymaz**; yalnızca okul rehberlik servisinin sınırlı görüşme kapasitesini en yüksek ve süreğen risk altındaki öğrencilere erken dönemde yönlendirmesine yardımcı olur.

---

## Sistem Mimarisi ve 6698 Sayılı KVKK Mahremiyet Tasarımı

![KVKK Uyumlu Sistem Mimarisi](ml/figures/fig5_kvkk_architecture.png)

- **Çift Anahtarlı Psödonimizasyon (KVKK Md. 4):** Veritabanında ad, soyad, T.C. kimlik veya okul numarası sütunu bulunmaz (`identity_columns = []`). Öğrenciye yalnızca tek yönlü tuzlanmış `HMAC-SHA256` anonim kodu (`OGR-8-7F3A9B`) atanır; gerçek eşleştirme anahtarı yalnızca okul rehberlik servisinin çevrimdışı kasa defterinde tutulur.
- **Sıfır Ham Ses Depolama (Zero-Retention Audio):** Ham ses dosyaları diske asla yazılmaz (`CHECK (raw_audio_stored = 0)` SQLite kısıtı). Ses yalnızca RAM üzerinde (`io.BytesIO` + `librosa`) 23 akustik biyobelirtece (F0/Pitch, Jitter, Shimmer, Duraklama Oranı, RMS, HNR, MFCC) dönüştürülüp bellekten silinir.
- **6 Katmanlı Otomatik PII Maskeleme:** Öğrenci metninde yanlışlıkla TCKN, cep telefonu, e-posta, ad-soyad, okul no veya sosyal medya hesabı yazarsa NLP ve kayıt öncesinde otomatik maskelenir (`[TC_MASKELENDİ]`, `[TELEFON_MASKELENDİ]` vb.).
- **KVKK Madde 7 (Kalıcı Silme Hakkı) & Veli Onamı:** 10–14 yaş ortaokul öğrencileri için Veli Bilgilendirilmiş Onamı zorunludur; `DELETE /api/kvkk/student/{anon_id}` uç noktasıyla anonim koda ait tüm kayıtlar tek tıkla kalıcı olarak silinir.

---

## %100 Yerel Ağ (Intranet) & Çevrimdışı Ollama AI Mimarisi

- **Colab'a veya Buluta Bağlanmaz:** Google Colab yalnızca araştırma ve BERTurk/ablasyon kıyaslamaları için çevrimdışı kullanılmıştır. Uygulamanın kendisi okul bilgisayarında **%100 yerel ağda (`0.0.0.0:8000`)** çalışır; hiçbir öğrenci verisi okul dışına çıkmaz.
- **Yerel Ollama LLM + Yerel ML Hibrit (`ml/ollama_engine.py`):** Bilgisayardaki yerel Ollama servisine (`http://127.0.0.1:11434`, varsayılan hafif model **`qwen2.5:1.5b`**, ~1 GB — GPU olmadan da çalışır) bağlanarak Türkçe olumsuzlamaları anlar ve 10–14 yaşa uygun destekleyici geri bildirim üretir. Ollama kapalıysa otomatik olarak yerel `scikit-learn + librosa` motoruyla kesintisiz devam eder.
- **Otomatik Kurulum:** `RehberNabiz_Setup.exe` (ve `RehberNabiz_Kurulum.bat`) hedef bilgisayarda Python 3.12, tüm kütüphaneler **ve yerel Ollama + `qwen2.5:1.5b` modelini** tek tıkla otomatik indirip kurar.

---

## Kurulum ve Çalıştırma

### Seçenek 1 — Tek Tıkla Otomatik Windows Kurulumu (Python + Ollama Dahil)
1. [GitHub Releases](../../releases/latest) sayfasından **`RehberNabiz_Setup.exe`** dosyasını indirin ve çalıştırın (veya kaynak içindeki `RehberNabiz_Kurulum.bat` betiğini çalıştırın).
2. Kurulum sihirbazı Python 3.12 ortamını, tüm yapay zeka/ses kütüphanelerini ve **yerel Ollama AI + `qwen2.5:1.5b` Türkçe modelini** otomatik kurar, 30 anonim ortaokul profilli demo veritabanını hazırlar ve uygulamayı yerel ağda (`http://127.0.0.1:8000` ve `http://<okul-pc-ip>:8000`) başlatır.

### Seçenek 2 — Kaynak Koddan Manuel Kurulum
```powershell
git clone https://github.com/Deniz1357911/sinav-kaygisi-tespit-2204a.git
cd sinav-kaygisi-tespit-2204a
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\pytest.exe -v
.\start_app.bat
```

---

## Proje Klasör Haritası

```text
sinav-kaygisi-tespit-2204a/
├── backend/                  # FastAPI REST API, sıfır-PII SQLite DB ve 30-öğrenci LGS ortaokul kohortu
├── frontend/                 # 5-8. sınıf LGS öğrenci günlüğü/canlı WAV ses, Rehberlik EWMA paneli, KVKK UI
├── ml/                       # KVKK/PII, librosa 23-öznitelik, v2-LGS veri seti, analyzer, Colab JSON & 300 DPI grafikler
├── docs/                     # Kapsamlı Sistem Mimarisi & Kullanım Kılavuzu PDF + üretici betik
├── installer/                # C# WinForms tek-dosya otomatik kurulum sihirbazı (RehberNabiz_Setup.exe)
├── notebooks/                # Google Colab eğitim ve ablasyon defteri (.ipynb)
├── tests/                    # 7/7 geçen Pytest doğrulama paketi (Ortaokul/LGS & KVKK)
├── tubitak_2204a/
│   ├── Kurum_Tanitimi_ve_Basvuru_Metinleri.md          # Odabaşı 75. Yıl Ortaokulu form metinleri (Notlara göre yenilenmiş)
│   ├── Proje_Raporu_Odabasi_75_Yil_Ortaokulu.md        # Kapsamlı Proje Raporu (LGS + Suriyeli/PIKTES + Daha Az Fırsat)
│   ├── TUBITAK_2204A_Proje_Raporu.docx & .md           # Resmi 2204-A Proje Raporu
│   ├── Veli_Onam_ve_KVKK_Aydinlatma_Metni.md           # 10-14 yaş Veli Onamı & KVKK Aydınlatma
│   ├── Juri_Sunum_ve_Soru_Cevap_Rehberi.md             # Jüri Sunum Akışı & Q&A
│   └── Poster_Tasarim_Icerigi.md                       # 90x120 cm Sergi Poster Şablonu
├── requirements.txt
└── start_app.bat
```
