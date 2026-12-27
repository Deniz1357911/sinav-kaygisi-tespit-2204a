# TÜBİTAK 2204-A Sergi Poster Tasarım İçeriği (90 × 120 cm Dikey Şablon)

> **Tasarım Önerisi:** Sıcak kırık beyaz zemin (`#F6F5F0`), derin çam yeşili başlık şeridi (`#185C52`), koyu arduvaz gövde metni (`#1C262B`), yüksek kontrastlı 300 DPI grafikler (`ml/figures/fig1..fig5.png`).

---

## Üst Başlık Bandı (Banner — 90 × 16 cm)
- **Proje Başlığı:** Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi (*RehberNabız / SKET-AI*)
- **Alan / Tematik Alan:** Yazılım / Yapay Zeka ve Eğitim Teknolojileri
- **Vurgu Şeridi:** `6698 Sayılı KVKK Uyumlu` • `Sıfır Ham Ses Depolama` • `BERTurk + Ses Akustik Füzyonu` • `EWMA Boylamsal Triyaj`

---

## Sol Sütun (Problem, Amaç ve KVKK Mimarisi)
1. **Problem ve Amaç:**
   - Kalabalık ortaokullarda 1 rehber öğretmene 400–700+ öğrenci düşmekte; özellikle LGS hazırlığındaki 7. ve 8. sınıflarda tek seferlik anketler (Westside, Spielberger) sosyal beğenirlik yanlılığına açık kalmakta ve yükselen kaygıyı erken yakalayamamaktadır.
   - **Amaç:** Anonim günlük metinler ve 15 saniyelik ses kayıtlarından çok modlu yapay zeka ile kaygı skoru üretip rehber öğretmene şeffaf (XAI) risk önceliklendirmesi sunmak.
2. **6698 Sayılı KVKK (Privacy-by-Design) Mimarisi:**
   - **Çift Anahtarlı Psödonimizasyon:** Sistemde ad-soyad/TCKN yok; yalnızca `HMAC-SHA256` anonim kod (`OGR-8-XXXXXX`). Eşleştirme defteri yalnızca rehberlik servisinde çevrimdışı tutulur.
   - **Sıfır Ham Ses Depolama:** Ses kaydı diske yazılmaz; RAM'de 23 akustik biyobelirtece (F0/Pitch, Jitter, Shimmer, Duraklama, MFCC) çevrilip silinir.
   - **Otomatik PII Maskeleme & Klinik Tanı Reddi:** Metindeki telefon/TCKN/ad anında maskelenir; sistem teşhis koymaz, yalnızca karar desteği sunar.
   - *(Görsel Yerleşimi: `ml/figures/fig5_kvkk_architecture.png`)*

---

## Orta Sütun (Yöntem ve Deneysel Bulgular)
3. **Veri Seti ve Deney Tasarımı:**
   - Psikometrik ölçeklere dayalı **1.800 örnek** (600 Düşük, 600 Orta, 600 Yüksek) + 23 boyutlu akustik öznitelik vektörü.
   - **Sıfır Şablon Sızıntılı (Disjoint) Bölünme:** Eğitim (1.200), Doğrulama (240) ve Test (360) cümle havuzları %100 ayrık + Türkçe olumsuzlama zor negatifleri + bastırılmış metin/stresli ses vakaları.
   - Google Colab **NVIDIA L4 GPU** üzerinde **BERTurk (`dbmdz/bert-base-turkish-cased`)**, klasik NLP modelleri, akustik sınıflandırıcı ve **Çok Modlu Geç Füzyon** ablasyon deneyleri.
4. **Ablasyon ve Model Karşılaştırması:**
   - *(Görsel Yerleşimi: `ml/figures/fig1_model_ablation.png` ve `ml/figures/fig2_confusion_matrices.png`)*
   - *(Rapor oluşturulduğunda kesin Google Colab L4 GPU tablosundaki Macro-F1, ROC-AUC ve High-Risk Recall yüzdeleri buraya birebir yerleştirilir.)*

---

## Sağ Sütun (Boylamsal Erken Uyarı, Prototip ve Sonuç)
5. **300 Öğrencilik Okulda 14 Günlük EWMA Triyaj Simülasyonu:**
   - Tek günlük geçici sınav stresi (yanlış alarm) ile süreğen yükselen kaygı trendi **EWMA (α=0.35) + 7 Günlük Eğim** ile ayrıştırılır.
   - *(Görsel Yerleşimi: `ml/figures/fig4_longitudinal_simulation.png`)*
6. **Çalışan Web Prototipi (RehberNabız):**
   - Öğrenci Anonim Günlük & Canlı Ses Kaydı + 4 Psikometrik Alt Boyut + XAI Kelime Etki Etiketleri + Rehberlik Önceliklendirme Paneli.
   - *(Ekran görüntüsü veya QR kod alanı)*
7. **Sonuç ve Etik Sınırlar:**
   - Çok modlu füzyon + EWMA triyaj yaklaşımı, kalabalık okullarda yüksek kaygılı öğrencilerin erken ve mahremiyet-odaklı tespitinde ölçülebilir etkinlik göstermiştir.
   - Gerçek okul pilotu için MEB Araştırma İzni, Etik Kurul Onayı ve Veli Bilgilendirilmiş Onamı zorunludur.
8. **Temel Kaynaklar:** Driscoll (2007); Totan & Yavuz (2009); Cassady & Johnson (2002); Schweter (2020); Kappen et al. (2022); Teferra et al. (2022); 6698 Sayılı KVKK.
