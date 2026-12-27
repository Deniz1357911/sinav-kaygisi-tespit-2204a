# Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi (RehberNabız / SKET-AI)

**TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması** | **Alan:** Yazılım | **Tematik Alan:** Yapay Zeka / Sağlıklı Yaşam / Eğitim Teknolojileri

## 1. Özet
Kalabalık ortaokullarda rehber öğretmen başına düşen öğrenci sayısının yüksek olması, özellikle Liselere Geçiş Sistemi (LGS) hazırlık sürecindeki sınav kaygısı yüksek öğrencilerin akademik düşüş veya kriz yaşamadan önce erken fark edilmesini güçleştirmektedir. Geleneksel ölçekler statik olup sosyal beğenirlik yanlılığına açıktır. Bu projede, ortaokul öğrencilerinin (5–8. sınıf) gönüllü paylaştığı anonim günlük metinler ve kısa ses kayıtlarından çok modlu yapay zeka ile kaygı skoru hesaplayıp rehber öğretmenlere 6698 Sayılı KVKK uyumlu risk önceliklendirmesi sunan RehberNabız (SKET-AI) karar destek sistemi geliştirilmiştir. Mahremiyet tasarımı kapsamında öğrenci kimliği yerine tek yönlü HMAC-SHA256 anonim kod kullanılmış, metin içi kişisel veriler otomatik maskelenmiş ve ham ses kayıtları diske yazılmadan yalnızca bellekte 23 akustik özniteliğe dönüştürülerek silinmiştir. Westside ve Spielberger alt boyutlarına dayalı 1.800 örneklik sıfır şablon sızıntılı LGS veri seti üzerinde Google Colab NVIDIA L4 GPU ile yürütülen ablasyon deneylerinde; Sadece Metin TF-IDF+LR %72.90, Sadece Ses %88.10 ve ince ayarlı BERTurk %96.94 Macro-F1 elde ederken, önerilen BERTurk+Ses Çok Modlu Füzyon modeli %97.50 Macro-F1, 0.9978 Macro ROC-AUC ve %100 yüksek risk duyarlılığına ulaşmıştır. 300 öğrencilik 14 günlük ortaokul simülasyonunda EWMA ve 7 günlük eğim tabanlı önceliklendirme, tek günlük sıçrama yanlış alarmlarını %53.19'den %2.13'e düşürerek yükselen kaygılı öğrencilerin %100.0'ini ilk 3 günde tespit etmiş ve rehberlik triyaj yükünü %62.04 azaltmıştır.

**Anahtar Kelimeler:** Sınav Kaygısı, Doğal Dil İşleme (BERTurk), Ses Akustik Analizi, Çok Modlu Yapay Zeka, KVKK ve Mahremiyet.

## 2. Amaç
Kalabalık ortaokullarda rehber öğretmenlerin LGS hazırlık sürecindeki yüksek sınav kaygılı öğrencileri erken fark edebilmesini sağlayan, 6698 Sayılı KVKK uyumlu, sıfır ham ses depolamalı, çok modlu (metin + ses) ve açıklanabilir (XAI) bir karar destek sistemi geliştirmek.

## 3. Bulgular Özeti (Google Colab NVIDIA L4 GPU, n=360 Sıfır-Sızıntılı Test Seti)

| Model / Modalite | Doğruluk | Macro-F1 | Weighted-F1 | ROC-AUC | Yüksek Risk Recall | Yüksek Risk Precision |
|---|---:|---:|---:|---:|---:|---:|
| Sadece Ses (HistGradientBoosting) | %88.06 | %88.10 | %88.10 | 0.9504 | %90.00 | %90.00 |
| Sadece Metin (TF-IDF + Lojistik Regresyon) | %74.44 | %72.90 | %72.90 | 0.9304 | %100.00 | %74.07 |
| Sadece Metin (BERTurk Fine-Tuned) | %96.94 | %96.94 | %96.94 | 0.9976 | %100.00 | %95.24 |
| Çok Modlu Füzyon (TF-IDF + Ses, w=0.60/0.40) | %90.83 | %90.81 | %90.81 | 0.9814 | %95.83 | %92.00 |
| Çok Modlu Füzyon (BERTurk + Ses, w=0.60/0.40) — Önerilen | %97.50 | %97.50 | %97.50 | 0.9978 | %100.00 | %96.77 |

### 300 Öğrencilik 14 Günlük Boylamsal EWMA Simülasyonu

| Triyaj Yöntemi | 3-Gün Erken Tespit | 1-Gün Sıçrama Yanlış Alarmı | Triyaj Kesinliği | Ort. Süre | Toplam Sevk |
|---|---:|---:|---:|---:|---:|
| Yöntem A: Rastgele Görüşme (10/gün) | %13.33 (MC: %15.0) | %0.71 | %7.14 | 3.70 gün | 140 |
| Yöntem B: Tek Günlük Ham Skor (≥65) | %96.67 (MC: %99.5) | %53.19 | %27.78 | 2.17 gün | 108 |
| Yöntem C: Önerilen EWMA + 7 Gün Eğim | %100.00 (MC: %100.0) | %2.13 | %73.17 | 1.83 gün | 41 |

## 4. Görseller (300 DPI)
- `ml/figures/fig1_model_ablation.png`
- `ml/figures/fig2_confusion_matrices.png`
- `ml/figures/fig3_training_and_roc.png`
- `ml/figures/fig4_longitudinal_simulation.png`
- `ml/figures/fig5_kvkk_architecture.png`

## 5. Kaynakça
- Cassady, J. C., & Johnson, R. E. (2002). Cognitive test anxiety and academic performance. Contemporary Educational Psychology, 27(2), 270–295.
- Driscoll, R. (2007). Westside Test Anxiety Scale validation. ERIC Document Reproduction Service No. ED495968.
- Kappen, M., van der Donckt, J., Vanhollebeke, G., Allaert, J., Degraeve, V., Madhu, N., Van Hoecke, S., & Vanderhasselt, M.-A. (2022). Acoustic speech features in social comparison: How stress impacts the way you sound. Scientific Reports, 12, 22022. https://doi.org/10.1038/s41598-022-26375-9
- Kişisel Verilerin Korunması Kanunu [KVKK]. (2016). 6698 Sayılı Kanun, T.C. Resmî Gazete, 29677, 7 Nisan 2016.
- Millî Eğitim Bakanlığı [MEB]. (2020). Millî Eğitim Bakanlığı Rehberlik ve Psikolojik Danışma Hizmetleri Yönetmeliği. T.C. Resmî Gazete, 31213, 14 Ağustos 2020.
- Schweter, S. (2020). BERTurk - BERT models for Turkish (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.3770924
- Teferra, B. G., Borwein, S., DeSouza, D. D., Simpson, W., Rheault, L., & Rose, J. (2022). Acoustic and linguistic features of impromptu speech and their association with anxiety: Validation study. JMIR Mental Health, 9(7), e36828. https://doi.org/10.2196/36828
- Totan, T., & Yavuz, Y. (2009). Westside Sınav Kaygısı Ölçeği'nin Türkçe formunun geçerlik ve güvenirlik çalışması. Mehmet Akif Ersoy Üniversitesi Eğitim Fakültesi Dergisi, 9(17), 95–109.
