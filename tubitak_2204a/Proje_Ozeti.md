# TÜBİTAK 2204-A Proje Özeti

**Proje Adı:** Lise Öğrencilerinde Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi (RehberNabız / SKET-AI)
**Alan / Tematik Alan:** Yazılım / Yapay Zeka ve Eğitim Teknolojileri
**Kelime Sayısı:** 198 kelime *(TÜBİTAK 2204-A 150–250 kelime sınırına tam uyumlu)*

---

Kalabalık liselerde rehber öğretmen başına düşen öğrenci sayısının yüksek olması, sınav kaygısı yüksek öğrencilerin akademik düşüş veya kriz yaşamadan önce erken fark edilmesini güçleştirmektedir. Geleneksel ölçekler statik olup sosyal beğenirlik yanlılığına açıktır. Bu projede, lise öğrencilerinin gönüllü paylaştığı anonim günlük metinler ve kısa ses kayıtlarından çok modlu yapay zeka ile kaygı skoru hesaplayıp rehber öğretmenlere 6698 Sayılı KVKK uyumlu risk önceliklendirmesi sunan RehberNabız (SKET-AI) karar destek sistemi geliştirilmiştir. Mahremiyet tasarımı kapsamında öğrenci kimliği yerine tek yönlü HMAC-SHA256 anonim kod kullanılmış, metin içi kişisel veriler otomatik maskelenmiş ve ham ses kayıtları diske yazılmadan yalnızca bellekte 23 akustik özniteliğe dönüştürülerek silinmiştir. Westside ve Spielberger alt boyutlarına dayalı 1.800 örneklik sıfır şablon sızıntılı veri seti üzerinde Google Colab NVIDIA L4 GPU ile yürütülen ablasyon deneylerinde; Sadece Metin TF-IDF+LR %72.90, Sadece Ses %88.10 ve ince ayarlı BERTurk %96.94 Macro-F1 elde ederken, önerilen BERTurk+Ses Çok Modlu Füzyon modeli %97.50 Macro-F1, 0.9978 Macro ROC-AUC ve %100 yüksek risk duyarlılığına ulaşmıştır. 300 öğrencilik 14 günlük okul simülasyonunda EWMA ve 7 günlük eğim tabanlı önceliklendirme, tek günlük sıçrama yanlış alarmlarını %53.19'den %2.13'e düşürerek yükselen kaygılı öğrencilerin %100.0'ini ilk 3 günde tespit etmiş ve rehberlik triyaj yükünü %62.04 azaltmıştır. Sistem tıbbi tanı koymadan şeffaf rehberlik desteği sunmaktadır.

**Anahtar Kelimeler:** Sınav Kaygısı, Doğal Dil İşleme (BERTurk), Ses Akustik Analizi, Çok Modlu Yapay Zeka, KVKK ve Mahremiyet.
