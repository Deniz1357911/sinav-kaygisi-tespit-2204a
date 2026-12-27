# TÜBİTAK 2204-A Jüri Sunumu Konuşma Akışı & Sık Sorulan Sorular (Q&A) Rehberi
**Proje:** Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden Destek Sistemi (RehberNabız / SKET-AI)

---

## 1. 5 Dakikalık Jüri Sunum Akışı

1. **Açılış & Problem (45 sn):**
   - Türkiye'de kalabalık ortaokullarda 1 rehber öğretmene çoğu zaman 400–700+ öğrenci düşmektedir.
   - Özellikle **LGS (Liselere Geçiş Sistemi)** hazırlık sürecindeki 7. ve 8. sınıf öğrencilerinde (12–14 yaş) yüksek sınav kaygısı akademik düşüş, uyku bozukluğu ve tükenmişliğe yol açmaktadır.
   - Geleneksel anket ölçekleri (Westside, Spielberger) yılda 1–2 kez uygulanır, statiktir ve öğrencilerin "iyi görünme" (sosyal beğenirlik) eğilimine açıktır.
2. **Özgün Çözüm & KVKK Mimarisi (60 sn):**
   - **RehberNabız**, öğrencilerin haftada birkaç kez girdiği kısa anonim günlük metinlerini ve/veya 15 saniyelik ses kayıtlarını **çok modlu yapay zeka** ile analiz eder.
   - **6698 Sayılı KVKK (Privacy-by-Design):** Öğrencinin adı-soyadı, TCKN'si veya okul numarası sisteme **asla girilmez**. Yalnızca tek yönlü `HMAC-SHA256` anonim kodu kullanılır; eşleştirme defteri yalnızca rehber öğretmenin çevrimdışı kasasındadır.
   - **Sıfır Ham Ses Depolama:** Ses dosyası diske yazılmaz; RAM'de 23 akustik biyobelirtece (F0/pitch, jitter, shimmer, duraklama oranı, MFCC) çevrilip anında silinir. Metinlerdeki olası kişisel veriler otomatik maskelenir.
3. **Bilimsel Yöntem & Google Colab GPU Bulguları (90 sn):**
   - Psikometrik ölçeklere dayalı 1.800 örneklik **tam ayrık (sıfır şablon sızıntılı)** eğitim/doğrulama/test veri seti oluşturuldu.
   - Google Colab **NVIDIA L4 GPU** üzerinde klasik NLP modelleri (TF-IDF + LR/SVM/RF/GB), ince ayarlı Türkçe Transformer (**BERTurk** `dbmdz/bert-base-turkish-cased`), ses akustik sınıflandırıcısı ve **Çok Modlu Geç Füzyon (Multimodal Late Fusion)** ablasyon deneyleriyle karşılaştırıldı.
   - **Kritik Bulgu:** Öğrenci metinde kaygısını gizlese bile (*"sorun yok, idare ediyorum"*), ses akustik göstergeleri ve BERTurk bağlamsal temsilleri birlikte kullanıldığında çok modlu model, tek modlu modellere göre hem Macro-F1 hem de yüksek riskli öğrenciyi kaçırmama (High-Risk Recall) oranında belirgin üstünlük sağladı.
   - **Boylamsal EWMA + Eğim Triyajı:** 300 öğrencilik 14 günlük okul simülasyonunda, tek günlük geçici sınav stresini (yanlış alarm) süreğen yükselen kaygıdan ayırarak rehber öğretmenin erken tespit oranını çarpıcı biçimde artırdı.
4. **Canlı Demo (75 sn):**
   - Öğrenci ekranında PII içeren bir metin + akustik ses testi -> anında PII maskeleme + yargısız destekleyici geri bildirim + 4 alt boyut + XAI kelime katkıları.
   - Rehberlik panelinde 30 anonim profillik öncelik kuyruğu, EWMA trend grafiği, tek-günlük sıçrama etiketi ve KVKK Md. 7 tek tıkla silme kanıtı.
5. **Kapanış & Etik Sınırlar (30 sn):**
   - Sistem kesinlikle **klinik tanı koymaz**; rehber öğretmenin insan odaklı görüşme zamanını en çok ihtiyacı olan öğrencilere yönlendiren şeffaf (XAI), KVKK uyumlu bir erken uyarı ve karar destek aracıdır.

---

## 2. Jüri Sık Sorulan Sorular (Zor Sorulara Hazır Bilimsel Yanıtlar)

### Soru 1: "Gerçek ortaokul öğrencilerinden veri topladınız mı? Etik kurul izniniz var mı?"
**Yanıt:** Hayır, 10–14 yaş aralığındaki ortaokul öğrencilerinden etik kurul, MEB araştırma izni ve veli onamı olmadan gerçek klinik/kişisel veri toplamanın etik ve KVKK açısından sakıncalı olacağını bildiğimiz için, bu prototip geliştirme ve doğrulama aşamasında gerçek öğrenci verisi toplanmamıştır. Bunun yerine Westside (Totan & Yavuz, 2009) ve Spielberger/CTAS alt boyutlarından türetilmiş, **sıfır şablon sızıntılı** psikometrik sentetik/yarı-sentetik LGS veri seti kullanılmıştır. Ayrıca okul içi pilot uygulamaya geçilebilmesi için hazır **Veli Bilgilendirilmiş Onam Formu** ve **KVKK Aydınlatma Metni** projeye eklenmiştir.

### Soru 2: "Eğitim ve test verisi sentetikse model ezberlemiş (overfitting / data leakage) olabilir mi?"
**Yanıt:** Özellikle bu riski önlemek için test setindeki tüm açılış, gövde ve kapanış cümle havuzlarını eğitim setinden **%100 ayrık (disjoint)** tasarladık. Ayrıca Türkçe olumsuzlama içeren zor negatifler (*"eskiden kalbim çarpardı ama artık sakinim"*) ve bastırılmış metinler ekledik. Bu sayede bag-of-words TF-IDF modelinin test setinde zorlandığını, buna karşılık bağlamsal **BERTurk** ve **Çok Modlu Füzyon** modellerinin gerçek genelleme avantajı sağladığını ölçülebilir biçimde kanıtladık.

### Soru 3: "Anonim kod kullanıyorsanız, yüksek riskli öğrenciyi rehber öğretmen nasıl bulacak?"
**Yanıt:** Sistemde **çift katmanlı psödonimizasyon (split-key pseudonymization)** kullanılır. Dijital veritabanında yalnızca `OGR-8-7F3A9B` gibi tek yönlü kodlar ve kaygı skorları bulunur. Kod ile gerçek öğrenci eşleştirmesi yalnızca okul rehberlik servisinin çevrimdışı (offline) kasa defterinde tutulur. Böylece sunucuya yetkisiz erişim olsa dahi hiçbir öğrencinin kimliği ifşa edilemez; ancak yüksek risk tespit edildiğinde yetkili rehber öğretmen kendi defterinden o öğrenciyi davet edebilir.

### Soru 4: "Sistem yanlış alarm verirse veya öğrenciyi damgalarsa ne olur?"
**Yanıt:** İki teknik güvence tasarladık: (1) Öğrenciye asla "anksiyete bozukluğu" gibi damgalayıcı tanı dili gösterilmez; yalnızca yargısız destekleyici öneriler sunulur. (2) Rehberlik kuyruğu tek bir günün skoruna göre değil, **EWMA (Üstel Ağırlıklı Hareketli Ortalama) + 7 Günlük Eğim** algoritmasına göre çalışır; böylece zor bir deneme günündeki geçici tek günlük sıçramalar ("Tek Günlük Geçici Sıçrama") otomatik ayıklanarak yanlış pozitif oranı düşürülür.

### Soru 5: "Ses kaydı KVKK kapsamında biyometrik veri sayılmaz mı?"
**Yanıt:** Çok önemli bir nokta! Ham ses kaydı kişiyi tanımlayabilecek biyometrik nitelik taşıyabileceği için sistemimizde **Sıfır Ham Ses Depolama (Zero-Retention In-Memory Processing)** mimarisi uygulanmıştır. Ses sinyali diske veya veritabanına hiçbir zaman yazılmaz (SQLite şemasında `CHECK (raw_audio_stored = 0)` kısıtı vardır); yalnızca RAM'de geri döndürülemez özet istatistiklere (ortalama F0, duraklama oranı, enerji) dönüştürülür ve ham tampon anında bellekten temizlenir.
