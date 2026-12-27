# KVKK Aydınlatma Metni, Öğrenci Açık Rıza Beyanı ve Veli Bilgilendirilmiş Onam Formu
**Proje Adı:** Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden Destek Sistemi (RehberNabız / SKET-AI)  
**Yarışma:** TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması  
**Yasal Dayanak:** 6698 Sayılı Kişisel Verilerin Korunması Kanunu (KVKK) ve Millî Eğitim Bakanlığı (MEB) Rehberlik ve Psikolojik Danışma Hizmetleri Yönetmeliği

---

## 1. KVKK Aydınlatma Metni (Öğrenci ve Veli İçin)

1. **Veri Sorumlusu ve Amaç:** Bu sistem, ortaokul öğrencilerinin (5–8. sınıf, özellikle LGS hazırlık sürecindeki 7. ve 8. sınıflar) yaşayabilecekleri sınav kaygısını erken dönemde fark ederek okul rehberlik servisinin destek görüşmelerini önceliklendirmesine yardımcı olmak amacıyla geliştirilmiş bir **karar destek prototipidir**.
2. **Klinik Tanı Reddi:** Sistem **kesinlikle tıbbi veya psikiyatrik teşhis koymaz**; elde edilen skorlar yalnızca okul rehber öğretmeninin destek önceliğini belirlemesine yardımcı olur.
3. **İşlenen Veriler ve Veri Minimizasyonu:**
   - Sistemde öğrenciye ait **ad, soyad, T.C. kimlik numarası, telefon numarası, e-posta adresi veya okul numarası KESİNLİKLE toplanmaz ve saklanmaz**.
   - Her öğrenciye tek yönlü kriptografik özetleme (`HMAC-SHA256`) ile üretilmiş rastgele bir anonim kod (ör. `OGR-8-7F3A9B`) atanır. Bu kodun gerçek öğrenciyle eşleştirme anahtarı yalnızca okul rehberlik servisinin çevrimdışı (offline) fiziksel kasa defterinde tutulur.
   - Öğrencinin gönderdiği günlük metinlerde yanlışlıkla paylaştığı kişisel veriler (telefon, T.C. kimlik, e-posta, ad-soyad) kayıt ve analiz öncesinde otomatik PII maskeleme filtresiyle (`[MASKELENDİ]`) silinir.
   - **Sıfır Ham Ses Depolama (Zero-Retention Audio):** Ses kayıtları diske veya buluta kaydedilmez; yalnızca geçici bellek (RAM) üzerinde sayısal akustik göstergelere (temel frekans F0, duraklama oranı, enerji, MFCC) dönüştürüldükten sonra anında bellekten silinir.
4. **Saklama Süresi ve Silme Hakkı (KVKK Madde 7 & 11):** Katılım tamamen gönüllüdür. Öğrenci veya velisi dilediği an hiçbir gerekçe göstermeden katılımını sonlandırabilir ve anonim koda ait tüm kayıtların sistemden kalıcı olarak silinmesini (`KVKK Md. 7 Silme Hakkı`) talep edebilir.

---

## 2. Veli Bilgilendirilmiş Onam Formu (Ortaokul / 10–14 Yaş Katılımcılar İçin)

> **Not:** Mevcut TÜBİTAK 2204-A yazılım/yapay zeka prototipi geliştirme ve doğrulama aşamasında gerçek öğrenci verisi toplanmamış; psikometrik ölçeklere (Westside & Spielberger) dayalı sentetik/yarı-sentetik deneysel veri seti kullanılmıştır. Okul içi gerçek pilot uygulamaya geçilmeden önce MEB Araştırma İzni, Etik Kurul Onayı ve aşağıdaki Veli Onam Formu'nun ıslak imzalı olarak alınması zorunludur.

- Velisi bulunduğum ........................................... sınıfı öğrencisinin **RehberNabız (SKET-AI)** anonim sınav kaygısı erken tespit pilot çalışmasına katılması konusunda yukarıdaki KVKK Aydınlatma Metni'ni okudum ve anladım.
- Öğrencimin gerçek kimlik bilgilerinin sisteme girilmeyeceğini, ham ses kayıtlarının saklanmayacağını ve sistemin tıbbi tanı koymadığını biliyorum.
- Çalışmadan istediğimiz zaman hiçbir yaptırım olmaksızın çekilme ve tüm anonim kayıtların silinmesini isteme hakkımız saklı kalmak kaydıyla, öğrencimin gönüllü katılımına **ONAY VERİYORUM**.

**Veli Adı Soyadı:** ............................................   **Tarih:** .... / .... / 202..   **İmza:** ..................

---

## 3. Öğrenci Gönüllü Katılım (Onam) Beyanı

Bu çalışmaya kendi isteğimle katılıyorum. Kimlik bilgilerimin sistemde tutulmayacağını, yazdığım günlüklerin ve ses analizimin yalnızca bana destek olabilmek amacıyla okul rehberlik servisiyle anonim kodum üzerinden paylaşılacağını anladım. İstediğim zaman bırakabileceğimi biliyorum.

**Öğrenci Anonim Kodu:** `OGR-____-______`   **Tarih:** .... / .... / 202..   **İmza:** ..................
