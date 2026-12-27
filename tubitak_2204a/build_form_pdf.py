"""
Odabaşı 75. Yıl Ortaokulu — Yenilenmiş Form Metinleri PDF Üreticisi.
Chrome/Edge Headless (--print-to-pdf) ile temiz, yazdırılabilir, tam Türkçe UTF-8 PDF üretir.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
HTML_TMP = OUT_DIR / "_form_tmp.html"
PDF_OUT = OUT_DIR / "Odabasi_75_Yil_Ortaokulu_Yenilenmis_Form_Metinleri.pdf"

CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

HTML_CONTENT = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>Odabaşı 75. Yıl Ortaokulu — Yenilenmiş Başvuru Formu Metinleri</title>
<style>
  @page {
    size: A4;
    margin: 16mm 17mm 16mm 17mm;
    @bottom-left {
      content: "Odabaşı 75. Yıl Ortaokulu (Antakya / Hatay) • Yenilenmiş Proje Başvuru Formu Metinleri";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.2pt;
      color: #64748b;
    }
    @bottom-right {
      content: "Sayfa " counter(page) " / " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.2pt;
      color: #64748b;
    }
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Segoe UI", -apple-system, Arial, sans-serif;
    color: #1c262b;
    font-size: 10.2pt;
    line-height: 1.56;
    margin: 0;
  }
  .header {
    background: linear-gradient(135deg, #144d45 0%, #1d5d6b 100%);
    color: #ffffff;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }
  .header-tag {
    font-size: 8.2pt;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #cde6e0;
    font-weight: 700;
  }
  .header h1 {
    margin: 4px 0 6px;
    font-size: 16.5pt;
    line-height: 1.2;
  }
  .header-sub {
    font-size: 9.4pt;
    color: #e4f3ef;
  }
  .stats-bar {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 16px;
  }
  .stat-box {
    background: #f6f5f0;
    border: 1px solid #ddd9cc;
    border-radius: 8px;
    padding: 8px 10px;
    text-align: center;
  }
  .stat-val {
    font-size: 13pt;
    font-weight: 800;
    color: #144d45;
    line-height: 1.15;
  }
  .stat-lbl {
    font-size: 8pt;
    color: #52606d;
    margin-top: 2px;
  }
  .q-card {
    border: 1px solid #d9d5c8;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 13px;
    background: #ffffff;
    page-break-inside: avoid;
  }
  .q-title {
    font-size: 11.2pt;
    font-weight: 700;
    color: #144d45;
    margin: 0 0 8px;
    padding-bottom: 5px;
    border-bottom: 1.5px solid #e6e3d8;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .q-pill {
    font-size: 7.8pt;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 99px;
    background: #e7f2ef;
    color: #144d45;
    white-space: nowrap;
  }
  .q-pill-warn {
    background: #fef3e4;
    color: #a6590e;
  }
  .q-pill-pink {
    background: #fce8ef;
    color: #9c1f4d;
  }
  p {
    margin: 0 0 8px;
    text-align: justify;
  }
  p:last-child { margin-bottom: 0; }
  ul {
    margin: 6px 0 4px 18px;
    padding: 0;
  }
  li {
    margin-bottom: 5px;
    text-align: justify;
  }
  .highlight-box {
    background: #fdf2f6;
    border-left: 4px solid #b52b5e;
    border-radius: 0 8px 8px 0;
    padding: 10px 13px;
    margin-top: 9px;
  }
  .highlight-box-title {
    font-weight: 700;
    color: #9c1f4d;
    margin-bottom: 5px;
    font-size: 9.8pt;
  }
  .note-footer {
    background: #f6f5f0;
    border: 1px dashed #c9c4b4;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 8.6pt;
    color: #4a5a64;
    margin-top: 10px;
    page-break-inside: avoid;
  }
</style>
</head>
<body>

  <div class="header">
    <div class="header-tag">Proje Başvuru Formu • Notlara Göre Yenilenmiş Kurum Metinleri</div>
    <h1>Odabaşı 75. Yıl Ortaokulu — Kuruluş Tanıtımı ve Uygulama Alanı</h1>
    <div class="header-sub">Antakya / Hatay (MEB Devlet Ortaokulu) • Ortaokul (5–8. Sınıf / LGS Hazırlık) Sınav Kaygısı Erken Tespit ve Destek Projesi</div>
  </div>

  <div class="stats-bar">
    <div class="stat-box">
      <div class="stat-val">612</div>
      <div class="stat-lbl">Toplam Öğrenci (5–8. Sınıf)</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">38</div>
      <div class="stat-lbl">Kadrolu / Görevli Öğretmen</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">3</div>
      <div class="stat-lbl">PIKTES Eğitmeni (Suriyeli Öğr.)</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">3</div>
      <div class="stat-lbl">Okul Yöneticisi</div>
    </div>
  </div>

  <!-- SORU 1 -->
  <section class="q-card">
    <div class="q-title">
      <span>1. Lütfen kısaca kuruluşunuzu tanıtın. Kuruluşunuzun ana faaliyetleri nelerdir?</span>
      <span class="q-pill">Net Sayılar + Suriyeli Öğrenciler</span>
    </div>
    <p>
      <strong>Odabaşı 75. Yıl Ortaokulu</strong>, Hatay'ın Antakya ilçesinde Millî Eğitim Bakanlığına (MEB) bağlı olarak
      eğitim-öğretim hizmeti veren bir devlet ortaokuludur. Kurumumuzda <strong>612 öğrenci</strong>,
      <strong>38 öğretmen</strong>, <strong>3 PIKTES eğitmeni</strong> ve <strong>3 yönetici</strong> bulunmaktadır
      <em>(güncel e-Okul kaydına göre geçici koruma altındaki Suriyeli / yabancı uyruklu öğrenci net sayısı:
      [___])</em>.
    </p>
    <p>
      Kuruluşumuzun temel faaliyeti; 5–8. sınıflarda öğrenim gören <strong>10–14 yaş</strong> aralığındaki öğrencilerin
      akademik, bilişsel, sosyal ve duygusal gelişimlerini çok yönlü olarak desteklemek, özellikle 7. ve 8. sınıf
      öğrencilerini <strong>Liselere Geçiş Sistemi (LGS)</strong> sürecine hem akademik hem de psikolojik açıdan
      hazırlamaktır. Okulumuzun önemli bir ana faaliyet alanı da bünyemizde eğitim gören <strong>geçici koruma
      altındaki Suriyeli (yabancı uyruklu) öğrencilerin</strong> eğitim sistemine ve okul yaşamına uyumunu sağlamaktır.
      Bu kapsamda <strong>3 PIKTES eğitmenimiz</strong> tarafından Suriyeli öğrencilere yönelik Türkçe dil eğitimi,
      okuduğunu anlama ve akademik telafi dersleri, sosyal uyum etkinlikleri ve veli iletişim desteği yürütülmektedir.
      Temel derslerin yanı sıra rehberlik ve psikolojik danışma hizmetleri, bilimsel proje çalışmaları, robotik
      kodlama, çevre bilinci ve sosyal-kültürel etkinlikler de okul faaliyetlerimizin bir parçasıdır.
    </p>
  </section>

  <!-- SORU 2 -->
  <section class="q-card">
    <div class="q-title">
      <span>2. Bu uygulama alanında kuruluşunuzun faaliyetleri nelerdir?</span>
      <span class="q-pill q-pill-warn">Zayıf Yönler ve Gelişim İhtiyaçları</span>
    </div>
    <p>
      Kurumumuzda temel düzeyde dijital donanım imkânları ve rutin rehberlik çalışmaları bulunmakla birlikte, bu
      projenin uygulama alanında giderilmesi gereken önemli <strong>zayıf yönlerimiz ve yapısal gelişim ihtiyaçlarımız</strong>
      mevcuttur:
    </p>
    <ul>
      <li><strong>Dijital Araçların Sistematik Kullanım Eksikliği:</strong> Mevcut dijital araçlar farklı branşlarda öğrencinin araştırma yapma, veri analizi, problem çözme ve çözüm üretme süreçlerini destekleyecek biçimde sistematik ve ölçülebilir olarak kullanılamamaktadır.</li>
      <li><strong>Kalabalık Okulda Erken Tespit ve Bireysel Takip Yetersizliği:</strong> <strong>612 öğrencilik</strong> okul mevcudu ve Hatay/Antakya bölgesinin deprem sonrası sosyoekonomik ve psikososyal koşulları göz önüne alındığında, özellikle <strong>LGS hazırlık</strong> dönemindeki yüksek sınav kaygılı öğrencileri kriz veya akademik düşüş yaşanmadan önce erken fark edebilecek veri tabanlı bir tarama ve önceliklendirme (triyaj) altyapımız bulunmamaktadır.</li>
      <li><strong>Statik ve Tek Seferlik Ölçme Sınırı:</strong> Rehberlik servisinde kaygı ve duygusal zorlanma takibi çoğunlukla dönem başında veya sonunda yapılan tek seferlik kâğıt-kalem anketlerine dayanmaktadır. Bu yaklaşım yıl içinde hızla yükselen sınav kaygısı eğilimlerini zamanında yakalayamamakta ve sosyal beğenirlik nedeniyle gerçek riskleri gözden kaçırmaktadır.</li>
      <li><strong>Suriyeli (PIKTES) Öğrenciler ve Dil Bariyeri Açısından Erişim Boşluğu:</strong> Türkçe yazılı ifadede zorlanan Suriyeli öğrenciler ile duygularını yüz yüze anlatmaktan çekinen ortaokul öğrencilerinin kaygı düzeylerini <strong>anonim, damgalamayan, 6698 Sayılı KVKK uyumlu</strong> ve <strong>sesli ifadeyi de destekleyen</strong> dijital araçlarla izleyebilecek kurumsal deneyim ve yazılım altyapımız henüz gelişmemiştir.</li>
      <li><strong>Öğretmen ve Rehberlik Dijital Yetkinlik İhtiyacı:</strong> Öğretmenlerimizin ve rehberlik birimimizin, öğrenci verilerini mahremiyet ilkeleri çerçevesinde analiz ederek önleyici destek planlarına dönüştürme konusunda sistemli bir araç ve uygulama metodolojisine ihtiyacı vardır.</li>
    </ul>
  </section>

  <!-- SORU 3 -->
  <section class="q-card">
    <div class="q-title">
      <span>3. Çalışmanız hangi öğrenci profilleri ve yaşları ile ilgileniyor?</span>
      <span class="q-pill q-pill-pink">Daha Az Fırsata Sahip Öğrenciler — ÖNEMLİ</span>
    </div>
    <p>
      Çalışmamız, Odabaşı 75. Yıl Ortaokulunun <strong>5–8. sınıflarında</strong> öğrenim gören, ağırlıklı olarak
      <strong>10–14 yaş</strong> aralığındaki <strong>612 öğrenci</strong> (özellikle <strong>LGS hazırlık</strong>
      sürecindeki 7. ve 8. sınıf öğrencileri) ile ilgilenmektedir. Öğrenci profilimiz; akademik başarı, sosyoekonomik
      düzey, kültürel arka plan ve dil becerileri bakımından yüksek çeşitlilik göstermektedir. Okulumuzda
      <strong>3 PIKTES eğitmeninin</strong> desteğiyle eğitimine devam eden <strong>geçici koruma altındaki Suriyeli
      öğrenciler</strong>, farklı dil ve eğitim ihtiyaçları gözetilerek çalışmanın doğrudan hedef kitlesi içerisinde
      yer almaktadır.
    </p>
    <div class="highlight-box">
      <div class="highlight-box-title">Daha Az Fırsata Sahip Öğrencilerin Katılımını Engelleyen Koşulların Azaltılması:</div>
      <p>
        Proje faaliyetlerinin tüm aşamalarında öğrencilerin hazırbulunuşluk düzeyleri dikkate alınacak;
        <strong>daha az fırsata sahip öğrencilerin projeye eşit ve aktif katılımını engelleyen koşulların azaltılması
        için somut destek mekanizmaları sağlanacaktır:</strong>
      </p>
      <ul>
        <li><strong>Ekonomik ve Deprem Sonrası Koşullardan Etkilenen Öğrenciler:</strong> Evinde bilgisayar, internet veya özel LGS destek/etüt imkânına erişemeyen öğrenciler için okul içi bilişim sınıfı ve rehberlik odasında ücretsiz, güvenli erişim saatleri oluşturulacaktır.</li>
        <li><strong>Dil ve Kültürel Uyum Bariyeri Yaşayan Suriyeli Öğrenciler:</strong> Yazılı Türkçe ifadede zorlanan Suriyeli öğrencilerin dışlanmaması için <strong>3 PIKTES eğitmeni</strong> süreçte aktif rehberlik sağlayacak; ayrıca sistemin <strong>kısa ses kaydı (akustik analiz) desteği</strong> sayesinde uzun metin yazmakta zorlanan öğrencilerin de kendilerini rahatça ifade edebilmesi mümkün kılınacaktır.</li>
        <li><strong>Yüksek Sınav Kaygısı ve Çekingenlik Nedeniyle Destek Aramaktan Kaçınan Öğrenciler:</strong> Rehberlik servisine yüz yüze başvurmakta zorlanan veya damgalanma endişesi taşıyan öğrenciler için <strong>6698 Sayılı KVKK uyumlu, kimliksiz (anonim kodlu: <code>OGR-8-XXXXXX</code>) ve ham ses saklamayan</strong> yerel ağ tabanlı güvenli katılım ortamı sunulacaktır.</li>
      </ul>
    </div>
  </section>

  <div class="note-footer">
    <strong>Hazırlama Notu:</strong> Bu belge, inceleme notları doğrultusunda (1) net kurum sayıları ve Suriyeli/PIKTES ana faaliyetleri eklenerek,
    (2) uygulama alanı bölümünde güçlü yönler çıkarılıp yalnızca kurumun zayıf yönleri/gelişim ihtiyaçları vurgulanarak ve
    (3) daha az fırsata sahip öğrencilerin katılım engellerini azaltan destekler somutlaştırılarak yenilenmiştir.
  </div>

</body>
</html>
"""


def main() -> None:
    HTML_TMP.write_text(HTML_CONTENT, encoding="utf-8")
    browser = next((p for p in CHROME_PATHS if p.exists()), None)
    if not browser:
        raise FileNotFoundError("Chrome veya Edge bulunamadı.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={PDF_OUT}",
        "--no-pdf-header-footer",
        HTML_TMP.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    HTML_TMP.unlink(missing_ok=True)
    if res.returncode != 0 or not PDF_OUT.exists():
        raise RuntimeError(f"PDF üretimi başarısız: {res.stderr}")
    print(f"FORM_PDF_OK | {PDF_OUT} | {PDF_OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
