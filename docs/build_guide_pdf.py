"""
RehberNabız (SKET-AI) — Kapsamlı Teknik Mimari, Çalışma Mantığı ve Kullanım Kılavuzu PDF Üreticisi.
Tüm bilimsel metrikler doğrudan `ml/colab_results.json` ve 300 DPI grafiklerden alınır;
Chrome Headless (`--print-to-pdf`) ile tam Türkçe UTF-8 destekli yayın kalitesinde PDF üretilir.
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_JSON = ROOT / "ml" / "colab_results.json"
FIG_DIR = ROOT / "ml" / "figures"
DOCS_DIR = Path(__file__).resolve().parent
HTML_OUT = DOCS_DIR / "_guide_source.html"
PDF_OUT = DOCS_DIR / "RehberNabiz_Sistem_Mimari_ve_Kullanim_Kilavuzu.pdf"

CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]


def img_data_uri(filename: str) -> str:
    b = (FIG_DIR / filename).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def build_html(data: dict) -> str:
    env = data["environment"]
    bert = data["berturk_deep_learning"]
    wh = data["whisper_turkish_stt_benchmark"]
    sim = data["longitudinal_simulation_300_students"]
    m_a = sim["methods"]["method_a_random_adhoc"]
    m_b = sim["methods"]["method_b_single_day_raw"]
    m_c = sim["methods"]["method_c_proposed_ewma_trend"]
    mc = sim["monte_carlo_20_runs"]
    top_ac = data["acoustic_models"]["top_feature_importances_permutation"][:6]

    ablation_rows = ""
    for r in data["multimodal_ablation_table"]:
        hl = ' class="hl"' if r["id"] == "fusion_berturk_audio" else ""
        ablation_rows += (
            f"<tr{hl}>"
            f"<td>{r['model']}</td>"
            f"<td class='num'>%{r['accuracy']*100:.2f}</td>"
            f"<td class='num'>%{r['macro_f1']*100:.2f}</td>"
            f"<td class='num'>%{r['weighted_f1']*100:.2f}</td>"
            f"<td class='num'>{r['roc_auc_ovr_macro']:.4f}</td>"
            f"<td class='num'>%{r['high_risk_recall']*100:.2f}</td>"
            f"<td class='num'>%{r['high_risk_precision']*100:.2f}</td>"
            "</tr>"
        )

    classic_rows = ""
    for name, c in data["classic_nlp_baselines"].items():
        classic_rows += (
            f"<tr>"
            f"<td>{name}</td>"
            f"<td class='num'>%{c['cv5_macro_f1_mean']*100:.2f} ± {c['cv5_macro_f1_std']*100:.2f}</td>"
            f"<td class='num'>%{c['accuracy']*100:.2f}</td>"
            f"<td class='num'>%{c['macro_f1']*100:.2f}</td>"
            f"<td class='num'>{c['roc_auc_ovr_macro']:.4f}</td>"
            "</tr>"
        )

    ac_rows = ""
    for item in top_ac:
        ac_rows += f"<tr><td><code>{item['feature']}</code></td><td class='num'>{item['importance_mean']:.4f}</td><td class='num'>± {item['importance_std']:.4f}</td></tr>"

    fig1 = img_data_uri("fig1_model_ablation.png")
    fig2 = img_data_uri("fig2_confusion_matrices.png")
    fig3 = img_data_uri("fig3_training_and_roc.png")
    fig4 = img_data_uri("fig4_longitudinal_simulation.png")
    fig5 = img_data_uri("fig5_kvkk_architecture.png")

    by_id = {r["id"]: r for r in data["multimodal_ablation_table"]}
    fu_f1 = by_id["fusion_berturk_audio"]["macro_f1"] * 100
    sim_edr = m_c["early_detection_rate_3d_pct"]
    sim_wlr = m_c["counselor_triage_workload_reduction_vs_raw_pct"]

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>RehberNabız (SKET-AI) — Sistem Mimarisi, Çalışma Mantığı ve Kullanım Kılavuzu</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 16mm 18mm 16mm;
    @bottom-left {{
      content: "RehberNabız (SKET-AI) • TÜBİTAK 2204-A Teknik ve Kullanım Kılavuzu";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Sayfa " counter(page) " / " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    margin: 0;
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, Arial, sans-serif;
    color: #1c262b;
    font-size: 10pt;
    line-height: 1.52;
    margin: 0;
  }}
  /* Cover */
  .cover {{
    height: 297mm;
    width: 210mm;
    background: linear-gradient(160deg, #103d36 0%, #185c52 52%, #1f4f63 100%);
    color: #ffffff;
    padding: 26mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 5px 14px;
    border-radius: 99px;
    font-size: 9.5pt;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }}
  .cover h1 {{
    font-size: 28pt;
    line-height: 1.15;
    margin: 18px 0 12px;
    font-weight: 800;
  }}
  .cover .subtitle {{
    font-size: 13pt;
    line-height: 1.45;
    color: #dceee9;
    max-width: 155mm;
  }}
  .cover-metrics {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin-top: 26px;
  }}
  .cm-card {{
    background: rgba(255,255,255,0.11);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 10px;
    padding: 13px 15px;
  }}
  .cm-val {{ font-size: 20pt; font-weight: 800; color: #ffffff; }}
  .cm-lbl {{ font-size: 9pt; color: #d1e7e1; margin-top: 3px; }}
  .cover-footer {{
    border-top: 1px solid rgba(255,255,255,0.25);
    padding-top: 14px;
    font-size: 9.5pt;
    color: #cde3dd;
    display: flex;
    justify-content: space-between;
  }}

  /* Headings & Sections */
  h1.sec {{
    font-size: 15.5pt;
    color: #144d45;
    border-bottom: 2px solid #185c52;
    padding-bottom: 5px;
    margin: 18px 0 10px;
    page-break-after: avoid;
  }}
  h2.sub {{
    font-size: 11.8pt;
    color: #1f4f63;
    margin: 14px 0 6px;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 8px; text-align: justify; }}
  ul, ol {{ margin: 4px 0 10px 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    background: #f1f0ea;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 8.8pt;
    color: #144d45;
  }}
  pre {{
    background: #1c262b;
    color: #eef4f2;
    padding: 10px 12px;
    border-radius: 8px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.4pt;
    line-height: 1.45;
    overflow-x: hidden;
    white-space: pre-wrap;
    margin: 8px 0 12px;
    page-break-inside: avoid;
  }}
  .callout {{
    background: #eef6f4;
    border-left: 4px solid #185c52;
    padding: 10px 13px;
    border-radius: 0 8px 8px 0;
    margin: 10px 0 12px;
    page-break-inside: avoid;
  }}
  .callout-warn {{
    background: #fef5e7;
    border-left: 4px solid #c26d15;
  }}
  .formula {{
    background: #f7f6f1;
    border: 1px solid #dcd8cb;
    border-radius: 8px;
    padding: 9px 13px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 9.2pt;
    margin: 8px 0 11px;
    text-align: center;
    page-break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 13px;
    font-size: 8.7pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #d7d3c6;
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #185c52;
    color: #ffffff;
    font-weight: 700;
  }}
  tr:nth-child(even) td {{ background: #faf9f5; }}
  tr.hl td {{ background: #e3f2ee !important; font-weight: 700; color: #0f3f38; }}
  td.num {{ text-align: right; font-family: Consolas, monospace; }}

  .fig-box {{
    text-align: center;
    margin: 10px 0 14px;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2dfd5;
    border-radius: 6px;
  }}
  .fig-cap {{
    font-size: 8.5pt;
    color: #52606d;
    font-style: italic;
    margin-top: 4px;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    page-break-inside: avoid;
  }}
  .mini-card {{
    border: 1px solid #dcd8cb;
    border-radius: 8px;
    padding: 10px 12px;
    background: #fbfaf7;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- KAPAK SAYFASI -->
<section class="cover">
  <div>
    <span class="cover-tag">TÜBİTAK 2204-A • Sistem Mimarisi &amp; Teknik Kılavuz</span>
    <h1>RehberNabız (SKET-AI)</h1>
    <div class="subtitle">
      Ortaokul Öğrencilerinde (5–8. Sınıf / LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden,
      6698 Sayılı KVKK Uyumlu Çok Modlu Rehberlik Karar Destek Sistemi
    </div>
    <p style="margin-top:16px; color:#d7ece6; font-size:10.5pt; text-align:left;">
      Bu kapsamlı kılavuz; sistemin her bir bileşeninin arka planda <strong>nasıl çalıştığını</strong>,
      veri akışını, KVKK mahremiyet mekanizmalarını, yapay zeka &amp; akustik sinyal işleme algoritmalarını,
      Google Colab NVIDIA L4 GPU deney sonuçlarını, API/veritabanı yapısını ve tek tıkla kurulum/kullanım
      adımlarını eksiksiz olarak açıklamaktadır.
    </p>

    <div class="cover-metrics">
      <div class="cm-card">
        <div class="cm-val">%{fu_f1:.2f}</div>
        <div class="cm-lbl">BERTurk + Ses Çok Modlu Füzyon Macro-F1 (Sıfır-Sızıntılı LGS Test, n=360)</div>
      </div>
      <div class="cm-card">
        <div class="cm-val">%{sim_edr:.1f}</div>
        <div class="cm-lbl">Yükselen Kaygıda 3 Gün İçi Erken Tespit (300 Öğrencilik EWMA Simülasyonu)</div>
      </div>
      <div class="cm-card">
        <div class="cm-val">0 Bayt</div>
        <div class="cm-lbl">Diske Yazılan Ham Ses ve Kimlik Sütunu (6698 Sayılı KVKK Zero-Retention)</div>
      </div>
      <div class="cm-card">
        <div class="cm-val">%{sim_wlr:.2f}</div>
        <div class="cm-lbl">Rehber Öğretmen Triyaj İş Yükü Azaltımı (Tek Günlük Ham Eşiğiyle Kıyas)</div>
      </div>
    </div>
  </div>

  <div class="cover-footer">
    <span>Alan: Yazılım / Yapay Zeka ve Eğitim Teknolojileri</span>
    <span>Sürüm 1.0 • FastAPI + BERTurk + Librosa + EWMA</span>
  </div>
</section>

<!-- BÖLÜM 1 -->
<h1 class="sec">1. Projenin Amacı, Problemi ve Bilimsel Temeli</h1>
<p>
  Kalabalık ortaokullarda 1 okul rehber öğretmenine çoğu zaman 400–700 arasında öğrenci düşmektedir. Özellikle
  <strong>LGS (Liselere Geçiş Sistemi)</strong> hazırlık sürecindeki 7. ve 8. sınıf öğrencilerinde (12–14 yaş) yoğun sınav kaygısı; uyku bozukluğu,
  somatik belirtiler (çarpıntı, nefes darlığı, terleme), yeni nesil sorularda bilişsel blokaj ve akademik tükenmişliğe yol açmaktadır.
  Geleneksel kâğıt-kalem ölçekleri (ör. Westside Sınav Kaygısı Ölçeği — Driscoll, 2007; Totan &amp; Yavuz, 2009)
  yılda yalnızca 1–2 kez uygulanabildiği için hızlı kaygı yükselişlerini geç fark etmekte ve öğrencilerin
  <em>sosyal beğenirlik</em> (iyi görünme) eğilimi nedeniyle gerçek riski maskeleyebilmektedir.
</p>
<p>
  <strong>RehberNabız (SKET-AI)</strong>, öğrencilerin gönüllü olarak paylaştığı kısa anonim günlük metinlerini ve
  10–20 saniyelik ses kayıtlarını çok modlu yapay zeka (NLP + Ses Akustiği) ile analiz ederek rehber öğretmenlere
  <strong>risk önceliklendirmeli (triyaj)</strong> bir karar desteği sunar. Sistem <strong>kesinlikle tıbbi veya
  psikiyatrik tanı koymaz</strong>; yalnızca rehber öğretmenin kısıtlı görüşme zamanını en yüksek ve süreğen risk
  altındaki öğrencilere erken dönemde yönlendirmesini sağlar.
</p>

<div class="grid-2">
  <div class="mini-card">
    <strong>4 Psikometrik Alt Boyut (Westside &amp; CTAS)</strong>
    <ul>
      <li><strong>Bilişsel Kuruntu:</strong> Başarısızlık korkusu, zihin boşalması, blokaj.</li>
      <li><strong>Duyuşsal / Somatik:</strong> Çarpıntı, terleme, uyku ve mide sorunları.</li>
      <li><strong>Kaçınma / Tükenmişlik:</strong> Erteleme, odak kaybı, çaresizlik.</li>
      <li><strong>Sosyal / Aile Baskısı:</strong> Kıyaslanma ve yüksek beklenti stresi.</li>
    </ul>
  </div>
  <div class="mini-card">
    <strong>Neden Hem Metin Hem Ses?</strong>
    <ul>
      <li>Metin, bilişsel düşünceleri ve aile/okul bağlamını yüksek doğrulukla yakalar.</li>
      <li>Öğrenci metinde <em>"iyiyim, sorun yok"</em> diyerek kaygısını gizlese bile ses prozodisi (F0 yükselmesi, jitter, duraklama) fizyolojik stresi ortaya çıkarır.</li>
      <li>İki modalitenin füzyonu hem Macro-F1'i hem yüksek risk kesinliğini zirveye taşır.</li>
    </ul>
  </div>
</div>

<!-- BÖLÜM 2 -->
<h1 class="sec">2. Uçtan Uca Sistem Mimarisi ve Veri Akışı</h1>
<p>
  Aşağıdaki mimari diyagram, bir öğrencinin günlük metin veya ses kaydını gönderdiği andan rehber öğretmenin
  önceliklendirme kuyruğunda görünmesine kadar verinin geçtiği 4 güvenlik ve yapay zeka aşamasını özetler.
</p>

<div class="fig-box">
  <img src="{fig5}" alt="KVKK Uyumlu Sistem Mimarisi" />
  <div class="fig-cap">Şekil 1. RehberNabız (SKET-AI) 6698 Sayılı KVKK Uyumlu Çok Modlu Sistem Mimarisi.</div>
</div>

<ol>
  <li><strong>İstemci Katmanı (Tarayıcı — <code>frontend/app.js</code>):</strong> Öğrenci yalnızca sınıf düzeyini (5–8. sınıf) seçer ve tek yönlü anonim kodunu (<code>OGR-8-XXXXXX</code>) kullanır. Mikrofon kullanılırsa tarayıcı içi <strong>Web Audio API</strong> sesi 16 kHz tek kanallı PCM WAV formatına kodlayarak doğrudan bellekten (Blob) API'ye iletir.</li>
  <li><strong>KVKK Güvenlik Kapısı (<code>ml/kvkk.py</code> &amp; <code>ml/audio_features.py</code>):</strong> Metin önce 6 katmanlı PII maskeleme filtresinden ve kriz güvenlik taramasından geçer. Ses geldiyse diske kesinlikle yazılmadan <code>io.BytesIO</code> üzerinde 23 akustik öznitelik çıkarılır ve ham sinyal bellekten temizlenir.</li>
  <li><strong>Çok Modlu Analiz &amp; XAI (<code>ml/analyzer.py</code>):</strong> Metin NLP olasılıkları ile ses akustik olasılıkları geç füzyon (Late Fusion) ile birleştirilir; 0–100 kaygı skoru, 4 alt boyut puanı, XAI kelime katkıları ve öğrenciye yargısız destekleyici geri bildirim üretilir.</li>
  <li><strong>Sıfır-PII Depolama &amp; EWMA Triyaj (<code>backend/database.py</code>, <code>backend/main.py</code>):</strong> SQLite veritabanına yalnızca anonim kod, maskelenmiş metin ve sayısal skorlar kaydedilir. Rehberlik ekranı açıldığında her öğrencinin zaman serisi <strong>EWMA + 7 Günlük Eğim</strong> algoritmasıyla sıralanır.</li>
</ol>

<!-- BÖLÜM 3 -->
<h1 class="sec">3. 6698 Sayılı KVKK Mahremiyet Mühendisliği (Nasıl Koruyor?)</h1>
<p>
  Sistemde mahremiyet sonradan eklenen bir sözleşme değil, doğrudan kod ve veritabanı şeması içine gömülü
  <strong>Tasarımla Mahremiyet (Privacy-by-Design)</strong> ilkeleriyle güvence altına alınmıştır:
</p>

<table>
  <thead>
    <tr>
      <th style="width:24%;">KVKK Tedbiri</th>
      <th style="width:18%;">İlgili Modül</th>
      <th>Teknik Uygulama Mekanizması</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Çift Anahtarlı Psödonimizasyon</strong> (Md. 4)</td>
      <td><code>ml/kvkk.py</code></td>
      <td>Veritabanında <code>ad</code>, <code>soyad</code>, <code>tc</code>, <code>telefon</code>, <code>eposta</code> sütunu yoktur. Tuzlanmış <code>HMAC-SHA256</code> ile <code>OGR-8-7F3A9B</code> gibi tek yönlü kod üretilir. Gerçek öğrenci eşleştirmesi yalnızca rehberlik servisinin çevrimdışı (offline) kasa defterinde tutulur.</td>
    </tr>
    <tr>
      <td><strong>Otomatik PII Maskeleme</strong> (Md. 12)</td>
      <td><code>sanitize_pii()</code></td>
      <td>Öğrenci metninde yanlışlıkla T.C. kimlik no (11 hane), cep telefonu (05xx/+90), e-posta, açık ad-soyad ("benim adım ..."), okul numarası veya <code>@hesap</code> yazarsa analiz ve kayıttan önce <code>[TC_MASKELENDİ]</code>, <code>[TELEFON_MASKELENDİ]</code> vb. etiketlere dönüştürülür.</td>
    </tr>
    <tr>
      <td><strong>Sıfır Ham Ses Depolama</strong> (Zero-Retention)</td>
      <td><code>audio_features.py</code><br/><code>database.py</code></td>
      <td>Ses dosyası asla diske/klasöre yazılmaz; <code>io.BytesIO</code> RAM tamponunda <code>librosa</code> ile 23 sayısal özelliğe dönüştürülüp <code>del</code> ile serbest bırakılır. SQLite <code>entries</code> tablosunda <code>CHECK (raw_audio_stored = 0)</code> donanımsal şema kilidi vardır.</td>
    </tr>
    <tr>
      <td><strong>Açık Rıza &amp; Veli Onamı</strong> (Md. 5)</td>
      <td><code>backend/main.py</code></td>
      <td><code>consent_given=False</code> ile gelen her kayıt/analiz isteği HTTP 400 ile reddedilir. 18 yaş altı pilotlar için hazır Veli Bilgilendirilmiş Onam Formu pakete dahildir.</td>
    </tr>
    <tr>
      <td><strong>Silme Hakkı</strong> (Md. 7)</td>
      <td><code>DELETE /api/kvkk/student/{{id}}</code></td>
      <td>Öğrenci veya veli talebiyle <code>ON DELETE CASCADE</code> ilişkisi üzerinden anonim koda ait tüm metinler, skorlar ve rehberlik notları tek tıkla kalıcı olarak silinir.</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>Canlı PII Maskeleme Örneği:</strong><br/>
  <em>Girdi:</em> "Benim adım Zeynep Kaya, okul numaram 482. Telefonum 0532 456 78 90, e-postam zeynep@okul.edu.tr. Sınavda kalbim çok çarpıyor."<br/>
  <em>Sistemin Kaydettiği Çıktı:</em> <code>Benim adım [AD_MASKELENDİ], okul numaram [NO_MASKELENDİ]. Telefonum [TELEFON_MASKELENDİ], e-postam [EPOSTA_MASKELENDİ]. Sınavda kalbim çok çarpıyor.</code>
</div>

<!-- BÖLÜM 4 -->
<h1 class="sec">4. Yapay Zeka, Ses İşleme ve Boylamsal Triyaj (Nasıl Çalışıyor?)</h1>

<h2 class="sub">4.1. Sıfır Şablon Sızıntılı Veri Seti ve Zor Vakalar (<code>ml/dataset_builder.py</code>)</h2>
<p>
  Etik kurul ve MEB izni olmadan 10–14 yaş aralığındaki ortaokul öğrencilerinden klinik veri toplanmamış; Westside ve Spielberger/CTAS
  maddelerinden türetilen <strong>1.800 örneklik</strong> (600 Düşük, 600 Orta, 600 Yüksek) ortaokul/LGS çok modlu veri seti
  oluşturulmuştur. Klasik sentetik veri setlerindeki <em>şablon sızıntısını (data leakage)</em> tamamen engellemek için
  Eğitim (1.200), Doğrulama (240) ve Test (360) kümelerinin açılış, gövde ve kapanış cümle havuzları <strong>%100
  birbirinden ayrık (disjoint)</strong> tasarlanmıştır. Ayrıca Türkçe olumsuzlama içeren zor negatifler
  (<em>"Eskiden LGS denemesi öncesi kalbim çok çarpardı ama artık hiç panik yapmıyorum"</em>) ve sosyal beğenirlik nedeniyle
  metinde gizlenmiş ancak seste stres taşıyan vakalar eklenmiştir.
</p>

<h2 class="sub">4.2. Metin NLP, BERTurk, Kriz Katmanı ve XAI (<code>ml/analyzer.py</code>)</h2>
<ul>
  <li><strong>Araştırma &amp; GPU Modeli (Google Colab):</strong> Türkçe ön-eğitimli Transformer <code>dbmdz/bert-base-turkish-cased</code> (110.6M parametre), L4 GPU üzerinde <code>bfloat16</code> ile 4 epoch ince ayarlanmış ve doğrulama Macro-F1'ine göre en iyi checkpoint (Epoch 2) seçilmiştir.</li>
  <li><strong>Hızlı Yerel Üretim + Yerel Ollama LLM (Çevrimdışı Hibrit):</strong> Sistem çalışma anında <strong>Google Colab'a veya hiçbir bulut API'sine bağlanmaz</strong>. Okul bilgisayarında <code>TF-IDF + Lojistik Regresyon</code> + <code>librosa RandomForest</code> motoru çalışır; ayrıca yerel ağdaki <strong>Ollama (<code>http://127.0.0.1:11434</code>, varsayılan <code>qwen2.5:1.5b</code>)</strong> servisi açıksa metin analizi %100 çevrimdışı hibrit (<code>0.55 Ollama + 0.45 Yerel ML</code>) biçimde zenginleştirilir. Ollama kapalıysa sistem kesintisiz olarak yerel ML ile devam eder.</li>
  <li><strong>0–100 Sürekli Kaygı Skoru Haritalaması:</strong> Üç sınıfın olasılık vektöründen beklenen değer hesaplanır:
    <div class="formula">Kaygı Skoru = clip( 16 · P(Düşük) + 52 · P(Orta) + 92 · P(Yüksek),  2.0,  99.0 )</div>
  </li>
  <li><strong>Açıklanabilir Yapay Zeka (XAI):</strong> Kararın "kara kutu" kalmaması için yerel modelde TF-IDF × (W<sub>Yüksek</sub> − W<sub>Düşük</sub>) katsayı katkıları; Colab'da ise BERTurk üzerinde <strong>Leave-One-Out Occlusion</strong> (her kelimeyi tek tek çıkarıp risk olasılığı değişimini ölçme) uygulanır.</li>
  <li><strong>Kriz Güvenlik Katmanı:</strong> Kendine zarar verme veya ağır kriz ifadeleri tespit edilirse olasılık skoruna bakılmaksızın risk anında <code>ACİL (≥96/100)</code> seviyesine yükseltilir ve 112 / ALO 183 acil yönlendirmesi gösterilir.</li>
</ul>

<h2 class="sub">4.3. Ses Akustik Biyobelirteç Motoru (<code>ml/audio_features.py</code>)</h2>
<p>
  Bellekte 16 kHz'e örneklenen her ses kaydından <code>librosa</code> ve <code>scipy</code> ile literatürde kaygı ve
  stresle ilişkilendirilen (Kappen et al., 2022; Teferra et al., 2022) <strong>23 akustik öznitelik</strong> çıkarılır:
</p>
<ul>
  <li><strong>Temel Frekans (F0 / Pitch) &amp; Jitter:</strong> YIN algoritması ile 75–420 Hz aralığında sesli çerçevelerin ortalama F0, standart sapma, %10–%90 aralık ve ardışık çerçeve frekans titremesi (<code>pitch_jitter_proxy</code>).</li>
  <li><strong>Enerji (RMS), Shimmer ve Duraklama:</strong> RMS ortalama/sapma, ardışık genlik dalgalanması (<code>shimmer_proxy</code>), adaptif sessizlik eşiği altı oranı (<code>pause_ratio</code>) ve aktif konuşma temposu (<code>speech_rate_proxy</code> — onset algılama).</li>
  <li><strong>Spektral &amp; Harmonik Göstergeler:</strong> Sıfır geçiş oranı (<code>zcr_mean</code>), spektral merkez/rolloff/bant genişliği, HPSS ile harmonik/gürültü oranı vekili (<code>hnr_proxy</code>) ve ilk 5 MFCC katsayısının ortalama/sapma özetleri.</li>
</ul>

<h2 class="sub">4.4. Boylamsal EWMA + 7 Günlük Eğim Triyaj Algoritması</h2>
<p>
  Kalabalık bir okulda tek bir zor deneme gününde heyecanlanan öğrenci ile kaygısı günler içinde tırmanan öğrenciyi
  ayırmak için <code>compute_longitudinal_priority()</code> fonksiyonu Üstel Ağırlıklı Hareketli Ortalama (EWMA) ve
  son 7 günün doğrusal regresyon eğimini (<code>slope</code>) birleştirir:
</p>
<div class="formula">
  EWMA<sub>t</sub> = 0.35 · Skor<sub>t</sub> + 0.65 · EWMA<sub>t-1</sub><br/>
  Öncelik Skoru = 0.65 · EWMA<sub>son</sub> + 0.25 · Skor<sub>son</sub> + max(0, 2.2 · Eğim<sub>7g</sub>) + 8·I(Süreğen≥3g) − 10·I(TekGünSıçrama)
</div>
<p>
  Önceki günlerde ortalaması &lt;40 olan bir öğrencide yalnızca son gün ≥70 skoru görülürse (ve kriz ifadesi yoksa)
  sistem bunu <strong>"Tek Günlük Geçici Sıçrama"</strong> olarak işaretleyip −10 puan sönümleme uygular; böylece
  rehber öğretmenin yanlış alarmlarla boğulması engellenir.
</p>

<!-- BÖLÜM 5 -->
<h1 class="sec page-break">5. Google Colab NVIDIA L4 GPU Deneysel Bulguları</h1>
<p>
  Tüm deneyler Google Colab <strong>{env['gpu_name']} ({env['gpu_vram_gb']} GB VRAM, PyTorch {env['pytorch_version']},
  Transformers {env['transformers_version']})</strong> ortamında <code>seed=2204</code> ile yürütülmüş ve sonuçlar
  <code>ml/colab_results.json</code> ile <code>notebooks/sinav_kaygisi_colab_egitim.ipynb</code> dosyalarına kaydedilmiştir.
</p>

<h2 class="sub">5.1. Klasik NLP (5-Katlı Grup CV vs. Ayrık Test) ve Çok Modlu Ablasyon Tablosu</h2>
<table>
  <thead>
    <tr>
      <th>Klasik NLP Baseline Modeli</th>
      <th>5-Katlı CV Macro-F1</th>
      <th>Test Doğruluk</th>
      <th>Test Macro-F1</th>
      <th>Test ROC-AUC</th>
    </tr>
  </thead>
  <tbody>{classic_rows}</tbody>
</table>

<table>
  <thead>
    <tr>
      <th>Ablasyon Modeli / Modalite (Test n=360)</th>
      <th>Doğruluk</th>
      <th>Macro-F1</th>
      <th>Weighted-F1</th>
      <th>ROC-AUC</th>
      <th>Y.Risk Recall</th>
      <th>Y.Risk Prec.</th>
    </tr>
  </thead>
  <tbody>{ablation_rows}</tbody>
</table>

<div class="fig-box">
  <img src="{fig1}" alt="Ablasyon Grafiği" />
  <div class="fig-cap">Şekil 2. Sıfır şablon sızıntılı test setinde (n=360) tek modlu ve çok modlu modellerin karşılaştırması.</div>
</div>

<div class="fig-box">
  <img src="{fig2}" alt="Karışıklık Matrisleri" />
  <div class="fig-cap">Şekil 3. TF-IDF+LR, BERTurk ve BERTurk+Ses Füzyonu karışıklık matrisleri (Düşük→Yüksek yanlış alarm 33'ten 0'a düştü).</div>
</div>

<div class="fig-box page-break">
  <img src="{fig3}" alt="BERTurk Öğrenme ve ROC" />
  <div class="fig-cap">Şekil 4. BERTurk L4 GPU eğitim/doğrulama kaybı &amp; Macro-F1 eğrisi (sol) ve Çok Modlu ROC eğrileri (sağ).</div>
</div>

<h2 class="sub">5.2. En Etkili Akustik Biyobelirteçler ve Gerçek Zamanlı Gecikme</h2>
<div class="grid-2">
  <div>
    <table>
      <thead><tr><th>Akustik Öznitelik (Permütasyon Önemi)</th><th>Ortalama</th><th>Sapma</th></tr></thead>
      <tbody>{ac_rows}</tbody>
    </table>
  </div>
  <div class="mini-card">
    <strong>Gerçek Zamanlı Performans Kıyaslaması</strong>
    <ul>
      <li><strong>4 sn Ses Akustik Çıkarım (RAM):</strong> <code>{wh['acoustic_feature_extraction_4s_ms']:.1f} ms</code></li>
      <li><strong>BERTurk Tek Örnek (L4 GPU):</strong> <code>{bert['single_sample_latency_gpu_ms']:.2f} ms</code></li>
      <li><strong>BERTurk Tek Örnek (CPU):</strong> <code>{bert['single_sample_latency_cpu_ms']:.2f} ms</code></li>
      <li><strong>Whisper-small Türkçe STT (L4 fp16):</strong> <code>{wh['inference_time_4s_sec']*1000:.1f} ms</code> (RTF=<code>{wh['real_time_factor_rtf']:.4f}</code>, <strong>{wh['throughput_x_realtime']:.1f}x</strong> gerçek zamanlı)</li>
      <li><strong>BERTurk Toplam Eğitim (4 Epoch):</strong> <code>{bert['total_training_time_sec']:.2f} sn</code>, Peak VRAM <code>{bert['peak_gpu_memory_gb']:.2f} GB</code></li>
    </ul>
  </div>
</div>

<h2 class="sub">5.3. 300 Öğrencilik Kalabalık Ortaokul 14 Günlük EWMA Simülasyonu</h2>
<table>
  <thead>
    <tr>
      <th>Triyaj Yöntemi (300 Öğrenci, 14 Gün)</th>
      <th>3-Gün Erken Tespit</th>
      <th>20-Koşulu Monte Carlo</th>
      <th>1-Gün Sıçrama FA</th>
      <th>Triyaj Kesinliği</th>
      <th>Ort. Süre</th>
      <th>Sevk</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Yöntem A: Rastgele Görüşme (10/gün)</td>
      <td class="num">%{m_a['early_detection_rate_3d_pct']:.2f}</td>
      <td class="num">%{mc['method_a_random_adhoc']['early_detection_rate_3d_pct']['mean']:.1f} ± {mc['method_a_random_adhoc']['early_detection_rate_3d_pct']['std']:.1f}</td>
      <td class="num">%{m_a['spike_false_alarm_rate_pct']:.2f}</td>
      <td class="num">%{m_a['triage_precision_pct']:.2f}</td>
      <td class="num">{m_a['mean_days_to_detect']:.2f} g</td>
      <td class="num">{m_a['total_referrals']}</td>
    </tr>
    <tr>
      <td>Yöntem B: Tek Günlük Ham Skor (≥65)</td>
      <td class="num">%{m_b['early_detection_rate_3d_pct']:.2f}</td>
      <td class="num">%{mc['method_b_single_day_raw']['early_detection_rate_3d_pct']['mean']:.1f} ± {mc['method_b_single_day_raw']['early_detection_rate_3d_pct']['std']:.1f}</td>
      <td class="num">%{m_b['spike_false_alarm_rate_pct']:.2f}</td>
      <td class="num">%{m_b['triage_precision_pct']:.2f}</td>
      <td class="num">{m_b['mean_days_to_detect']:.2f} g</td>
      <td class="num">{m_b['total_referrals']}</td>
    </tr>
    <tr class="hl">
      <td>Yöntem C: Önerilen EWMA + 7 Gün Eğim</td>
      <td class="num">%{m_c['early_detection_rate_3d_pct']:.2f}</td>
      <td class="num">%{mc['method_c_proposed_ewma_trend']['early_detection_rate_3d_pct']['mean']:.1f} ± {mc['method_c_proposed_ewma_trend']['early_detection_rate_3d_pct']['std']:.1f}</td>
      <td class="num">%{m_c['spike_false_alarm_rate_pct']:.2f}</td>
      <td class="num">%{m_c['triage_precision_pct']:.2f}</td>
      <td class="num">{m_c['mean_days_to_detect']:.2f} g</td>
      <td class="num">{m_c['total_referrals']}</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig4}" alt="300 Öğrenci Simülasyonu" />
  <div class="fig-cap">Şekil 5. 300 öğrencilik okulda 14 günlük EWMA erken tespit, yanlış alarm filtreleme ve sevk yükü karşılaştırması.</div>
</div>

<!-- BÖLÜM 6 -->
<h1 class="sec page-break">6. Yazılım Mimarisi, Klasör Haritası ve REST API Referansı</h1>

<h2 class="sub">6.1. Proje Klasör ve Dosya Sorumlulukları</h2>
<table>
  <thead><tr><th style="width:32%;">Dosya / Klasör</th><th>Görevi ve İçeriği</th></tr></thead>
  <tbody>
    <tr><td><code>ml/kvkk.py</code></td><td>HMAC-SHA256 anonim kod üretimi, 6 katmanlı PII maskeleme motoru ve KVKK denetim raporu.</td></tr>
    <tr><td><code>ml/audio_features.py</code></td><td>RAM-içi <code>librosa</code> 23 akustik biyobelirteç çıkarıcı, açıklanabilir gösterge üretici ve demo WAV sentezleyici.</td></tr>
    <tr><td><code>ml/dataset_builder.py</code></td><td>1.800 örneklik sıfır şablon sızıntılı (disjoint) Türkçe ortaokul/LGS sınav kaygısı metin + akustik veri seti oluşturucu.</td></tr>
    <tr><td><code>ml/ollama_engine.py</code></td><td>%100 çevrimdışı yerel Ollama (<code>127.0.0.1:11434</code>, <code>qwen2.5:1.5b</code>) bağlamsal Türkçe LGS analiz ve 10–14 yaş destek mesajı motoru.</td></tr>
    <tr><td><code>ml/analyzer.py</code></td><td>Çok modlu analiz motoru (Yerel ML + Ollama hibrit), 4 psikometrik alt boyut puanlayıcı, XAI kelime katkısı, kriz katmanı ve EWMA önceliklendirici.</td></tr>
    <tr><td><code>backend/database.py</code></td><td>Sıfır-PII ve sıfır-ham-ses (<code>CHECK raw_audio_stored = 0</code>) SQLite veritabanı katmanı ve KVKK Md. 7 silme işlemi.</td></tr>
    <tr><td><code>backend/main.py</code></td><td>FastAPI REST API sunucusu, statik web arayüzü dağıtımı ve ilk açılışta 30 anonim profillik okul kohortu yüklemesi.</td></tr>
    <tr><td><code>frontend/index.html, styles.css, app.js</code></td><td>3 sekmeli web arayüzü: Öğrenci Günlüğü &amp; Canlı WAV Ses Kaydı, Rehberlik Triyaj Paneli (SVG EWMA grafiği), KVKK &amp; Bulgular.</td></tr>
    <tr><td><code>notebooks/sinav_kaygisi_colab_egitim.ipynb</code></td><td>Google Colab NVIDIA L4 GPU üzerinde çalıştırılmış 16 hücrelik eksiksiz BERTurk + ablasyon + simülasyon not defteri.</td></tr>
    <tr><td><code>tubitak_2204a/</code></td><td>Resmi 2204-A Word/Markdown proje raporu, 198 kelimelik Özet, Veli Onam &amp; KVKK metni, Poster içeriği ve Jüri Q&amp;A rehberi.</td></tr>
    <tr><td><code>tests/test_system.py</code></td><td>7/7 geçen Pytest otomatik doğrulama paketi (PII, sıfır sızıntı, akustik, EWMA, kriz katmanı, uçtan uca API &amp; silme).</td></tr>
  </tbody>
</table>

<h2 class="sub">6.2. FastAPI REST API Uç Noktaları</h2>
<table>
  <thead><tr><th style="width:10%;">Metot</th><th style="width:36%;">Uç Nokta (Endpoint)</th><th>İşlevi</th></tr></thead>
  <tbody>
    <tr><td><code>GET</code></td><td><code>/api/health</code></td><td>Sunucu, yerel ML modeli, sıfır-ham-ses ve Colab sonuçları durum kontrolü.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/student/register</code></td><td>KVKK açık rıza kontrolüyle yeni tek yönlü <code>OGR-XX-XXXXXX</code> anonim kodu üretir.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/analyze/text</code></td><td>Yalnızca metin günlüğünü PII maskeleyip NLP + XAI ile analiz eder.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/analyze/multimodal</code></td><td>Metin + mikrofon WAV sesini RAM'de çok modlu füzyonla analiz eder (ham ses saklamaz).</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/analyze/demo-voice</code></td><td>Mikrofonsuz jüri demosu için sentetik stres sesini <code>librosa</code> ile gerçek zamanlı analiz eder.</td></tr>
    <tr><td><code>GET</code></td><td><code>/api/counselor/queue</code></td><td>Sınıf/öncelik filtreli EWMA risk kuyruğunu, okul KPI'larını ve sınıf ısı özetini döndürür.</td></tr>
    <tr><td><code>GET</code></td><td><code>/api/counselor/student/{{anon_id}}</code></td><td>Tek anonim öğrencinin boylamsal zaman serisini, alt boyutlarını, XAI ve akustik özetini verir.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/counselor/student/{{anon_id}}/action</code></td><td>Rehber öğretmenin görüşme planlama/takip müdahale kaydını işler.</td></tr>
    <tr><td><code>GET</code></td><td><code>/api/kvkk/audit</code></td><td>Canlı veritabanı şema kontrolü (<code>raw_audio_files_stored=0</code>, <code>identity_columns=[]</code>) döndürür.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/kvkk/test-pii</code></td><td>Girilen örnek metindeki kişisel verileri anlık maskeleyip jüriye gösterir.</td></tr>
    <tr><td><code>DELETE</code></td><td><code>/api/kvkk/student/{{anon_id}}</code></td><td>KVKK Md. 7 gereği anonim koda ait tüm kayıtları kalıcı olarak siler.</td></tr>
    <tr><td><code>GET</code></td><td><code>/api/ollama/status</code></td><td>Yerel Ollama (<code>127.0.0.1:11434</code>) servis ve kurulu Türkçe model durumunu döndürür.</td></tr>
    <tr><td><code>GET</code></td><td><code>/api/model/metrics</code></td><td>Yerel model ve Google Colab L4 GPU BERTurk/ablasyon/simülasyon metriklerini sunar.</td></tr>
  </tbody>
</table>

<!-- BÖLÜM 7 -->
<h1 class="sec page-break">7. Kurulum, Çalıştırma ve Adım Adım Kullanım Kılavuzu</h1>

<h2 class="sub">7.1. Tek Tıkla Otomatik Kurulum (<code>RehberNabiz_Setup.exe</code>)</h2>
<p>
  GitHub Releases sayfasında paylaşılan derlenmiş <strong><code>RehberNabiz_Setup.exe</code></strong> kurulum sihirbazı,
  hedef Windows 10/11 bilgisayarda Python kurulu olmasa dahi tüm gerekli bileşenleri otomatik indirip kurar:
</p>
<ol>
  <li><code>RehberNabiz_Setup.exe</code> dosyasını çalıştırın ve kurulum klasörünü onaylayın (varsayılan: <code>%LOCALAPPDATA%\\RehberNabiz</code>).</li>
  <li>Kurulum sihirbazı gömülü proje dosyalarını çıkarır; <code>uv</code> ve izole <strong>Python 3.12</strong> sanal ortamını (<code>.venv</code>) otomatik kurup <code>requirements.txt</code> kütüphanelerini indirir.</li>
  <li>Seçiliyse <strong>yerel Ollama AI motorunu ve hafif Türkçe <code>qwen2.5:1.5b</code> modelini (~1 GB)</strong> otomatik indirip kurar; böylece sistem internetsiz okul ağında da bağlamsal yapay zeka ile çalışır.</li>
  <li>Yerel çok modlu yapay zeka paketi (<code>sket_multimodal_bundle.joblib</code>) ve 30 anonim ortaokul profillik demo veritabanı hazırlanır; Masaüstüne <strong>RehberNabız</strong> kısayolu eklenir.</li>
  <li>Kurulum tamamlandığında sunucu <strong>okul yerel ağında (<code>0.0.0.0:8000</code> — bulutsuz/çevrimdışı)</strong> otomatik başlar ve tarayıcınızda <code>http://127.0.0.1:8000</code> açılır.</li>
</ol>

<h2 class="sub">7.2. Manuel Kurulum (Geliştiriciler İçin)</h2>
<pre>git clone https://github.com/Deniz1357911/sinav-kaygisi-tespit-2204a.git
cd sinav-kaygisi-tespit-2204a
uv venv --python 3.12 .venv
uv pip install --python .venv\\Scripts\\python.exe -r requirements.txt
.\\.venv\\Scripts\\pytest.exe -v
.\\start_app.bat</pre>

<h2 class="sub">7.3. Arayüz Kullanım Adımları</h2>
<div class="grid-2">
  <div class="mini-card">
    <strong>1) Öğrenci Günlüğü &amp; Ses Sekmesi</strong>
    <ol>
      <li>Sınıf seçin, <em>Yeni Kod Üret</em> ile anonim kod alın ve KVKK rıza kutusunu onaylayın.</li>
      <li>Günlük metninizi yazın (veya hızlı test senaryolarından birini seçin).</li>
      <li>İsteğe bağlı olarak <em>Mikrofonla Kaydet</em> veya mikrofonsuz <em>Sakin/Gergin/Yüksek Stres Sesi</em> butonlarından birini seçip <strong>Analiz Et ve Anonim Gönder</strong>'e basın.</li>
      <li>Sağ panelde destekleyici geri bildirimi, 4 alt boyutu, PII maskelemeyi ve XAI etiketlerini görün.</li>
    </ol>
  </div>
  <div class="mini-card">
    <strong>2) Rehberlik Paneli &amp; 3) KVKK Sekmesi</strong>
    <ol>
      <li>Üst KPI kartlarından yüksek öncelikli profilleri ve EWMA ile ayıklanan tek günlük sıçramaları inceleyin.</li>
      <li>Kuyruktan herhangi bir anonim koda tıklayarak 14 günlük SVG EWMA grafiğini, alt boyutları ve XAI kelimelerini görüntüleyin.</li>
      <li>Görüşme planlama/takip notu kaydedin veya <em>KVKK Md. 7</em> butonuyla profili tek tıkla silin.</li>
      <li><strong>KVKK &amp; Bilimsel Bulgular</strong> sekmesinde canlı PII maskeleme testi yapın ve Colab L4 GPU tablosunu inceleyin.</li>
    </ol>
  </div>
</div>

<div class="callout callout-warn">
  <strong>Etik ve Klinik Sorumluluk Sınırı:</strong> RehberNabız (SKET-AI) bir tıbbi/psikiyatrik tanı aracı değildir.
  Elde edilen kaygı skorları ve öncelik sıralaması yalnızca okul rehber öğretmenine erken görüşme planlamasında
  bilimsel karar desteği sunar. Okul içi gerçek öğrenci pilotu için MEB Araştırma İzni, Etik Kurul Onayı ve
  Veli Bilgilendirilmiş Onam Formu'nun alınması zorunludur.
</div>

</body>
</html>
"""


def find_browser() -> Path:
    for p in CHROME_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("PDF üretimi için Chrome veya Edge bulunamadı.")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(COLAB_JSON.read_text(encoding="utf-8"))
    html = build_html(data)
    HTML_OUT.write_text(html, encoding="utf-8")

    browser = find_browser()
    file_url = HTML_OUT.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={PDF_OUT}",
        "--no-pdf-header-footer",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_OUT.exists():
        raise RuntimeError(f"PDF oluşturma başarısız: {res.stderr}")
    # Geçici HTML dosyasını temizle
    HTML_OUT.unlink(missing_ok=True)
    print(f"PDF_BUILT_OK | {PDF_OUT} | {PDF_OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
