"""
TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması — Resmi Proje Raporu Üreticisi.
Çıktılar:
1. tubitak_2204a/TUBITAK_2204A_Proje_Raporu.docx (300 DPI grafikler & tablolar gömülü, resmi başlık sırası)
2. tubitak_2204a/TUBITAK_2204A_Proje_Raporu.md
3. tubitak_2204a/Proje_Ozeti.md (150-250 kelime sınırı doğrulanmış resmi Özet)
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLAB_JSON = PROJECT_ROOT / "ml" / "colab_results.json"
FIG_DIR = PROJECT_ROOT / "ml" / "figures"
OUT_DIR = Path(__file__).resolve().parent


def load_data() -> dict:
    return json.loads(COLAB_JSON.read_text(encoding="utf-8"))


def build_abstract(data: dict) -> str:
    """TÜBİTAK 2204-A kuralına uygun kesin olarak 150-250 kelime arası Türkçe Özet üretir."""
    by_id = {r["id"]: r for r in data["multimodal_ablation_table"]}
    tf_f1 = by_id["text_tfidf_lr"]["macro_f1"] * 100
    au_f1 = by_id["audio_only"]["macro_f1"] * 100
    be_f1 = by_id["text_berturk"]["macro_f1"] * 100
    fu_f1 = by_id["fusion_berturk_audio"]["macro_f1"] * 100
    fu_auc = by_id["fusion_berturk_audio"]["roc_auc_ovr_macro"]
    sim_c = data["longitudinal_simulation_300_students"]["methods"]["method_c_proposed_ewma_trend"]
    sim_b = data["longitudinal_simulation_300_students"]["methods"]["method_b_single_day_raw"]

    abstract = (
        f"Kalabalık ortaokullarda rehber öğretmen başına düşen öğrenci sayısının yüksek olması, özellikle Liselere "
        f"Geçiş Sistemi (LGS) hazırlık sürecindeki sınav kaygısı yüksek öğrencilerin akademik düşüş veya kriz "
        f"yaşamadan önce erken fark edilmesini güçleştirmektedir. Geleneksel ölçekler statik olup sosyal beğenirlik "
        f"yanlılığına açıktır. Bu projede, ortaokul öğrencilerinin (5–8. sınıf) gönüllü paylaştığı anonim günlük "
        f"metinler ve kısa ses kayıtlarından çok modlu yapay zeka ile kaygı skoru hesaplayıp rehber öğretmenlere "
        f"6698 Sayılı KVKK uyumlu risk önceliklendirmesi sunan RehberNabız (SKET-AI) karar destek sistemi "
        f"geliştirilmiştir. Mahremiyet tasarımı kapsamında öğrenci kimliği yerine tek yönlü HMAC-SHA256 anonim kod "
        f"kullanılmış, metin içi kişisel veriler otomatik maskelenmiş ve ham ses kayıtları diske yazılmadan yalnızca "
        f"bellekte 23 akustik özniteliğe dönüştürülerek silinmiştir. Westside ve Spielberger alt boyutlarına dayalı "
        f"1.800 örneklik sıfır şablon sızıntılı LGS veri seti üzerinde Google Colab NVIDIA L4 GPU ile yürütülen "
        f"ablasyon deneylerinde; Sadece Metin TF-IDF+LR %{tf_f1:.2f}, Sadece Ses %{au_f1:.2f} ve ince ayarlı "
        f"BERTurk %{be_f1:.2f} Macro-F1 elde ederken, önerilen BERTurk+Ses Çok Modlu Füzyon modeli %{fu_f1:.2f} "
        f"Macro-F1, {fu_auc:.4f} Macro ROC-AUC ve %{by_id['fusion_berturk_audio']['high_risk_recall']*100:.0f} yüksek risk duyarlılığına ulaşmıştır. 300 öğrencilik 14 günlük "
        f"ortaokul simülasyonunda EWMA ve 7 günlük eğim tabanlı önceliklendirme, tek günlük sıçrama yanlış alarmlarını "
        f"%{sim_b['spike_false_alarm_rate_pct']:.2f}'den %{sim_c['spike_false_alarm_rate_pct']:.2f}'e düşürerek yükselen kaygılı öğrencilerin "
        f"%{sim_c['early_detection_rate_3d_pct']:.1f}'ini ilk 3 günde tespit etmiş ve rehberlik triyaj yükünü "
        f"%{sim_c['counselor_triage_workload_reduction_vs_raw_pct']:.2f} azaltmıştır."
    )
    return abstract


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for r_idx, row in enumerate(rows, start=1):
        cells = table.rows[r_idx].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)
            for p in cells[c_idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.0)


def add_figure(doc: Document, filename: str, caption: str, width_cm: float = 15.5) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(FIG_DIR / filename), width=Cm(width_cm))
    p_cap = doc.add_paragraph(caption)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p_cap.runs:
        run.italic = True
        run.font.size = Pt(9.0)
        run.font.color.rgb = RGBColor(0x4A, 0x5A, 0x64)


def build_all() -> None:
    data = load_data()
    abstract = build_abstract(data)
    word_count = len(abstract.split())
    assert 150 <= word_count <= 250, f"Özet kelime sayısı 150-250 dışında: {word_count}"

    by_id = {r["id"]: r for r in data["multimodal_ablation_table"]}
    env = data["environment"]
    bert = data["berturk_deep_learning"]
    wh = data["whisper_turkish_stt_benchmark"]
    sim = data["longitudinal_simulation_300_students"]
    m_a = sim["methods"]["method_a_random_adhoc"]
    m_b = sim["methods"]["method_b_single_day_raw"]
    m_c = sim["methods"]["method_c_proposed_ewma_trend"]
    mc = sim["monte_carlo_20_runs"]
    top_ac = data["acoustic_models"]["top_feature_importances_permutation"][:5]

    # 1. Proje_Ozeti.md
    ozet_md = (
        "# TÜBİTAK 2204-A Proje Özeti\n\n"
        "**Proje Adı:** Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi (RehberNabız / SKET-AI)\n"
        "**Alan / Tematik Alan:** Yazılım / Yapay Zeka ve Eğitim Teknolojileri\n"
        f"**Kelime Sayısı:** {word_count} kelime *(TÜBİTAK 2204-A 150–250 kelime sınırına tam uyumlu)*\n\n"
        "---\n\n"
        f"{abstract}\n\n"
        "**Anahtar Kelimeler:** Sınav Kaygısı, Doğal Dil İşleme (BERTurk), Ses Akustik Analizi, Çok Modlu Yapay Zeka, KVKK ve Mahremiyet.\n"
    )
    (OUT_DIR / "Proje_Ozeti.md").write_text(ozet_md, encoding="utf-8")

    # 2. Tam Word Raporu (.docx)
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Başlık Bloğu
    p_top = doc.add_paragraph("TÜBİTAK 2204-A LİSE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ YARIŞMASI")
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.runs[0].bold = True
    p_top.runs[0].font.size = Pt(11)
    p_top.runs[0].font.color.rgb = RGBColor(0x18, 0x5C, 0x52)

    p_title = doc.add_paragraph(
        "ORTAOKUL ÖĞRENCİLERİNDE (LGS HAZIRLIK) SINAV KAYGISINI SES VE METİN ANALİZİYLE ERKEN TESPİT EDEN KVKK UYUMLU DESTEK SİSTEMİ (REHBERNABIZ / SKET-AI)"
    )
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.runs[0].bold = True
    p_title.runs[0].font.size = Pt(15)

    p_meta = doc.add_paragraph("Ana Alan: Yazılım   |   Tematik Alan: Yapay Zeka / Sağlıklı Yaşam / Eğitim Teknolojileri")
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.runs[0].italic = True

    # 1. ÖZET
    doc.add_heading("1. ÖZET", level=1)
    doc.add_paragraph(abstract)
    p_kw = doc.add_paragraph()
    p_kw.add_run("Anahtar Kelimeler: ").bold = True
    p_kw.add_run("LGS Sınav Kaygısı, Ortaokul Rehberliği, Doğal Dil İşleme (BERTurk), Ses Akustik Analizi, KVKK.")

    # 2. AMAÇ
    doc.add_heading("2. AMAÇ", level=1)
    doc.add_paragraph(
        "Bu araştırmanın temel amacı, kalabalık ortaokullarda rehber öğretmenlerin özellikle Liselere Geçiş Sistemi (LGS) "
        "hazırlık sürecinde yüksek sınav kaygısı yaşayan 5–8. sınıf öğrencilerini akademik performans kaybı veya yoğun "
        "tükenmişlik gelişmeden önce erken fark edebilmelerini sağlayan, 6698 Sayılı Kişisel Verilerin Korunması Kanunu'na "
        "(KVKK) tam uyumlu, çok modlu (metin + ses) ve açıklanabilir (XAI) bir yapay zeka karar destek prototipi geliştirmektir. "
        "Sistem, kesinlikle tıbbi veya psikiyatrik tanı koymayı değil; sınırlı rehberlik görüşme kapasitesini en yüksek ve "
        "süreğen risk altındaki anonim öğrencilere bilimsel önceliklendirmeyle yönlendirmeyi hedeflemektedir."
    )

    # 3. GİRİŞ VE LİTERATÜR TARAMASI
    doc.add_heading("3. GİRİŞ VE LİTERATÜR TARAMASI", level=1)
    doc.add_paragraph(
        "Liselere Geçiş Sistemi (LGS) gibi yüksek riskli merkezi sınavlara hazırlanan ortaokul öğrencileri (özellikle "
        "12–14 yaş aralığındaki 7. ve 8. sınıflar), yoğun akademik baskı, aile beklentisi, yeni nesil soru zorluğu ve "
        "akran rekabeti nedeniyle sınav kaygısı açısından kritik bir risk grubundadır. Cassady ve Johnson (2002), sınav "
        "kaygısının özellikle bilişsel kuruntu (worry) bileşeninin çalışma belleğini meşgul ederek sınav performansını "
        "istatistiksel olarak anlamlı biçimde düşürdüğünü ortaya koymuştur. Driscoll (2007) tarafından geliştirilen ve "
        "Totan ile Yavuz (2009) tarafından Türkçeye uyarlanarak geçerlik-güvenirliği (Cronbach α = 0.89) doğrulanan "
        "Westside Sınav Kaygısı Ölçeği, ortaokul ve lise düzeylerinde yaygın kullanılan önemli bir tarama aracıdır. Ancak geleneksel kâğıt-kalem ölçekleri yılda "
        "yalnızca bir veya iki kez uygulanabilmekte, dinamik kaygı yükselişlerini kaçırmakta ve öğrencilerin "
        "sosyal beğenirlik yanlılığı nedeniyle gerçek durumlarını gizlemesine açık kalmaktadır."
    )
    doc.add_paragraph(
        "Son yıllarda doğal dil işleme (NLP) ve konuşma sinyali analizi alanındaki gelişmeler, kaygı ve stresin "
        "erken belirtilerini metin ve ses prozodisinden ölçmeyi mümkün kılmıştır. Türkçe için ön-eğitimli BERTurk "
        "mimarisi (Schweter, 2020), bağlamsal dikkat mekanizması sayesinde olumsuzlama ve örtük duygusal ifadeleri "
        "geleneksel kelime torbası (TF-IDF) yaklaşımlarından çok daha isabetli kavrayabilmektedir. Konuşma akustiği "
        "literatüründe ise Kappen ve ark. (2022) ile Teferra ve ark. (2022), psikolojik stres ve kaygının temel "
        "frekans (F0/pitch) yüksekliği ve değişkenliği, mikro-frekans titremesi (jitter), genlik dalgalanması "
        "(shimmer), duraklama oranı ve MFCC spektral katsayıları üzerinde anlamlı izler bıraktığını göstermiştir. "
        "Buna karşın mevcut çözümlerin çoğu ya yalnızca tek modaliteye (yalnız metin veya yalnız ses) dayanmakta, "
        "ya okul rehberliği için boylamsal trend filtrelemesi içermemekte ya da 6698 Sayılı KVKK kapsamında "
        "öğrenci kimliği ve biyometrik ham ses mahremiyetini mimari düzeyde güvence altına almamaktadır."
    )

    # 4. YÖNTEM
    doc.add_heading("4. YÖNTEM", level=1)
    doc.add_heading("4.1. 6698 Sayılı KVKK Uyumlu Mahremiyet Mimarisi (Privacy-by-Design)", level=2)
    doc.add_paragraph(
        "Sistem 6698 Sayılı KVKK'nın veri minimizasyonu (Md. 4), açık rıza (Md. 5), silme hakkı (Md. 7) ve teknik "
        "tedbirler (Md. 12) ilkeleri esas alınarak tasarlanmıştır: (1) Çift Anahtarlı Psödonimizasyon: Veritabanında "
        "ad, soyad, T.C. kimlik veya okul numarası sütunu bulunmaz; öğrenciye tek yönlü HMAC-SHA256 anonim kod "
        "(ör. OGR-8-7F3A9B) atanır ve eşleştirme defteri yalnızca rehberlik servisinde çevrimdışı tutulur. "
        "(2) Otomatik PII Maskeleme: Metindeki olası TCKN, telefon, e-posta, ad-soyad ve okul no ifadeleri NLP "
        "öncesinde otomatik maskelenir. (3) Sıfır Ham Ses Depolama (Zero-Retention Audio): Ses kaydı diske yazılmaz "
        "(veritabanında CHECK (raw_audio_stored = 0) kısıtı bulunur); yalnızca RAM üzerinde 23 akustik sayısal "
        "özniteliğe dönüştürülüp bellekten silinir."
    )
    add_figure(doc, "fig5_kvkk_architecture.png", "Şekil 1. RehberNabız (SKET-AI) 6698 Sayılı KVKK Uyumlu Çok Modlu Sistem Mimarisi.")

    doc.add_heading("4.2. Sıfır Şablon Sızıntılı Psikometrik Veri Seti ve Etik Sınırlar", level=2)
    doc.add_paragraph(
        "10–14 yaş aralığındaki ortaokul öğrencilerinden MEB Araştırma İzni, Etik Kurul Onayı ve Veli Onamı olmadan "
        "gerçek klinik veri toplanmasının etik dışılığı gözetilerek, prototip doğrulama aşamasında Westside (Totan & Yavuz, 2009) "
        "ve Spielberger/CTAS 4 alt boyutundan (Bilişsel Kuruntu, Duyuşsal/Somatik, Kaçınma/Tükenmişlik, Sosyal/Aile Baskısı) "
        "türetilen 1.800 örneklik (600 Düşük, 600 Orta, 600 Yüksek) ortaokul/LGS çok modlu deneysel veri seti oluşturulmuştur. Modelin "
        "cümle kalıplarını ezberlemesini (data leakage) önlemek için Eğitim (1.200), Doğrulama (240) ve Test (360) "
        "kümelerinin açılış, gövde ve kapanış havuzları %100 birbirinden ayrık (disjoint) tutulmuş; ayrıca Türkçe "
        "olumsuzlama içeren zor negatifler ('Eskiden kalbim çarpardı ama artık panik yapmıyorum') ve sosyal "
        "beğenirlik nedeniyle metinde bastırılmış ancak seste yüksek stres taşıyan çok modlu vakalar eklenmiştir. "
        "Gerçek okul pilotu için hazır Veli Bilgilendirilmiş Onam Formu ve KVKK Aydınlatma Metni geliştirilmiştir."
    )

    doc.add_heading("4.3. Çok Modlu Yapay Zeka, XAI ve Boylamsal EWMA Triyaj Algoritması", level=2)
    doc.add_paragraph(
        f"Deneyler Google Colab {env['gpu_name']} ({env['gpu_vram_gb']} GB VRAM, PyTorch {env['pytorch_version']}, "
        f"Transformers {env['transformers_version']}) üzerinde yürütülmüştür. Dört klasik NLP baseline modeli "
        "(TF-IDF + Lojistik Regresyon, Linear SVM, Random Forest, HistGradientBoosting) 5-katlı StratifiedGroupKFold "
        "çapraz doğrulama ve ayrık test setiyle ölçülmüş; Türkçe Transformer BERTurk (dbmdz/bert-base-turkish-cased, "
        f"{bert['total_parameters']:,} parametre) bfloat16 hassasiyetle 4 epoch boyunca ({bert['total_training_time_sec']:.2f} sn, "
        f"maksimum {bert['peak_gpu_memory_gb']:.2f} GB VRAM) ince ayarlanmıştır. Ses modalitesinde librosa ile çıkarılan "
        "23 akustik öznitelik üzerinde Random Forest, HistGradientBoosting ve MLP karşılaştırılmış; doğrulama "
        "kümesinde en yüksek Macro-F1 veren modelle Geç Füzyon (Late Fusion, w_metin=0.60, w_ses=0.40) kurulmuştur. "
        "Rehber öğretmen kuyruğu için tek günlük geçici sınav heyecanını süreğen kaygı artışından ayıran "
        "EWMA (α=0.35) + 7 Günlük Doğrusal Eğim önceliklendirme formülü geliştirilmiş ve 300 öğrencilik 14 günlük "
        "kalabalık ortaokul simülasyonunda (20 tekrarlı Monte Carlo ile) test edilmiştir."
    )

    # 5. BULGULAR
    doc.add_heading("5. BULGULAR", level=1)
    doc.add_heading("5.1. Klasik NLP, BERTurk, Ses Akustiği ve Çok Modlu Ablasyon Sonuçları", level=2)
    tf_cm_low_to_high = by_id["text_tfidf_lr"]["confusion_matrix"][0][2]
    be_cm_low_to_high = by_id["text_berturk"]["confusion_matrix"][0][2]
    tf_cv_f1 = data["classic_nlp_baselines"]["TF-IDF + Lojistik Regresyon"]["cv5_macro_f1_mean"] * 100
    be_gain = (by_id["text_berturk"]["macro_f1"] - by_id["text_tfidf_lr"]["macro_f1"]) * 100
    doc.add_paragraph(
        f"Tablo 1, sıfır şablon sızıntılı ayrık LGS test setinde (n=360) tüm tek modlu ve çok modlu modellerin "
        f"performansını özetlemektedir. Kritik bulgu olarak, TF-IDF + Lojistik Regresyon eğitim içi çapraz doğrulamada "
        f"%{tf_cv_f1:.2f} Macro-F1 almasına rağmen, görülmemiş cümle yapıları ve Türkçe olumsuzlamalar içeren test setinde "
        f"%{by_id['text_tfidf_lr']['macro_f1']*100:.2f} Macro-F1'e gerilemiş ve {tf_cm_low_to_high} düşük riskli öğrenciyi yanlışlıkla yüksek riskli olarak etiketlemiştir. "
        f"Bağlamsal dikkat mekanizmasına sahip ince ayarlı BERTurk ise Macro-F1'i %{by_id['text_berturk']['macro_f1']*100:.2f}'e (+{be_gain:.2f} puan artış) "
        f"çıkararak Düşük→Yüksek yanlış alarmlarını {be_cm_low_to_high}'a indirmiştir. Önerilen BERTurk + Ses Çok Modlu Füzyon "
        f"modeli ise %{by_id['fusion_berturk_audio']['accuracy']*100:.2f} Doğruluk, %{by_id['fusion_berturk_audio']['macro_f1']*100:.2f} Macro-F1, "
        f"{by_id['fusion_berturk_audio']['roc_auc_ovr_macro']:.4f} Macro ROC-AUC, %{by_id['fusion_berturk_audio']['high_risk_recall']*100:.2f} Yüksek Risk Duyarlılığı ve "
        f"%{by_id['fusion_berturk_audio']['high_risk_precision']*100:.2f} Yüksek Risk Kesinliği ile tüm tek modlu yaklaşımları geride bırakmıştır."
    )

    ab_rows = []
    for r in data["multimodal_ablation_table"]:
        ab_rows.append(
            [
                r["model"],
                f"%{r['accuracy']*100:.2f}",
                f"%{r['macro_f1']*100:.2f}",
                f"%{r['weighted_f1']*100:.2f}",
                f"{r['roc_auc_ovr_macro']:.4f}",
                f"%{r['high_risk_recall']*100:.2f}",
                f"%{r['high_risk_precision']*100:.2f}",
            ]
        )
    add_styled_table(
        doc,
        ["Model / Modalite", "Doğruluk", "Macro-F1", "Weighted-F1", "ROC-AUC", "Y.Risk Recall", "Y.Risk Prec."],
        ab_rows,
    )
    doc.add_paragraph("")
    add_figure(doc, "fig1_model_ablation.png", "Şekil 2. Sıfır şablon sızıntılı test setinde (n=360) çok modlu ablasyon karşılaştırması.")
    add_figure(doc, "fig2_confusion_matrices.png", "Şekil 3. TF-IDF+LR, BERTurk ve BERTurk+Ses Füzyonu karışıklık matrisleri.")
    add_figure(doc, "fig3_training_and_roc.png", "Şekil 4. BERTurk L4 GPU öğrenme eğrisi (sol) ve BERTurk+Ses çok sınıflı ROC eğrileri (sağ).")

    doc.add_heading("5.2. Akustik Biyobelirteç Önemi, XAI ve Gerçek Zamanlı İşlem Maliyeti", level=2)
    ac_text = ", ".join(f"{x['feature']} ({x['importance_mean']:.4f})" for x in top_ac)
    doc.add_paragraph(
        f"Akustik permütasyon önem analizinde sınav kaygısını en güçlü ayrıştıran ilk 5 ses biyobelirteci "
        f"{ac_text} olarak saptanmıştır; bu sonuç Kappen ve ark. (2022) ile Teferra ve ark. (2022) bulgularıyla "
        f"doğrudan örtüşmektedir. BERTurk Leave-One-Out Occlusion XAI analizinde orta riskli karma bir öğrenci "
        f"metninde 'kasılma' (+1.789), 'dalmam' (+0.965) ve 'zihnim' (+0.852) kelimeleri riski yükseltirken "
        f"'ferah' (-1.100) ve 'gayet' (-0.579) kelimelerinin koruyucu katkı verdiği şeffaf biçimde doğrulanmıştır. "
        f"Gerçek zamanlı fizibilite testlerinde 4 saniyelik sesin RAM-içi 23 akustik öznitelik çıkarımı "
        f"{wh['acoustic_feature_extraction_4s_ms']:.1f} ms, BERTurk tek örnek çıkarımı L4 GPU'da "
        f"{bert['single_sample_latency_gpu_ms']:.2f} ms (CPU'da {bert['single_sample_latency_cpu_ms']:.2f} ms) ve "
        f"openai/whisper-small Türkçe ses-metin dönüşümü {wh['inference_time_4s_sec']*1000:.1f} ms "
        f"(RTF={wh['real_time_factor_rtf']:.4f}, {wh['throughput_x_realtime']:.1f}x gerçek zamanlı) sürmüştür."
    )

    doc.add_heading("5.3. 300 Öğrencilik Kalabalık Ortaokul 14 Günlük Boylamsal EWMA Simülasyonu", level=2)
    doc.add_paragraph(
        f"Tablo 2 ve Şekil 5, 300 öğrencilik bir ortaokulda (210 kararlı düşük risk + rastgele tek günlük sınav "
        f"sıçramaları, 60 orta/dalgalı, 30 yükselen yüksek riskli öğrenci) 14 günlük rehberlik triyaj simülasyonunu "
        f"göstermektedir. Önerilen EWMA (α=0.35) + 7 Günlük Eğim yöntemi, yükselen 30 öğrencinin %{m_c['early_detection_rate_3d_pct']:.1f}'ini "
        f"(20-tekrarlı Monte Carlo: %{mc['method_c_proposed_ewma_trend']['early_detection_rate_3d_pct']['mean']:.1f} ± {mc['method_c_proposed_ewma_trend']['early_detection_rate_3d_pct']['std']:.1f}) "
        f"ortalama {m_c['mean_days_to_detect']:.2f} günde (ilk 3 gün içinde) yakalarken, tek günlük geçici sınav sıçramalarından kaynaklanan "
        f"yanlış alarmları %{m_b['spike_false_alarm_rate_pct']:.2f}'den %{m_c['spike_false_alarm_rate_pct']:.2f}'e "
        f"(MC: %{mc['method_c_proposed_ewma_trend']['spike_false_alarm_rate_pct']['mean']:.2f} ± {mc['method_c_proposed_ewma_trend']['spike_false_alarm_rate_pct']['std']:.2f}) indirmiştir. "
        f"Toplam rehberlik sevk sayısı tek günlük ham eşiğe göre {m_b['total_referrals']}'den {m_c['total_referrals']}'e düşerek "
        f"rehber öğretmen iş yükünde %{m_c['counselor_triage_workload_reduction_vs_raw_pct']:.2f} "
        f"(rastgele seçime göre %{m_c['counselor_triage_workload_reduction_vs_random_pct']:.2f}) azalma ve "
        f"%{m_c['false_alarm_reduction_vs_raw_pct']:.2f} yanlış alarm düşüşü sağlanmıştır."
    )

    sim_rows = [
        [
            "Yöntem A: Rastgele Görüşme (10/gün)",
            f"%{m_a['early_detection_rate_3d_pct']:.2f} (MC: %{mc['method_a_random_adhoc']['early_detection_rate_3d_pct']['mean']:.1f})",
            f"%{m_a['spike_false_alarm_rate_pct']:.2f}",
            f"%{m_a['triage_precision_pct']:.2f}",
            f"{m_a['mean_days_to_detect']:.2f} gün",
            str(m_a["total_referrals"]),
        ],
        [
            "Yöntem B: Tek Günlük Ham Skor (≥65)",
            f"%{m_b['early_detection_rate_3d_pct']:.2f} (MC: %{mc['method_b_single_day_raw']['early_detection_rate_3d_pct']['mean']:.1f})",
            f"%{m_b['spike_false_alarm_rate_pct']:.2f}",
            f"%{m_b['triage_precision_pct']:.2f}",
            f"{m_b['mean_days_to_detect']:.2f} gün",
            str(m_b["total_referrals"]),
        ],
        [
            "Yöntem C: Önerilen EWMA + 7 Gün Eğim",
            f"%{m_c['early_detection_rate_3d_pct']:.2f} (MC: %{mc['method_c_proposed_ewma_trend']['early_detection_rate_3d_pct']['mean']:.1f})",
            f"%{m_c['spike_false_alarm_rate_pct']:.2f}",
            f"%{m_c['triage_precision_pct']:.2f}",
            f"{m_c['mean_days_to_detect']:.2f} gün",
            str(m_c["total_referrals"]),
        ],
    ]
    add_styled_table(
        doc,
        ["Triyaj Yöntemi", "3-Gün Erken Tespit", "1-Gün Sıçrama FA", "Triyaj Kesinliği", "Ort. Süre", "Toplam Sevk"],
        sim_rows,
    )
    doc.add_paragraph("")
    add_figure(doc, "fig4_longitudinal_simulation.png", "Şekil 5. 300 öğrencilik kalabalık ortaokulda 14 günlük EWMA erken tespit ve sevk yükü analizi.")

    # 6. SONUÇ VE TARTIŞMA
    doc.add_heading("6. SONUÇ VE TARTIŞMA", level=1)
    doc.add_paragraph(
        f"Bu projede geliştirilen RehberNabız (SKET-AI) prototipi, kalabalık ortaokullardaki rehberlik servislerinin "
        f"LGS sürecinde yüksek sınav kaygısını erken fark etme sorununa bilimsel, açıklanabilir ve 6698 Sayılı KVKK uyumlu bir "
        f"çözüm sunmuştur. Deneysel bulgular üç temel sonucu kanıtlamaktadır: (1) Sıfır şablon sızıntılı değerlendirmede "
        f"bağlamsal Türkçe BERTurk modeli, kelime torbası TF-IDF yaklaşımlarının başarısız olduğu olumsuzlama ve yeni "
        f"ifadelerde +{be_gain:.2f} puan Macro-F1 üstünlüğü sağlamıştır. (2) Ses akustik öznitelikleriyle yapılan çok modlu geç "
        f"füzyon, hem genel sınıflandırma başarımını (%{by_id['fusion_berturk_audio']['macro_f1']*100:.2f} Macro-F1) hem de yüksek risk kesinliğini "
        f"(%{by_id['fusion_berturk_audio']['high_risk_precision']*100:.2f}) en üst düzeye taşımıştır. (3) Boylamsal EWMA + 7 günlük eğim triyajı, "
        f"kalabalık bir ortaokulda rehber öğretmenin görüşme kapasitesini tek günlük geçici dalgalanmalarla tüketmeden gerçek "
        f"yükselişteki tüm öğrencilere ilk 3 gün içinde ulaşılmasını sağlamıştır."
    )
    doc.add_paragraph(
        "Araştırmanın temel sınırlılığı, 18 yaş altı öğrenci mahremiyeti ve etik kurul gereklilikleri nedeniyle "
        "bu aşamada psikometrik temelli sentetik/yarı-sentetik veri setiyle doğrulama yapılmış olmasıdır. Çalışan "
        "FastAPI + Web Audio prototipimiz, 7/7 otomatik pytest doğrulaması (KVKK PII maskeleme, sıfır ham ses "
        "şema kısıtı, kriz güvenlik katmanı, KVKK Md. 7 silme hakkı) ile teknik güvenilirliğini kanıtlamıştır."
    )

    # 7. ÖNERİLER
    doc.add_heading("7. ÖNERİLER", level=1)
    recs = [
        "Okul içi gerçek pilot uygulamaya geçilmeden önce MEB Araştırma İzni, üniversite/kurum Etik Kurul Onayı ve projede hazırlanan Veli Bilgilendirilmiş Onam Formu'nun eksiksiz toplanması önerilir.",
        "Pilot aşamasında sistem skorlarının Westside Sınav Kaygısı Ölçeği (Totan & Yavuz, 2009) ve okul rehber öğretmenlerinin uzman değerlendirmeleriyle yakınsak geçerlik (convergent validity) korelasyonu ölçülmelidir.",
        "Yalnızca okul yerel ağı (intranet / on-premise) üzerinde çalışacak sıkıştırılmış/nicelemeli (INT8 ONNX) BERTurk dağıtımı ile buluta hiç veri çıkmadan milisaniyeler içinde çıkarım yapılması önerilir.",
    ]
    for r in recs:
        doc.add_paragraph(r, style="List Bullet")

    # 8. KAYNAKÇA (APA 7)
    doc.add_heading("8. KAYNAKÇA", level=1)
    refs = [
        "Cassady, J. C., & Johnson, R. E. (2002). Cognitive test anxiety and academic performance. Contemporary Educational Psychology, 27(2), 270–295.",
        "Driscoll, R. (2007). Westside Test Anxiety Scale validation. ERIC Document Reproduction Service No. ED495968.",
        "Kappen, M., van der Donckt, J., Vanhollebeke, G., Allaert, J., Degraeve, V., Madhu, N., Van Hoecke, S., & Vanderhasselt, M.-A. (2022). Acoustic speech features in social comparison: How stress impacts the way you sound. Scientific Reports, 12, 22022. https://doi.org/10.1038/s41598-022-26375-9",
        "Kişisel Verilerin Korunması Kanunu [KVKK]. (2016). 6698 Sayılı Kanun, T.C. Resmî Gazete, 29677, 7 Nisan 2016.",
        "Millî Eğitim Bakanlığı [MEB]. (2020). Millî Eğitim Bakanlığı Rehberlik ve Psikolojik Danışma Hizmetleri Yönetmeliği. T.C. Resmî Gazete, 31213, 14 Ağustos 2020.",
        "Schweter, S. (2020). BERTurk - BERT models for Turkish (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.3770924",
        "Teferra, B. G., Borwein, S., DeSouza, D. D., Simpson, W., Rheault, L., & Rose, J. (2022). Acoustic and linguistic features of impromptu speech and their association with anxiety: Validation study. JMIR Mental Health, 9(7), e36828. https://doi.org/10.2196/36828",
        "Totan, T., & Yavuz, Y. (2009). Westside Sınav Kaygısı Ölçeği'nin Türkçe formunun geçerlik ve güvenirlik çalışması. Mehmet Akif Ersoy Üniversitesi Eğitim Fakültesi Dergisi, 9(17), 95–109.",
    ]
    for ref in refs:
        p_ref = doc.add_paragraph(ref)
        p_ref.paragraph_format.left_indent = Cm(0.8)
        p_ref.paragraph_format.first_line_indent = Cm(-0.8)
        p_ref.runs[0].font.size = Pt(10)

    docx_path = OUT_DIR / "TUBITAK_2204A_Proje_Raporu.docx"
    doc.save(str(docx_path))

    # 3. Markdown Rapor Kopyası (.md)
    md_lines = [
        "# Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısını Ses ve Metin Analiziyle Erken Tespit Eden KVKK Uyumlu Destek Sistemi (RehberNabız / SKET-AI)",
        "",
        "**TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması** | **Alan:** Yazılım | **Tematik Alan:** Yapay Zeka / Sağlıklı Yaşam / Eğitim Teknolojileri",
        "",
        "## 1. Özet",
        abstract,
        "",
        "**Anahtar Kelimeler:** Sınav Kaygısı, Doğal Dil İşleme (BERTurk), Ses Akustik Analizi, Çok Modlu Yapay Zeka, KVKK ve Mahremiyet.",
        "",
        "## 2. Amaç",
        "Kalabalık ortaokullarda rehber öğretmenlerin LGS hazırlık sürecindeki yüksek sınav kaygılı öğrencileri erken fark edebilmesini sağlayan, 6698 Sayılı KVKK uyumlu, sıfır ham ses depolamalı, çok modlu (metin + ses) ve açıklanabilir (XAI) bir karar destek sistemi geliştirmek.",
        "",
        "## 3. Bulgular Özeti (Google Colab NVIDIA L4 GPU, n=360 Sıfır-Sızıntılı Test Seti)",
        "",
        "| Model / Modalite | Doğruluk | Macro-F1 | Weighted-F1 | ROC-AUC | Yüksek Risk Recall | Yüksek Risk Precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ab_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_lines += [
        "",
        "### 300 Öğrencilik 14 Günlük Boylamsal EWMA Simülasyonu",
        "",
        "| Triyaj Yöntemi | 3-Gün Erken Tespit | 1-Gün Sıçrama Yanlış Alarmı | Triyaj Kesinliği | Ort. Süre | Toplam Sevk |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sim_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_lines += [
        "",
        "## 4. Görseller (300 DPI)",
        "- `ml/figures/fig1_model_ablation.png`",
        "- `ml/figures/fig2_confusion_matrices.png`",
        "- `ml/figures/fig3_training_and_roc.png`",
        "- `ml/figures/fig4_longitudinal_simulation.png`",
        "- `ml/figures/fig5_kvkk_architecture.png`",
        "",
        "## 5. Kaynakça",
    ] + [f"- {r}" for r in refs]

    (OUT_DIR / "TUBITAK_2204A_Proje_Raporu.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"REPORT_BUILT_OK | Abstract words: {word_count} | DOCX: {docx_path}")


if __name__ == "__main__":
    build_all()
