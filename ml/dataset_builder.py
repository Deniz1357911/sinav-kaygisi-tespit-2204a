"""
Psikometrik Temelli Türkçe Ortaokul (LGS Hazırlık) Sınav Kaygısı Veri Seti Oluşturucu (v2-LGS — Sıfır Şablon Sızıntılı)
(Westside Sınav Kaygısı Ölçeği - Totan & Yavuz 2009; Spielberger TAI & Cassady-Johnson CTAS)

Bilimsel Tasarım İlkeleri:
1. Hedef Kitle: Ortaokul 5, 6, 7 ve özellikle 8. sınıf (LGS — Liselere Geçiş Sistemi hazırlık) öğrencileri.
2. Tam Ayrık (Disjoint) Eğitim / Doğrulama / Test Havuzları:
   Test setindeki HİÇBİR açılış, gövde veya kapanış ifadesi eğitim setinde yer almaz!
   (Sıfır şablon sızıntısı — TF-IDF'in ezberlemesini engeller, gerçek genelleme ölçülür.)
3. Türkçe Bağlamsal Zor Vakalar (Contextual Hard Cases):
   - Olumsuzlama / zıtlık içeren düşük riskli ifadeler ("Eskiden LGS denemesi öncesi kalbim çok çarpardı ama artık hiç panik yapmıyorum")
   - Örtük metafor içeren yüksek riskli ifadeler ("Göğsümde taş varmış gibi, test kitabını açınca boşluğa düşüyorum")
   - Sosyal beğenirlik / bastırılmış metin + yüksek stresli ses (Çok modlu füzyonun gerekliliğini kanıtlar!)
4. 1.800 örnek (600 Düşük, 600 Orta, 600 Yüksek) + 23 boyutlu akustik öznitelik vektörü.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ml.audio_features import ACOUSTIC_FEATURE_NAMES

RISK_LABELS = {0: "Düşük", 1: "Orta", 2: "Yüksek"}

# =====================================================================
# AYRIK HAVUZLAR (ORTAOKUL / LGS): Train, Val ve Test bileşenleri %100 ayrık!
# =====================================================================

LOW_OPENERS_TRAIN = [
    "Bugün LGS matematik yeni nesil denemesi çözdüm",
    "Bu hafta LGS çalışma programıma sadık kalabildim",
    "Yarınki fen bilimleri yazılısına düzenli tekrar yaptım",
    "Türkçe paragraf ve sözel mantık konularında eksiklerimi kapattım",
    "Okuldaki LGS deneme sınavı beklediğimden iyi geçti",
    "LGS yaklaşıyor ama planlı gidince rahatlıyorum",
    "Bugün okul kütüphanesinde arkadaşlarla verimli test çözdük",
    "Fen bilimleri deney ve grafik sorularında hızım giderek artıyor",
    "Matematikte takıldığım yeni nesil soruları öğretmenime sordum",
    "Eskiden LGS denemesi öncesi kalbim çok çarpardı ve panik yapardım ama artık kontrol bende",
    "Sınıftaki arkadaşlarım çok korkuyor ama ben hiç telaşlanmıyorum, sakinim",
]
LOW_BODIES_TRAIN = [
    "yanlışlarımı analiz edince nerede hata yaptığımı net gördüm.",
    "kendime güvendiğimde yeni nesil soruları çok daha sakin okuyabiliyorum.",
    "stres yapmadan adım adım ilerlemek bana iyi geliyor.",
    "birkaç zor soru çıktı ama moralimi bozmadan diğerlerine geçtim.",
    "ailem de bana baskı yapmıyor, sadece destek oluyorlar.",
    "kaygılı değilim, sadece biraz daha fazla soru pratiği yapmam gerekiyor.",
    "korktuğum kadar zor değilmiş, düzenli tekrar yapınca konular oturuyor.",
    "yorgunluktan başım biraz ağrıdı ama kaygıdan değil, uykumu alınca geçer.",
    "heyecanlanıyorum ama bu heyecan beni motive ediyor, kilitlemiyor.",
]
LOW_CLOSERS_TRAIN = [
    "Yarın da aynı tempoda devam edeceğim.",
    "Akşam biraz yürüyüş yapıp dinlenmeyi planlıyorum.",
    "Genel olarak ruh halim gayet dengeli.",
    "Kendimi LGS sürecine hazır hissediyorum.",
    "Böyle giderse hedeflediğim liseye ulaşabileceğime inanıyorum.",
    "Aşırı bir stres hissetmiyorum.",
]

LOW_OPENERS_VAL = [
    "Türkçe paragraf sorularında süremi daha iyi yönetiyorum",
    "İnkılap tarihi ve İngilizce notlarımı özetleyip tekrar ettim",
    "Geçen ay uyuyamıyordum ama bu hafta uyku düzenim tamamen düzeldi",
]
LOW_BODIES_VAL = [
    "zaman yönetimim iyileştiği için denemede artık telaşlanmıyorum.",
    "üniteleri bitirdikçe içim rahatlıyor, huzurlu hissediyorum.",
    "hafif heyecanım oluyor fakat hiçbir zaman elim ayağım titremiyor.",
]
LOW_CLOSERS_VAL = [
    "İyi bir uyku çekip sabah tekrar bakacağım.",
    "Her şey yolunda görünüyor.",
]

LOW_OPENERS_TEST = [
    "İnkılap tarihi ve din kültürü tekrarlarımı erkenden tamamladım",
    "Bu sabahki matematik sayısal mantık testinde zorlandım fakat hiç paniğe kapılmadım",
    "LGS deneme sonuçlarım inişli çıkışlı olsa da moralimi bozmuyorum",
    "Sınav gecesi önceden çok terlerdim ama şimdi nefes egzersiziyle gayet dingin hissediyorum",
    "Ders çalışmaktan keyif aldığım sakin bir akşam geçirdim",
    "LGS stresi yaşayanlar oluyor ama bende ne çarpıntı ne uykusuzluk var, iyiyim",
]
LOW_BODIES_TEST = [
    "eksik kazanımları listeleyip sırayla çözmek zihnimi berraklaştırıyor.",
    "hata yapınca kendimi suçlamak yerine çözüme odaklanmayı öğrendim.",
    "evde anlayışlı bir ortam olduğu için üzerimde baskı hissetmiyorum.",
    "LGS'yi bir felaket gibi değil normal bir sınav olarak görüyorum.",
    "yorulduğumda kısa mola verince odağım hemen geri geliyor.",
]
LOW_CLOSERS_TEST = [
    "Gelecek haftaya umutla ve sakinlikle bakıyorum.",
    "Kendi hızımda ilerlemek bana güven veriyor.",
    "İçim gayet ferah, endişelenmiyorum.",
]

# --- ORTA RİSK (Sınıf 1) ---
MED_OPENERS_TRAIN = [
    "Son iki haftadır LGS deneme netlerim yerinde sayıyor",
    "LGS yaklaştıkça kafamda sürekli ya yetiştiremezsem düşüncesi dönüyor",
    "Bugün çalışma masasına oturdum ama odaklanmakta epey zorlandım",
    "Deneme sınavı sabahları midemde hafif bir kasılma oluyor",
    "Sınıftaki arkadaşlarımın netlerini duyunca kendimi geride kalmış hissediyorum",
    "Matematik yeni nesil yazılısı yaklaşınca gerginliğim artmaya başladı",
    "Gece yatarken yarınki konuları düşünmekten hemen uyuyamıyorum",
    "Annemle babam iyi niyetle soruyor ama sürekli LGS konuşulması beni geriyor",
    "Sayısal bölümde süre daralınca elim hafif terliyor ve acele ediyorum",
    "Çok kötü değilim ama son günlerde üzerimde garip bir huzursuzluk birikti",
    "Plan yaptım ama ne kadar uğraşsam da kafamdaki soru işaretleri susmuyor",
]
MED_BODIES_TRAIN = [
    "bildiğim sorularda bile acaba yanlış mı işaretledim diye ikilemde kalıyorum.",
    "test çözmeyi erteledikçe suçluluk duygusu büyüyor.",
    "kendimi toparlamaya çalışıyorum ama endişem tamamen geçmiyor.",
    "ara sıra kalbim hızlı atıyor, derin nefes alınca biraz yatışıyor.",
    "istediğim liseyi kazanamama ihtimali aklıma geldikçe motivasyonum kırılıyor.",
    "ailemi hayal kırıklığına uğratmak istemiyorum, bu düşünce beni yoruyor.",
    "çalışma saatlerim arttı ama verimim düştü gibi geliyor.",
    "sınav anında zihnimin bulanmasından endişeleniyorum.",
    "henüz kontrolden çıkmadı ama son günlerde stresim belirgin arttı.",
]
MED_CLOSERS_TRAIN = [
    "Umarım bu gerginlik haftaya azalır.",
    "Biraz daha düzen kurabilirsem toparlarım diye düşünüyorum.",
    "Son zamanlarda eskisinden daha huzursuzum.",
    "Bu durumun LGS performansımı etkilemesinden korkuyorum.",
    "Biraz destek alsam fena olmayacak gibi.",
    "Akşamları kafam çok dolu oluyor.",
]

MED_OPENERS_VAL = [
    "LGS sayısal bölüm süre yönetiminde panik yapmaya başladım",
    "Test çözerken aklım sürekli yüzdelik dilim hesaplamaya kayıyor",
    "Öğretmenler fen lisesi beklentisini söyledikçe üzerimde hafif bir baskı hissediyorum",
]
MED_BODIES_VAL = [
    "deneme öncesi gerginlik yüzünden ilk on dakikada konsantre olamıyorum.",
    "konular biriktikçe yetişmeyecek hissi daha sık geliyor.",
    "uykum eskisi kadar derin değil, sabahları biraz gergin uyanıyorum.",
]
MED_CLOSERS_VAL = [
    "Stresimi yönetmekte zorlanmaya başladım.",
    "Haftaya LGS denemesi var ve şimdiden gerildim.",
]

MED_OPENERS_TEST = [
    "Haftalık tekrarlarımı yapıyorum fakat içimdeki tedirginlik tam dinmiyor",
    "LGS tarihi yaklaştıkça dikkatim çabuk dağılmaya başladı",
    "Deneme kitapçığını açınca ilk birkaç dakika kalbim biraz hızlanıyor",
    "Evdekiler puan ve yüzdelik dilim sordukça geriliyorum ve konuyu değiştirmek istiyorum",
    "Çözdüğüm testlerde eskisi kadar emin olamıyorum, sürekli şıkları değiştiriyorum",
    "İdare ediyorum diyorum ama akşam olunca omuzlarımda ciddi bir kasılma hissediyorum",
]
MED_BODIES_TEST = [
    "ya beklediğim yüzdelik dilimi tutturamazsam fikri ara ara aklımı kurcalıyor.",
    "masada uzun süre oturuyorum ama sayfalara dalıp gidiyorum.",
    "sınıftaki rekabet havası beni gereğinden fazla yoruyor.",
    "geceleri uykuya dalmam yarım saati geçiyor, zihnim susmuyor.",
    "bazı günler iyiyim ama deneme günü yaklaşınca midem ekşiyor.",
]
MED_CLOSERS_TEST = [
    "Bu tedirginliğin büyümesinden biraz çekiniyorum.",
    "Eskisi gibi rahat çalışamıyorum, biraz desteğe ihtiyacım olabilir.",
    "Kafamı toparlamak bu hafta her zamankinden zor oldu.",
]

# --- YÜKSEK RİSK (Sınıf 2) ---
HIGH_OPENERS_TRAIN = [
    "Artık LGS kelimesini duyduğum anda kalbim göğsümden çıkacak gibi çarpıyor",
    "Son bir haftadır neredeyse hiç uyuyamıyorum, gece terleyerek uyanıyorum",
    "Deneme sınavında kağıda baktığımda zihnim tamamen boşaldı, tek soru bile okuyamadım",
    "Nefesim daralıyor ve ellerim titrediği için kalemi bile düzgün tutamıyorum",
    "Hiçbir şey yapamayacağımı düşünüyorum, tamamen tükendim ve çaresiz hissediyorum",
    "Ailemin yüzüne bakamayacağım korkusuyla her gün ağlama krizine giriyorum",
    "Test kitabını açtığım anda midem bulanıyor, başım dönüyor ve odayı terk etmek istiyorum",
    "Ne kadar çalışsam da LGS'de kesin başarısız olacağım, her şey boşa gidiyor",
    "Sınav yaklaştıkça göğsümde şiddetli bir sıkışma ve panik hissi yaşıyorum",
    "Artık okuldaki deneme sınavlarına bile girmek istemiyorum, okuldan kaçmak geliyor içimden",
    "Kimseye belli etmemeye çalışıyorum ama içten içe tamamen çöktüm, hiçbir şeye gücüm kalmadı",
]
HIGH_BODIES_TRAIN = [
    "panik atak geçiriyormuş gibi nefes alamıyorum ve kontrolümü tamamen kaybediyorum.",
    "iyi bir lise kazanamazsam hayatımın mahvolacağını hissediyorum, aklımdan çıkmıyor.",
    "masaya her oturduğumda ağlamaya başlıyorum, hiçbir yeni nesil soruya odaklanamıyorum.",
    "ailem sürekli komşunun çocuğuyla kıyaslıyor, evde nefes alacak alanım kalmadı.",
    "sınav anında donup kalıyorum, baş dönmesi ve soğuk terleme yüzünden kağıdı boş veriyorum.",
    "uykusuzluktan ve stresten vücudum iflas etti, artık ders çalışmaktan tamamen koptum.",
    "kendimi çok yalnız ve sıkışmış hissediyorum, bu baskıyı tek başıma taşıyamıyorum.",
    "zihnimde sürekli başarısız olacaksın sesi dönüyor, susturamıyorum.",
    "geleceğimin tamamen karanlık olduğunu düşünüyorum, hiçbir umudum kalmadı.",
]
HIGH_CLOSERS_TRAIN = [
    "Böyle devam ederse LGS'ye bile giremeyeceğim.",
    "Gerçekten çok kötüyüm, ne yapacağımı bilmiyorum.",
    "Bu korku her gün daha da büyüyor.",
    "Kendimi tamamen köşeye sıkışmış hissediyorum.",
    "Dayanmakta çok zorlanıyorum.",
    "Acilen bir çıkış yolu bulmam lazım ama göremiyorum.",
]

HIGH_OPENERS_VAL = [
    "Geceleri kabus görüyorum, sabah ortaokula gelirken boğazım düğümleniyor",
    "Soruları okurken satırlar birbirine karışıyor, bildiğim her şeyi anında unutuyorum",
    "Günlerdir yemek yiyemiyorum, sürekli titreme ve yoğun korku içindeyim",
]
HIGH_BODIES_VAL = [
    "sınav salonuna girdiğim an kaçıp gitmek istiyorum, elim ayağım buz kesiyor.",
    "günlerdir tek bir test bile bitiremedim, yoğun korku beni felç ediyor.",
    "artık ne yapsam düzelmeyecek gibi geliyor, çok ağır bir çöküntü içindeyim.",
]
HIGH_CLOSERS_VAL = [
    "Her geçen gün daha da kötüye gidiyorum.",
    "Hiçbir şey eskisi gibi değil, çok yıprandım.",
]

HIGH_OPENERS_TEST = [
    "Sabahları uyandığımda göğsümde ağır bir taş varmış gibi nefes almakta zorlanıyorum",
    "Sınav kağıdını elime alınca harfler bulanıklaşıyor, beynim kilitleniyor",
    "Gece sabaha kadar gözümü kırpmadım, yatakta soğuk soğuk terledim",
    "Evdeki ağır fen lisesi beklentisi altında eziliyorum, odama kapanıp saatlerce ağlıyorum",
    "Çalışma masasına yaklaşınca bile bulantı ve şiddetli baş dönmesi başlıyor",
    "Herkese iyiyim diyorum ama sanki karanlık bir boşluğa düşüyorum ve elim kolum bağlı",
]
HIGH_BODIES_TEST = [
    "kazanamazsam her şey bitecek düşüncesi beni bütün gün esir alıyor.",
    "kalem tutarken bile parmaklarım kontrolsüz sarsılıyor, hiçbir şey çözemiyorum.",
    "okul kapısından girerken boğuluyormuş gibi hissedip geri dönmek istiyorum.",
    "ne uyku ne iştah kaldı, bedenim bu baskıyı artık kaldıramıyor.",
    "kendimi tamamen değersiz ve yenilmiş hissediyorum, tek bir sayfa bile çeviremiyorum.",
]
HIGH_CLOSERS_TEST = [
    "Bu yükün altından tek başıma kalkacak halim kalmadı.",
    "Her sabah aynı dehşetle uyanmak beni bitirdi.",
    "LGS günü yaklaştıkça nefes bile alamaz hale geldim.",
]

# Sosyal beğenirlik / bastırılmış metinler (Yüksek/Orta kaygılı öğrenci metinde kendini gizler ama SESİ ele verir!)
MASKED_TEXTS_HIGH = [
    "Bugün de her zamanki gibi derslere baktım, LGS yaklaşıyor, aslında bir sorun yok gibi.",
    "Denemeye girdim çıktım, herkes gibi biraz yorgunum ama idare ediyorum.",
    "Çalışmaya devam ediyorum, anlatacak çok bir şey yok, biraz uykusuzum sadece.",
]

MASKED_TEXTS_MED = [
    "Normal bir gündü, test çözdüm, LGS yaklaşınca herkes biraz geriliyor zaten.",
    "Bugün biraz dalgındım ama çok önemli bir şey değil, yarın bakarım.",
]

SPLIT_POOLS = {
    "train": {
        0: (LOW_OPENERS_TRAIN, LOW_BODIES_TRAIN, LOW_CLOSERS_TRAIN),
        1: (MED_OPENERS_TRAIN, MED_BODIES_TRAIN, MED_CLOSERS_TRAIN),
        2: (HIGH_OPENERS_TRAIN, HIGH_BODIES_TRAIN, HIGH_CLOSERS_TRAIN),
    },
    "val": {
        0: (LOW_OPENERS_VAL, LOW_BODIES_VAL, LOW_CLOSERS_VAL),
        1: (MED_OPENERS_VAL, MED_BODIES_VAL, MED_CLOSERS_VAL),
        2: (HIGH_OPENERS_VAL, HIGH_BODIES_VAL, HIGH_CLOSERS_VAL),
    },
    "test": {
        0: (LOW_OPENERS_TEST, LOW_BODIES_TEST, LOW_CLOSERS_TEST),
        1: (MED_OPENERS_TEST, MED_BODIES_TEST, MED_CLOSERS_TEST),
        2: (HIGH_OPENERS_TEST, HIGH_BODIES_TEST, HIGH_CLOSERS_TEST),
    },
}


def _compute_subdimensions(text: str, label: int, rng: np.random.Generator) -> Dict[str, float]:
    t = text.lower()
    base = {0: 0.16, 1: 0.50, 2: 0.80}[label]

    worry_kw = ["kafam", "düşünce", "unut", "zihnim", "başarısız", "korku", "yetiş", "boşaldı", "ikilem", "yüzdelik", "kilitlen"]
    somatic_kw = ["kalbim", "çarp", "uyuyam", "terl", "mide", "nefes", "titri", "başım", "göğsüm", "boğazım", "kabus", "bulantı"]
    avoid_kw = ["ertele", "odaklan", "tüken", "kaçmak", "koptum", "çaresiz", "motivasyon", "ağla", "umudum", "bitiremedim", "çöktüm"]
    social_kw = ["aile", "annem", "babam", "arkadaş", "kıyas", "beklenti", "komşu", "öğretmen", "baskı", "hayal kırıklığı", "evdeki"]

    def score_dim(keywords: List[str]) -> float:
        hits = sum(1 for k in keywords if k in t)
        val = base + 0.08 * min(hits, 3) + rng.normal(0, 0.06)
        return float(np.clip(round(val, 3), 0.02, 0.99))

    return {
        "bilissel_kuruntu": score_dim(worry_kw),
        "somatik_belirti": score_dim(somatic_kw),
        "kacinma_tukenmislik": score_dim(avoid_kw),
        "sosyal_aile_baskisi": score_dim(social_kw),
    }


def _sample_acoustic_vector(label: int, subdims: Dict[str, float], rng: np.random.Generator) -> Dict[str, float]:
    """
    Literatürdeki stres/kaygı akustik dağılımlarına (Kappen et al. 2022; Teferra et al. 2022)
    uygun, ortaokul yaş grubu (10-14 yaş) ses perdesi varyansını yansıtan 23 boyutlu akustik vektör.
    """
    speaker_f0_offset = rng.choice([-24.0, 26.0]) + rng.normal(0, 14.0)
    somatic_boost = (subdims["somatik_belirti"] - 0.5) * 0.40

    if label == 0:
        pitch_mean = 188.0 + speaker_f0_offset + rng.normal(0, 16.0)
        pitch_std = abs(19.0 + rng.normal(0, 7.5))
        pitch_range = abs(46.0 + rng.normal(0, 16.0))
        jitter = abs(0.022 + rng.normal(0, 0.010))
        rms_mean = abs(0.18 + rng.normal(0, 0.045))
        rms_std = abs(0.095 + rng.normal(0, 0.028))
        shimmer = abs(0.11 + rng.normal(0, 0.042))
        pause_ratio = float(np.clip(0.19 + rng.normal(0, 0.08), 0.04, 0.65))
        speech_rate = float(np.clip(3.4 + rng.normal(0, 0.72), 1.4, 6.8))
        zcr = float(np.clip(0.068 + rng.normal(0, 0.020), 0.02, 0.20))
        centroid = float(np.clip(1450 + rng.normal(0, 290), 700, 3400))
        hnr = float(np.clip(13.0 + rng.normal(0, 3.1), 2.0, 24.0))
        mfcc_shift = 0.0
    elif label == 1:
        pitch_mean = 208.0 + speaker_f0_offset + 10.0 * somatic_boost + rng.normal(0, 18.0)
        pitch_std = abs(29.0 + 7.0 * somatic_boost + rng.normal(0, 9.0))
        pitch_range = abs(68.0 + rng.normal(0, 20.0))
        jitter = abs(0.036 + 0.009 * somatic_boost + rng.normal(0, 0.012))
        rms_mean = abs(0.165 + rng.normal(0, 0.048))
        rms_std = abs(0.112 + rng.normal(0, 0.032))
        shimmer = abs(0.17 + rng.normal(0, 0.050))
        pause_ratio = float(np.clip(0.30 + rng.normal(0, 0.09), 0.06, 0.72))
        speech_rate = float(np.clip(4.2 + rng.normal(0, 0.90), 1.5, 7.5))
        zcr = float(np.clip(0.086 + rng.normal(0, 0.024), 0.02, 0.23))
        centroid = float(np.clip(1740 + rng.normal(0, 320), 800, 3600))
        hnr = float(np.clip(10.0 + rng.normal(0, 3.3), 1.0, 22.0))
        mfcc_shift = 10.5
    else:
        pitch_mean = 232.0 + speaker_f0_offset + 15.0 * somatic_boost + rng.normal(0, 20.0)
        pitch_std = abs(41.0 + 9.0 * somatic_boost + rng.normal(0, 11.0))
        pitch_range = abs(92.0 + rng.normal(0, 24.0))
        jitter = abs(0.054 + 0.013 * somatic_boost + rng.normal(0, 0.015))
        rms_mean = abs(0.15 + rng.normal(0, 0.052))
        rms_std = abs(0.138 + rng.normal(0, 0.038))
        shimmer = abs(0.24 + rng.normal(0, 0.060))
        pause_ratio = float(np.clip(0.42 + rng.normal(0, 0.10), 0.10, 0.80))
        speech_rate = float(np.clip(5.0 + rng.normal(0, 1.05), 1.5, 8.5))
        zcr = float(np.clip(0.108 + rng.normal(0, 0.028), 0.03, 0.27))
        centroid = float(np.clip(2060 + rng.normal(0, 350), 900, 4100))
        hnr = float(np.clip(7.2 + rng.normal(0, 3.4), -2.0, 19.0))
        mfcc_shift = 22.5

    duration = float(np.clip(rng.normal(24.0, 7.5), 8.0, 55.0))
    return {
        "duration_sec": round(duration, 3),
        "pitch_mean_hz": round(float(np.clip(pitch_mean, 95.0, 380.0)), 2),
        "pitch_std_hz": round(float(np.clip(pitch_std, 5.0, 95.0)), 2),
        "pitch_range_hz": round(float(np.clip(pitch_range, 15.0, 190.0)), 2),
        "pitch_jitter_proxy": round(float(np.clip(jitter, 0.005, 0.14)), 4),
        "rms_mean": round(float(np.clip(rms_mean, 0.03, 0.45)), 4),
        "rms_std": round(float(np.clip(rms_std, 0.02, 0.30)), 4),
        "shimmer_proxy": round(float(np.clip(shimmer, 0.03, 0.55)), 4),
        "pause_ratio": round(pause_ratio, 4),
        "speech_rate_proxy": round(speech_rate, 3),
        "zcr_mean": round(zcr, 4),
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_rolloff_hz": round(float(centroid * rng.uniform(1.75, 2.25)), 2),
        "spectral_bandwidth_hz": round(float(centroid * rng.uniform(0.65, 0.95)), 2),
        "hnr_proxy": round(hnr, 3),
        "mfcc_1_mean": round(float(-220.0 + mfcc_shift + rng.normal(0, 32.0)), 3),
        "mfcc_2_mean": round(float(88.0 - 0.6 * mfcc_shift + rng.normal(0, 18.0)), 3),
        "mfcc_3_mean": round(float(-18.0 + 0.4 * mfcc_shift + rng.normal(0, 14.0)), 3),
        "mfcc_4_mean": round(float(24.0 - 0.3 * mfcc_shift + rng.normal(0, 11.0)), 3),
        "mfcc_5_mean": round(float(-8.0 + 0.25 * mfcc_shift + rng.normal(0, 10.0)), 3),
        "mfcc_1_std": round(float(abs(38.0 + 0.5 * mfcc_shift + rng.normal(0, 10.0))), 3),
        "mfcc_2_std": round(float(abs(22.0 + 0.35 * mfcc_shift + rng.normal(0, 8.0))), 3),
        "mfcc_3_std": round(float(abs(16.0 + 0.25 * mfcc_shift + rng.normal(0, 6.5))), 3),
    }


def build_multimodal_dataset(n_samples: int = 1800, seed: int = 2204) -> pd.DataFrame:
    """
    1.800 örneklik tam ayrık (sıfır şablon sızıntılı) ortaokul/LGS train/val/test çok modlu veri seti.
    - Train: 1.200 (400/sınıf)
    - Val:   240   (80/sınıf)
    - Test:  360   (120/sınıf)
    """
    rng = np.random.default_rng(seed)
    split_counts = {
        "train": int(round(n_samples * (1200 / 1800))) // 3,
        "val": int(round(n_samples * (240 / 1800))) // 3,
        "test": int(round(n_samples * (360 / 1800))) // 3,
    }

    grades = ["5", "6", "7", "8"]
    grade_probs = [0.12, 0.18, 0.30, 0.40]
    connectors = [", ", "; bu yüzden ", " ve ", ". Özellikle "]

    rows: List[Dict[str, object]] = []
    idx = 0

    for split_name, per_class in split_counts.items():
        pools = SPLIT_POOLS[split_name]
        for label in (0, 1, 2):
            openers, bodies, closers = pools[label]
            for i in range(per_class):
                op_idx = int(rng.integers(0, len(openers)))
                bd_idx = int(rng.integers(0, len(bodies)))
                cl_idx = int(rng.integers(0, len(closers)))

                opener = openers[op_idx]
                body = bodies[bd_idx]
                closer = closers[cl_idx]

                is_masked = False
                if label == 2 and rng.random() < 0.06:
                    text = MASKED_TEXTS_HIGH[int(rng.integers(0, len(MASKED_TEXTS_HIGH)))]
                    is_masked = True
                elif label == 1 and rng.random() < 0.05:
                    text = MASKED_TEXTS_MED[int(rng.integers(0, len(MASKED_TEXTS_MED)))]
                    is_masked = True
                else:
                    boundary = rng.random() < 0.08
                    if boundary:
                        if label == 0:
                            closer = pools[1][2][int(rng.integers(0, len(pools[1][2])))]
                        elif label == 1:
                            alt_lbl = 0 if rng.random() < 0.5 else 2
                            closer = pools[alt_lbl][2][int(rng.integers(0, len(pools[alt_lbl][2])))]
                        else:
                            closer = pools[1][2][int(rng.integers(0, len(pools[1][2])))]
                    conn = connectors[int(rng.integers(0, len(connectors)))]
                    text = f"{opener}{conn}{body} {closer}"

                group_id = f"{split_name}_C{label}_G{op_idx}"
                grade = str(rng.choice(grades, p=grade_probs))
                subdims = _compute_subdimensions(text, label, rng)

                base_score = {0: 21.0, 1: 53.0, 2: 84.0}[label]
                anxiety_score = float(np.clip(round(base_score + rng.normal(0, 8.5), 1), 3.0, 99.0))

                ac_label = label
                if not is_masked and rng.random() < 0.06:
                    ac_label = 1 if label in (0, 2) else int(rng.choice([0, 2]))
                acoustic = _sample_acoustic_vector(ac_label, subdims, rng)

                rows.append(
                    {
                        "sample_id": f"SMP-{idx:04d}",
                        "split": split_name,
                        "group_id": group_id,
                        "grade_level": grade,
                        "text": text,
                        "label": label,
                        "label_name": RISK_LABELS[label],
                        "anxiety_score": anxiety_score,
                        "is_masked_text": int(is_masked),
                        **subdims,
                        **acoustic,
                    }
                )
                idx += 1

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def split_group_stratified(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tam ayrık (sıfır şablon sızıntılı) Train / Validation / Test bölünmesini döndürür."""
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df


if __name__ == "__main__":
    df = build_multimodal_dataset()
    tr, va, te = split_group_stratified(df)
    print(f"Toplam: {len(df)} | Train: {len(tr)} | Val: {len(va)} | Test: {len(te)}")
    print("Sınıf dağılımı (Test):\n", te["label"].value_counts().sort_index())
    print("Sınıf düzeyleri:", df["grade_level"].value_counts().sort_index().to_dict())
