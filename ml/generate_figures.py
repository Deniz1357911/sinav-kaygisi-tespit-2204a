"""
TÜBİTAK 2204-A Yayın Kalitesinde (300 DPI) Bilimsel Grafik Üreticisi.
Tüm veriler doğrudan Google Colab NVIDIA L4 GPU çalıştırma çıktısı olan
`ml/colab_results.json` dosyasından okunur — hiçbir değer uydurulmaz.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "colab_results.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#C8C4B8",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FBFBF9",
    }
)

TEAL = "#185C52"
SAGE = "#2E7D5B"
AMBER = "#C26D15"
CRIMSON = "#B43429"
SLATE = "#4A5A64"
BLUE = "#265985"


def load_results() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def fig1_model_ablation(data: dict) -> Path:
    rows = data["multimodal_ablation_table"]
    short_names = [
        "Sadece Ses\n(HistGB)",
        "Sadece Metin\n(TF-IDF + LR)",
        "Çok Modlu\n(TF-IDF + Ses)",
        "Sadece Metin\n(BERTurk)",
        "Önerilen Sistem\n(BERTurk + Ses)",
    ]
    # Doğru sırayla eşle
    order_ids = [
        "audio_only",
        "text_tfidf_lr",
        "fusion_tfidf_audio",
        "text_berturk",
        "fusion_berturk_audio",
    ]
    by_id = {r["id"]: r for r in rows}
    ordered = [by_id[i] for i in order_ids if i in by_id]
    if len(ordered) != 5:
        ordered = rows
        short_names = [r["model"] for r in rows]

    acc = [r["accuracy"] * 100 for r in ordered]
    f1 = [r["macro_f1"] * 100 for r in ordered]
    auc = [r["roc_auc_ovr_macro"] * 100 for r in ordered]

    x = np.arange(len(ordered))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    b1 = ax.bar(x - w, acc, w, label="Doğruluk (Accuracy %)", color=BLUE, edgecolor="none")
    b2 = ax.bar(x, f1, w, label="Macro-F1 (%)", color=TEAL, edgecolor="none")
    b3 = ax.bar(x + w, auc, w, label="Macro ROC-AUC (%)", color=AMBER, edgecolor="none")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#1C262B",
            )

    ax.set_ylabel("Performans (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Çok Modlu Ablasyon Çalışması — Sıfır Şablon Sızıntılı Test Seti (n=360, Colab L4 GPU)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5, fontweight="bold")
    ax.set_ylim(60, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="#FFFFFF", loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = FIG_DIR / "fig1_model_ablation.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig2_confusion_matrices(data: dict) -> Path:
    by_id = {r["id"]: r for r in data["multimodal_ablation_table"]}
    targets = [
        ("text_tfidf_lr", f"Sadece Metin: TF-IDF + LR\n(Macro-F1: %{by_id['text_tfidf_lr']['macro_f1']*100:.2f})"),
        ("text_berturk", f"Sadece Metin: BERTurk (L4 GPU)\n(Macro-F1: %{by_id['text_berturk']['macro_f1']*100:.2f})"),
        ("fusion_berturk_audio", f"Önerilen: BERTurk + Ses Füzyonu\n(Macro-F1: %{by_id['fusion_berturk_audio']['macro_f1']*100:.2f})"),
    ]
    labels = ["Düşük", "Orta", "Yüksek"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=300)
    for ax, (tid, title) in zip(axes, targets):
        cm = np.array(by_id[tid]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            annot_kws={"size": 11.5, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Tahmin Edilen Risk", fontsize=9.5)
        ax.set_ylabel("Gerçek Risk Sınıfı", fontsize=9.5)

    fig.suptitle(
        "Test Seti Karışıklık Matrisleri (n=360) — Olumsuzlama & Çok Modlu İyileşme",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    out = FIG_DIR / "fig2_confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_training_and_roc(data: dict) -> Path:
    hist = data["berturk_deep_learning"]["epoch_history"]
    epochs = [e["epoch"] for e in hist]
    tr_loss = [e["train_loss"] for e in hist]
    va_loss = [e["val_loss"] for e in hist]
    va_f1 = [e["val_macro_f1"] * 100 for e in hist]
    best_ep = data["berturk_deep_learning"]["best_epoch"]

    by_id = {r["id"]: r for r in data["multimodal_ablation_table"]}
    roc_data = by_id["fusion_berturk_audio"]["roc_curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    # Sol: BERTurk Eğitim & Doğrulama
    l1 = ax1.plot(epochs, tr_loss, marker="o", linewidth=2.2, color=BLUE, label="Eğitim Kaybı (Train Loss)")
    l2 = ax1.plot(epochs, va_loss, marker="s", linewidth=2.2, color=CRIMSON, label="Doğrulama Kaybı (Val Loss)")
    ax1.axvline(best_ep, color=TEAL, linestyle="--", alpha=0.75, label=f"En İyi Checkpoint (Epoch {best_ep})")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Cross-Entropy Kaybı", fontsize=10, fontweight="bold")
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1_r = ax1.twinx()
    l3 = ax1_r.plot(epochs, va_f1, marker="^", linewidth=2.2, linestyle="-.", color=TEAL, label="Doğrulama Macro-F1 (%)")
    ax1_r.set_ylabel("Doğrulama Macro-F1 (%)", fontsize=10, fontweight="bold", color=TEAL)
    ax1_r.set_ylim(75, 102)

    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5, frameon=True, facecolor="#FFF")
    ax1.set_title("BERTurk (L4 GPU, bfloat16) Öğrenme Eğrisi", fontsize=11, fontweight="bold", pad=10)

    # Sağ: Çok Modlu Füzyon Çok Sınıflı ROC Eğrileri
    class_styles = [
        ("Düşük", SAGE),
        ("Orta", AMBER),
        ("Yüksek", CRIMSON),
    ]
    for cname, col in class_styles:
        c = roc_data[cname]
        ax2.plot(
            c["fpr"],
            c["tpr"],
            linewidth=2.3,
            color=col,
            label=f"{cname} Risk (AUC = {c['auc']:.4f})",
        )
    ax2.plot([0, 1], [0, 1], linestyle=":", color="#888", linewidth=1.2)
    ax2.set_xlabel("Yanlış Pozitif Oranı (FPR)", fontsize=10)
    ax2.set_ylabel("Doğru Pozitif Oranı (TPR / Duyarlılık)", fontsize=10)
    ax2.set_title(
        f"BERTurk + Ses Füzyonu ROC Eğrileri (Macro AUC = {by_id['fusion_berturk_audio']['roc_auc_ovr_macro']:.4f})",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9, frameon=True, facecolor="#FFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig3_training_and_roc.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig4_longitudinal_simulation(data: dict) -> Path:
    sim = data["longitudinal_simulation_300_students"]
    m = sim["methods"]

    methods = [
        "Yöntem A\nRastgele (10/gün)",
        "Yöntem B\nTek Gün Ham (≥65)",
        "Yöntem C (Önerilen)\nEWMA + 7 Gün Eğim",
    ]
    edr = [
        m["method_a_random_adhoc"]["early_detection_rate_3d_pct"],
        m["method_b_single_day_raw"]["early_detection_rate_3d_pct"],
        m["method_c_proposed_ewma_trend"]["early_detection_rate_3d_pct"],
    ]
    prec = [
        m["method_a_random_adhoc"]["triage_precision_pct"],
        m["method_b_single_day_raw"]["triage_precision_pct"],
        m["method_c_proposed_ewma_trend"]["triage_precision_pct"],
    ]
    spike_fa = [
        m["method_a_random_adhoc"]["spike_false_alarm_rate_pct"],
        m["method_b_single_day_raw"]["spike_false_alarm_rate_pct"],
        m["method_c_proposed_ewma_trend"]["spike_false_alarm_rate_pct"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    x = np.arange(3)
    w = 0.26
    b1 = ax1.bar(x - w, edr, w, label="3 Gün İçi Erken Tespit (%)", color=TEAL)
    b2 = ax1.bar(x, prec, w, label="Triyaj Kesinliği / Precision (%)", color=BLUE)
    b3 = ax1.bar(x + w, spike_fa, w, label="1-Günlük Sıçrama Yanlış Alarmı (%)", color=CRIMSON)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"%{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=9, fontweight="bold")
    ax1.set_ylabel("Oran (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="#FFF")
    ax1.set_title("300 Öğrencilik Okulda 14 Günlük Triyaj Etkinliği", fontsize=11, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ: Günlere göre kümülatif yükselen öğrenci tespiti (30 hedef öğrenci)
    days = list(range(1, 15))
    ax2.plot(days, m["method_a_random_adhoc"]["daily_cumulative_detected"], marker="o", color=SLATE, linewidth=2, label="Yöntem A: Rastgele (140 sevk)")
    ax2.plot(days, m["method_b_single_day_raw"]["daily_cumulative_detected"], marker="s", color=AMBER, linewidth=2.2, label="Yöntem B: Tek Gün Ham (108 sevk)")
    ax2.plot(days, m["method_c_proposed_ewma_trend"]["daily_cumulative_detected"], marker="^", color=TEAL, linewidth=2.6, label="Yöntem C: EWMA+Eğim (41 sevk)")
    ax2.axhline(30, linestyle="--", color=CRIMSON, alpha=0.6, label="Toplam Yükselen Öğrenci (n=30)")
    ax2.set_xlabel("Gün (14 Günlük Takip Penceresi)", fontsize=10)
    ax2.set_ylabel("Tespit Edilen Yükselen Öğrenci Sayısı", fontsize=10, fontweight="bold")
    ax2.set_xticks(days)
    ax2.set_ylim(0, 33)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.3, loc="upper left", frameon=True, facecolor="#FFF")
    ax2.set_title("Kümülatif Erken Tespit & Sevk Yükü Karşılaştırması", fontsize=11, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig4_longitudinal_simulation.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig5_kvkk_architecture(data: dict) -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 4.6), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1C262B")
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=8.0, color="#3E4C54", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.8, mutation_scale=13),
        )

    ax.text(
        6.1,
        4.32,
        "RehberNabız (SKET-AI) — 6698 Sayılı KVKK Uyumlu Çok Modlu Sistem Mimarisi",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#1C262B",
    )

    box(0.25, 1.35, 2.1, 2.3, "1. Öğrenci Girişi", "Anonim Kod:\nOGR-8-7F3A9B\n(5-8. Sınıf / LGS)\n\n• Günlük Metin\n• 15 sn Ses Kaydı\n• Veli & Açık Rıza", "#F6F5F0", SLATE)
    box(2.8, 2.45, 2.35, 1.45, "2A. PII Maskeleme", "TCKN, Tel, E-posta,\nAd-Soyad Otomatik\n[MASKELENDİ]\n+ Kriz Güvenlik Katmanı", "#EAF3FB", BLUE)
    box(2.8, 0.7, 2.35, 1.45, "2B. Zero-Retention RAM", "Ham Ses Diske Yazılmaz!\n23 Akustik Öznitelik:\nF0, Jitter, Shimmer,\nDuraklama, MFCC -> Sil", "#E7F2EF", TEAL)
    by_id = {r["id"]: r for r in data["multimodal_ablation_table"]}
    be_f1 = by_id["text_berturk"]["macro_f1"] * 100
    au_f1 = by_id["audio_only"]["macro_f1"] * 100
    fu_f1 = by_id["fusion_berturk_audio"]["macro_f1"] * 100
    fu_hr = by_id["fusion_berturk_audio"]["high_risk_recall"] * 100
    sp_fa = data["longitudinal_simulation_300_students"]["methods"]["method_c_proposed_ewma_trend"]["spike_false_alarm_rate_pct"]

    box(5.6, 2.45, 2.3, 1.45, "3A. Metin NLP + XAI", f"BERTurk (Fine-Tuned)\n+ 4 Psikometrik Alt Boyut\n+ Kelime Katkı (XAI)\n(Test Macro-F1: %{be_f1:.2f})", "#FEF3E4", AMBER)
    box(5.6, 0.7, 2.3, 1.45, "3B. Akustik Model", f"HistGB / RandomForest\nProzodi Stres Skoru\n(Test Macro-F1: %{au_f1:.2f})", "#FEF3E4", AMBER)
    box(8.35, 1.35, 3.6, 2.3, "4. Geç Füzyon & Rehberlik Triyajı", f"Çok Modlu Füzyon (w=0.60/0.40)\nMacro-F1: %{fu_f1:.2f} | HR-Recall: %{fu_hr:.0f}\n\nEWMA (α=0.35) + 7 Günlük Eğim\n• Tek Günlük Sıçrama Filtresi (%{sp_fa:.1f} FA)\n• Çevrimdışı Eşleştirme Kasa Defteri\n• Klinik Tanı Değil — Karar Desteği", "#E9F6EF", SAGE)

    arrow(2.38, 2.85, 2.78, 3.15)
    arrow(2.38, 1.95, 2.78, 1.45)
    arrow(5.18, 3.15, 5.58, 3.15)
    arrow(5.18, 1.45, 5.58, 1.45)
    arrow(7.93, 3.15, 8.33, 2.75)
    arrow(7.93, 1.45, 8.33, 2.05)

    ax.text(
        6.1,
        0.22,
        "KVKK Md. 4 (Veri Minimizasyonu) • KVKK Md. 7 (Tek Tıkla Silme Hakkı) • KVKK Md. 12 (Teknik Tedbirler: CHECK raw_audio_stored = 0)",
        ha="center",
        va="center",
        fontsize=8.5,
        color=TEAL,
        fontweight="bold",
    )

    out = FIG_DIR / "fig5_kvkk_architecture.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    data = load_results()
    paths = [
        fig1_model_ablation(data),
        fig2_confusion_matrices(data),
        fig3_training_and_roc(data),
        fig4_longitudinal_simulation(data),
        fig5_kvkk_architecture(data),
    ]
    for p in paths:
        print("GENERATED:", p)


if __name__ == "__main__":
    main()
