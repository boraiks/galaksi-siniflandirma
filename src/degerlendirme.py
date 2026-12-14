"""Test ölçüleri, McNemar testi, hata analizi ve grafikler."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, top_k_accuracy_score

from .veri import SINIFLAR


def olcu_tablosu(y, olasilik):
    """Top-1 (güven aralığıyla), Top-5, makro F1 ve makro ROC-AUC."""
    satirlar = []
    for ad, p in olasilik.items():
        t = p.argmax(axis=1)
        dogru = int((t == y).sum())
        ga = binomtest(dogru, len(y)).proportion_ci(method="wilson")
        satirlar.append({"Model": ad, "Top-1": dogru / len(y), "GA alt": ga.low, "GA üst": ga.high,
                         "Top-5": top_k_accuracy_score(y, p, k=5),
                         "F1 (makro)": f1_score(y, t, average="macro"),
                         "ROC-AUC (makro)": roc_auc_score(y, p, multi_class="ovr", average="macro")})
    return pd.DataFrame(satirlar).set_index("Model")


def tur_tablosu(y, olasilik):
    """Her türün yüzde kaçı doğru bulundu?"""
    tablo = pd.DataFrame({ad: [(p.argmax(axis=1)[y == no] == no).mean() * 100 for no in range(len(SINIFLAR))]
                          for ad, p in olasilik.items()}, index=SINIFLAR)
    tablo["Test sayısı"] = [(y == no).sum() for no in range(len(SINIFLAR))]
    return tablo


def mcnemar(y, p1, p2):
    """Yalnız birinci ve yalnız ikinci modelin bildikleri ile kesin McNemar p değeri."""
    d1, d2 = p1.argmax(axis=1) == y, p2.argmax(axis=1) == y
    yalniz1, yalniz2 = int((d1 & ~d2).sum()), int((~d1 & d2).sum())
    return yalniz1, yalniz2, binomtest(yalniz1, yalniz1 + yalniz2).pvalue


def hata_tablosu(y, p, kac=6):
    """En sık karıştırılan türler."""
    t = p.argmax(axis=1)
    say = pd.DataFrame({"Gerçek": y, "Tahmin": t})[t != y].value_counts().head(kac).reset_index(name="Adet")
    say["Türün yüzdesi"] = [round(100 * a / (y == g).sum(), 1) for g, a in zip(say["Gerçek"], say["Adet"])]
    for sutun in ["Gerçek", "Tahmin"]:
        say[sutun] = [SINIFLAR[g] for g in say[sutun]]
    return say


def karisiklik_ciz(y, olasilik, dosya):
    fig, eksen = plt.subplots(1, len(olasilik), figsize=(17, 7.5))
    for e, (ad, p) in zip(np.atleast_1d(eksen), olasilik.items()):
        m = confusion_matrix(y, p.argmax(axis=1), normalize="true") * 100
        e.imshow(m, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(SINIFLAR)):
            for j in range(len(SINIFLAR)):
                e.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center",
                       color="white" if m[i, j] > 50 else "black")
        e.set_xticks(range(len(SINIFLAR)), SINIFLAR, rotation=45, ha="right")
        e.set_yticks(range(len(SINIFLAR)), SINIFLAR)
        e.set_xlabel("Modelin tahmini")
        e.set_ylabel("Gerçek tür")
        e.set_title(ad + " - karışıklık matrisi (%)")
    fig.tight_layout()
    fig.savefig(dosya, dpi=110)
    plt.close(fig)


def egri_ciz(gecmis, ad, dosya):
    """Eğitim ve doğrulama eğrileri."""
    fig, eksen = plt.subplots(1, 2, figsize=(11, 3.8))
    for e, olcu, baslik in zip(eksen, ["loss", "accuracy"], ["Kayıp", "Doğruluk"]):
        e.plot(gecmis[olcu], label="Eğitim")
        e.plot(gecmis["val_" + olcu], label="Doğrulama")
        e.set_xlabel("Tur")
        e.set_title(f"{ad} - {baslik}")
        e.legend()
    fig.tight_layout()
    fig.savefig(dosya, dpi=110)
    plt.close(fig)
