"""Bütün çalışmayı baştan sona yürütür.

python calistir.py          kayıtlı modelleri yükler, yalnızca test eder (birkaç dakika)
python calistir.py --egit   iki modeli de yeniden eğitir (T4 GPU ile yaklaşık 70 dakika)
"""
import argparse
import os

import numpy as np
from tensorflow import keras

from src import degerlendirme, gradcam, modeller, veri


def main():
    secenek = argparse.ArgumentParser()
    secenek.add_argument("--egit", action="store_true", help="modelleri yeniden eğit")
    secenek.add_argument("--cikti", default="sonuclar", help="grafiklerin kaydedileceği klasör")
    secim = secenek.parse_args()
    os.makedirs(secim.cikti, exist_ok=True)
    keras.utils.set_random_seed(veri.TOHUM)

    goruntu, etiket, konum = veri.oku()
    tut = veri.tekrarlari_cikar(etiket, konum)
    egitim, dogrulama, test = veri.bol(tut, etiket)
    print("Eğitim:", len(egitim), " Doğrulama:", len(dogrulama), " Test:", len(test))
    bos, aykiri = veri.kalite_kontrolu(goruntu, tut, egitim)
    print("Boş görüntü:", len(bos), " (testte:", np.isin(test, bos).sum(), ")  Parlaklığı aykırı:", len(aykiri))

    X_test, y_test = goruntu[test], etiket[test]
    if secim.egit:
        egitim_ds = modeller.veri_akisi(goruntu[egitim], etiket[egitim], karistir=True)
        dogrulama_ds = modeller.veri_akisi(goruntu[dogrulama], etiket[dogrulama])
        agirlik = veri.sinif_agirliklari(etiket[egitim])
        cnn, g1 = modeller.cnn_egit(egitim_ds, dogrulama_ds, agirlik)
        eff, g2 = modeller.efficientnet_egit(egitim_ds, dogrulama_ds, agirlik)
        cnn.save(os.path.join(secim.cikti, "cnn.keras"))
        eff.save(os.path.join(secim.cikti, "efficientnet.keras"))
        degerlendirme.egri_ciz(g1, "Özel CNN", os.path.join(secim.cikti, "egri_cnn.png"))
        degerlendirme.egri_ciz(g2, "EfficientNetB0", os.path.join(secim.cikti, "egri_efficientnet.png"))
    else:
        cnn = keras.models.load_model("modeller/cnn.keras")
        eff = keras.models.load_model("modeller/efficientnet.keras")

    ikisi = {"Özel CNN": cnn, "EfficientNetB0": eff}
    test_ds = modeller.veri_akisi(X_test, y_test)
    olasilik = {ad: m.predict(test_ds, verbose=0).astype("float64") for ad, m in ikisi.items()}
    p1, p2 = olasilik.values()

    print(degerlendirme.olcu_tablosu(y_test, olasilik).round(3).to_string())
    print(degerlendirme.tur_tablosu(y_test, olasilik).round(1).to_string())
    print("McNemar (yalnız CNN, yalnız EfficientNet, p):", degerlendirme.mcnemar(y_test, p1, p2))
    for ad, p in olasilik.items():
        print(ad, "- en sık hatalar")
        print(degerlendirme.hata_tablosu(y_test, p).to_string(index=False))
    degerlendirme.karisiklik_ciz(y_test, olasilik, os.path.join(secim.cikti, "karisiklik.png"))

    # Her türden, iki modelin de doğru bildiği ilk görüntü
    ikisi_dogru = (p1.argmax(axis=1) == y_test) & (p2.argmax(axis=1) == y_test)
    ornekler = [np.where(ikisi_dogru & (y_test == no))[0][0] for no in [0, 1, 4, 5, 6, 7, 8]]
    gradcam.ciz(ikisi, X_test, y_test, ornekler, os.path.join(secim.cikti, "gradcam.png"))
    rastgele = np.random.default_rng(veri.TOHUM).choice(len(y_test), 500, replace=False)
    for ad, m in ikisi.items():
        pay = gradcam.orta_pay(m, X_test[rastgele], olasilik[ad].argmax(axis=1)[rastgele])
        print(ad, "- ısının orta bölgedeki payı: %", round(pay, 1))


if __name__ == "__main__":
    main()
