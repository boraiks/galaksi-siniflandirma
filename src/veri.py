"""Veriyi indirir, temizler ve eğitim / doğrulama / test olarak ayırır."""
import glob

import numpy as np
import pandas as pd
from PIL import Image

VERI_SETI = "younghodaimma/galaxy10-decals"
BOYUT = 160
TOHUM = 42
SINIFLAR = ["Bozulmuş", "Birleşen", "Yuvarlak", "Oval", "Puro biçimli",
            "Çubuklu sarmal", "Sıkı sarmal", "Gevşek sarmal",
            "Yandan, şişkinsiz", "Yandan, şişkinli"]


def oku():
    """Veriyi Kaggle'dan indirir, görüntüleri küçülterek belleğe alır."""
    import h5py
    import kagglehub

    klasor = kagglehub.dataset_download(VERI_SETI)
    dosya = glob.glob(klasor + "/**/*.h5", recursive=True)[0]
    with h5py.File(dosya, "r") as f:
        etiket = f["ans"][:].astype(int)
        konum = pd.DataFrame({"ra": f["ra"][:], "dec": f["dec"][:]})
        goruntu = np.zeros((len(etiket), BOYUT, BOYUT, 3), dtype=np.uint8)
        # Bellek dolmasın diye 500'er 500'er okuyorum.
        for bas in range(0, len(etiket), 500):
            for i, resim in enumerate(f["images"][bas:bas + 500]):
                goruntu[bas + i] = np.array(Image.fromarray(resim).resize((BOYUT, BOYUT)))
    return goruntu, etiket, konum


def tekrarlari_cikar(etiket, konum):
    """Aynı galaksinin kopyalarını ve etiketi çelişenleri çıkarır, kalanların numarasını verir."""
    yer = konum.round(4).groupby(["ra", "dec"]).ngroup()
    tur_sayisi = pd.Series(etiket).groupby(yer).transform("nunique")
    kopya = yer.duplicated()
    celiski = tur_sayisi > 1
    print("Fazladan kopya:", kopya.sum(), " İki farklı etiketi olan:", celiski.sum())
    return np.where(~kopya & ~celiski)[0]


def bol(tut, etiket):
    """%70 eğitim, %15 doğrulama, %15 test. Her parçada tür oranları aynı kalır."""
    from sklearn.model_selection import train_test_split

    egitim, kalan = train_test_split(tut, test_size=0.30, random_state=TOHUM, stratify=etiket[tut])
    dogrulama, test = train_test_split(kalan, test_size=0.50, random_state=TOHUM, stratify=etiket[kalan])
    return egitim, dogrulama, test


def sinif_agirliklari(y_egitim):
    """Az görüntüsü olan türün hatası daha ağır sayılır: N / (K * N_c)."""
    k = len(SINIFLAR)
    return {no: float(len(y_egitim) / (k * (y_egitim == no).sum())) for no in range(k)}


def kalite_kontrolu(goruntu, tut, egitim_no):
    """Boş görüntüleri ve parlaklığı aykırı olanları bulur. Sınırlar yalnızca eğitimden hesaplanır."""
    parlaklik = np.array([goruntu[i].mean() for i in tut])
    degisim = np.array([goruntu[i].std() for i in tut])
    q1, q3 = np.percentile(parlaklik[np.isin(tut, egitim_no)], [25, 75])
    alt, ust = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
    return tut[degisim < 1], tut[(parlaklik < alt) | (parlaklik > ust)]
