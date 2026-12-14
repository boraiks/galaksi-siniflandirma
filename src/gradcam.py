"""Grad-CAM: model karar verirken görüntünün neresine bakıyor?"""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .veri import BOYUT, SINIFLAR


def hedef_katman(model):
    """EfficientNet'te hazır gövdenin çıkışı, özel CNN'de son ReLU katmanı."""
    if model.name == "efficientnet":
        return 2
    return max(i for i, k in enumerate(model.layers) if isinstance(k, layers.ReLU))


def gradcam(model, resimler, sinif):
    """Verilen sınıf için 0-1 arası ısı haritaları üretir."""
    hedef = hedef_katman(model)
    x = tf.cast(resimler, tf.float32)
    for katman in model.layers[2:hedef + 1]:       # 0 giriş, 1 çoğaltma: atlıyorum
        x = katman(x)
    harita = x
    with tf.GradientTape() as bant:
        bant.watch(harita)
        x = harita
        for katman in model.layers[hedef + 1:-1]:
            x = katman(x)
        son = model.layers[-1]
        puan = keras.ops.matmul(x, son.kernel) + son.bias      # softmax öncesi puan
        secili = tf.reduce_sum(puan * tf.one_hot(sinif, len(SINIFLAR)))
    turev = bant.gradient(secili, harita)
    onem = tf.reduce_mean(turev, axis=(1, 2), keepdims=True)
    isi = tf.nn.relu(tf.reduce_sum(onem * harita, axis=-1, keepdims=True))
    isi = tf.image.resize(isi, (BOYUT, BOYUT)).numpy()[..., 0]
    return isi / (isi.max(axis=(1, 2), keepdims=True) + 1e-8)


def orta_pay(model, resimler, sinif, grup=50):
    """Isının yüzde kaçı görüntünün orta bölgesine (alanın %25'i) düşüyor?"""
    c, pay = BOYUT // 4, []
    for bas in range(0, len(resimler), grup):
        isi = gradcam(model, resimler[bas:bas + grup], sinif[bas:bas + grup])
        pay.append(isi[:, c:-c, c:-c].sum(axis=(1, 2)) / (isi.sum(axis=(1, 2)) + 1e-8))
    return 100 * np.concatenate(pay).mean()


def ciz(modeller, X, y, ornekler, dosya):
    """Üstte görüntüler, altında her modelin ısı haritası."""
    fig, eksen = plt.subplots(len(modeller) + 1, len(ornekler), figsize=(16, 7.2))
    for s, i in enumerate(ornekler):
        eksen[0, s].imshow(X[i])
        eksen[0, s].set_title(SINIFLAR[y[i]], fontsize=10)
    for r, (ad, model) in enumerate(modeller.items(), start=1):
        isi = gradcam(model, X[ornekler], y[ornekler])
        for s, i in enumerate(ornekler):
            eksen[r, s].imshow(X[i])
            eksen[r, s].imshow(isi[s], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        eksen[r, 0].set_ylabel(ad, fontsize=11)
    for e in eksen.ravel():
        e.set_xticks([])
        e.set_yticks([])
    fig.tight_layout()
    fig.savefig(dosya, dpi=110)
    plt.close(fig)
