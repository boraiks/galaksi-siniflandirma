"""Özel 2D-CNN, EfficientNetB0 ve eğitim fonksiyonları."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .veri import BOYUT, TOHUM

BOY = 64


def veri_akisi(X, y, karistir=False):
    """Görüntüleri 64'erlik gruplar halinde modele verir."""
    with tf.device("/CPU:0"):                      # görüntüler GPU belleğini doldurmasın
        ds = tf.data.Dataset.from_tensor_slices((X, y))
    if karistir:
        ds = ds.shuffle(3000, seed=TOHUM)
    ds = ds.batch(BOY).map(lambda a, b: (tf.cast(a, tf.float32), b))
    return ds.prefetch(tf.data.AUTOTUNE)


def cogaltma():
    """Veri artırma. Yalnızca eğitim sırasında çalışır."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.5, fill_mode="constant"),
        layers.RandomZoom(0.1, fill_mode="constant"),
        layers.RandomContrast(0.2),
    ], name="cogaltma")


def ozel_cnn():
    """Dört evrişim bloğu, her blokta görüntü yarıya iner."""
    giris = keras.Input((BOYUT, BOYUT, 3))
    x = cogaltma()(giris)
    x = layers.Rescaling(1 / 255)(x)               # pikseller 0-1 arasına
    for filtre in [32, 64, 128, 256]:
        for _ in range(2):
            x = layers.Conv2D(filtre, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    return keras.Model(giris, layers.Dense(10, activation="softmax")(x), name="ozel_cnn")


def efficientnet():
    """ImageNet'te eğitilmiş EfficientNetB0, son katmanı 10 tür için yenilenmiş."""
    govde = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                              input_shape=(BOYUT, BOYUT, 3))
    govde.trainable = False
    giris = keras.Input((BOYUT, BOYUT, 3))
    x = cogaltma()(giris)
    x = govde(x, training=False)                   # 0-1 ölçekleme bu modelin içinde var
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    model = keras.Model(giris, layers.Dense(10, activation="softmax")(x), name="efficientnet")
    return model, govde


def egit(model, egitim_ds, dogrulama_ds, agirlik, hiz, tur, sabir, hiz_sabri):
    """Modeli eğitir, doğrulama kaybının en düşük olduğu ağırlıkları geri yükler."""
    model.compile(optimizer=keras.optimizers.Adam(hiz),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"], jit_compile=False)
    return model.fit(
        egitim_ds, validation_data=dogrulama_ds, epochs=tur, class_weight=agirlik, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(patience=sabir, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(patience=hiz_sabri, factor=0.5)]).history


def cnn_egit(egitim_ds, dogrulama_ds, agirlik):
    model = ozel_cnn()
    gecmis = egit(model, egitim_ds, dogrulama_ds, agirlik, hiz=1e-3, tur=40, sabir=8, hiz_sabri=3)
    return model, gecmis


def efficientnet_egit(egitim_ds, dogrulama_ds, agirlik):
    """Önce yalnızca son katmanı, sonra bütün modeli küçük adımlarla eğitir."""
    model, govde = efficientnet()
    a1 = egit(model, egitim_ds, dogrulama_ds, agirlik, hiz=1e-3, tur=5, sabir=6, hiz_sabri=2)
    govde.trainable = True
    a2 = egit(model, egitim_ds, dogrulama_ds, agirlik, hiz=1e-4, tur=25, sabir=6, hiz_sabri=2)
    return model, {k: a1[k] + a2[k] for k in ["loss", "val_loss", "accuracy", "val_accuracy"]}
