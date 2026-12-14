# Galaksi Görüntülerinin Sınıflandırılması

Teleskopla çekilmiş galaksi görüntülerinin 10 türe ayrılması. Sıfırdan kurulan bir 2D-CNN ile EfficientNetB0 transfer öğrenme karşılaştırılmıştır.

![Galaksi türleri](grafikler/ornek_turler.png)

## Sonuçlar

Test seti 2.643 görüntüden oluşur.

| Model | Top-1 | Top-5 | F1 (makro) | ROC-AUC (makro) | Parametre |
|---|---|---|---|---|---|
| Özel 2D-CNN | %80.1 | %99.4 | 0.785 | 0.975 | 1.209.322 |
| EfficientNetB0 | %81.8 | %99.5 | 0.797 | 0.977 | 4.062.381 |

Fark McNemar testine göre anlamlıdır (p = 0.030), ancak küçüktür. En çok karışan türler Gevşek sarmal, Sıkı sarmal ve Bozulmuş'tur.

Grad-CAM haritalarında iki model de ortadaki galaksiye odaklanmaktadır:

![Grad-CAM](grafikler/gradcam.png)

## Veri

[Galaxy10 DECaLS](https://www.kaggle.com/datasets/younghodaimma/galaxy10-decals): 256x256 piksellik 17.736 renkli görüntü. Dosya büyük olduğu için (2.7 GB) burada yoktur, kod çalışınca Kaggle'dan kendisi iner.

- İki farklı etiketle tekrar eden 59 galaksinin iki kopyası da çıkarıldı (118 görüntü).
- Kalan 17.618 görüntü %70 eğitim, %15 doğrulama ve %15 test olarak ayrıldı.
- Eğitim setinde 3 boş görüntü olduğu sonradan fark edildi. Test setinde boş görüntü yoktur.

## Klasörler

```text
galaksi.ipynb            bütün adımlar, çıktılarıyla birlikte
calistir.py              aynı çalışmayı src içindeki dosyalarla yürütür
src/veri.py              indirme, temizlik, veri ayrımı
src/modeller.py          iki model ve eğitim
src/degerlendirme.py     ölçüler, McNemar testi, hata tablosu
src/gradcam.py           ısı haritaları
modeller/                eğitilmiş iki model
grafikler/               sonuç grafikleri
```

## Çalıştırma

Google Colab'da T4 GPU ile:

```bash
pip install -r requirements.txt
python calistir.py          # kayıtlı modelleri test eder
python calistir.py --egit   # iki modeli de yeniden eğitir, yaklaşık 70 dakika
```

Sonuçlar `sonuclar/` klasörüne kaydedilir. Rastgelelik 42 değeriyle sabitlenmiştir, yine de GPU hesapları nedeniyle yeniden eğitimde küçük farklar çıkabilir.

## Kaynaklar

- Walmsley ve diğerleri (2022), [Galaxy Zoo DECaLS](https://doi.org/10.1093/mnras/stab2093)
- Dey ve diğerleri (2019), [DESI Legacy Imaging Surveys](https://doi.org/10.3847/1538-3881/ab089d)
- Tan ve Le (2019), [EfficientNet](https://arxiv.org/abs/1905.11946)
- Selvaraju ve diğerleri (2017), [Grad-CAM](https://doi.org/10.1109/ICCV.2017.74)
- [Galaxy10 DECaLS belgesi](https://astronn.readthedocs.io/en/latest/galaxy10.html)
