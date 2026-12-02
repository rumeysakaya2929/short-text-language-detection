import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Temizlenmiş kısa metinler
df = pd.read_csv("data/kisa_metinler_temiz.csv")

# Sadece doğrulama verisi
dev = df[df["split"] == "dev"].copy()

# Modelleri yükle
eski_model = joblib.load(
    "models/karakter_modeli.pkl"
)

yeni_model = joblib.load(
    "models/gelistirilmis_karakter_modeli.pkl"
)

X = dev["sentence"]
y = dev["lang"]

# Tahminler
dev["eski_tahmin"] = eski_model.predict(X)
dev["yeni_tahmin"] = yeni_model.predict(X)

print("KISA METİN DOĞRULAMA SONUÇLARI")
print("Toplam metin:", len(dev))

for ad, sutun in [
    ("Eski model", "eski_tahmin"),
    ("Yeni model", "yeni_tahmin")
]:
    print(f"\n{ad}")
    print(
        f"Accuracy: %{accuracy_score(y, dev[sutun]) * 100:.2f}"
    )
    print(
        f"Macro F1: %{f1_score(y, dev[sutun], average='macro') * 100:.2f}"
    )

# 1 ve 2 kelimelik metinleri ayrı değerlendir
print("\nKELİME SAYISINA GÖRE KARŞILAŞTIRMA")

for sayi in [1, 2]:
    grup = dev[dev["kelime_sayisi"] == sayi]

    print(f"\n{sayi} kelimelik metinler: {len(grup)}")

    for ad, sutun in [
        ("Eski", "eski_tahmin"),
        ("Yeni", "yeni_tahmin")
    ]:
        basari = accuracy_score(
            grup["lang"],
            grup[sutun]
        ) * 100

        print(f"{ad} model Accuracy: %{basari:.2f}")

# Yeni modelin dil bazında başarısı
print("\nYENİ MODEL - DİL BAZINDA SONUÇLAR")

print(classification_report(
    y,
    dev["yeni_tahmin"],
    digits=4,
    zero_division=0
))

# Sonuçları kaydet
dev.to_csv(
    "data/kisa_metin_model_sonuclari.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nKarşılaştırma tamamlandı!")