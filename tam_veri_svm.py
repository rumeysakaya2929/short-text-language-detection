
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Eski 3-15 kelimelik eğitim verisi
eski_train = pd.read_csv("data/train_temiz.csv")
eski_train = eski_train[["sentence", "lang"]].copy()
eski_train["grup"] = "uzun"

# Bütün kısa eğitim metinleri
kisa = pd.read_csv("data/kisa_metinler_temiz.csv")

kisa_train = kisa[kisa["split"] == "train"].copy()
kisa_train = kisa_train[["sentence", "lang"]]
kisa_train["grup"] = "kisa"

# Eğitim verilerini birleştir
train = pd.concat(
    [eski_train, kisa_train],
    ignore_index=True
)

train = train.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print("Toplam eğitim metni:", len(train))

print("\nEğitim veri dağılımı:")
print(pd.crosstab(train["lang"], train["grup"]))

# Dil ve uzunluk grubuna göre örnek ağırlıkları
grup_sayilari = train.groupby(
    ["grup", "lang"]
)["lang"].transform("count")

grup_toplamlari = train.groupby(
    "grup"
)["lang"].transform("count")

agirliklar = grup_toplamlari / (6 * grup_sayilari)

# Doğrulama verileri
kisa_dev = kisa[kisa["split"] == "dev"].copy()

uzun_dev = pd.read_csv("data/dev_temiz.csv")

# SVM modeli
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 5),
        max_features=100000,
        lowercase=True
    )),
    ("classifier", LinearSVC(
        C=1,
        max_iter=10000,
        random_state=42
    ))
])

print("\nTam veri SVM modeli eğitiliyor...")

model.fit(
    train["sentence"],
    train["lang"],
    classifier__sample_weight=agirliklar
)

print("Eğitim tamamlandı!")

# Kısa ve uzun metin değerlendirmesi
for ad, veri in [
    ("1-2 KELİMELİK METİNLER", kisa_dev),
    ("3-15 KELİMELİK METİNLER", uzun_dev)
]:

    tahmin = model.predict(veri["sentence"])

    accuracy = accuracy_score(
        veri["lang"], tahmin
    )

    f1 = f1_score(
        veri["lang"],
        tahmin,
        average="macro"
    )

    print(f"\n{ad}")
    print(f"Accuracy: %{accuracy * 100:.2f}")
    print(f"Macro F1: %{f1 * 100:.2f}")

# Kelime sayısına göre başarı
print("\nKELİME SAYISINA GÖRE SONUÇLAR")

for sayi in [1, 2]:

    grup = kisa_dev[
        kisa_dev["kelime_sayisi"] == sayi
    ]

    tahmin = model.predict(grup["sentence"])

    basari = accuracy_score(
        grup["lang"], tahmin
    )

    print(
        f"{sayi} kelimelik Accuracy: %{basari * 100:.2f}"
    )

# Dil bazında değerlendirme
kisa_tahmin = model.predict(kisa_dev["sentence"])

print("\nDİL BAZINDA BAŞARI")

print(classification_report(
    kisa_dev["lang"],
    kisa_tahmin,
    digits=4,
    zero_division=0
))

# Önceki SVM ile karşılaştırma
onceki_model = joblib.load(
    "models/optimize_svm_modeli.pkl"
)

onceki_tahmin = onceki_model.predict(
    kisa_dev["sentence"]
)

print("\nMODEL KARŞILAŞTIRMASI")

print(f"Önceki Accuracy: %{accuracy_score(kisa_dev['lang'], onceki_tahmin) * 100:.2f}")

print(f"Yeni Accuracy: %{accuracy_score(kisa_dev['lang'], kisa_tahmin) * 100:.2f}")

print(f"Önceki Macro F1: %{f1_score(kisa_dev['lang'], onceki_tahmin, average='macro') * 100:.2f}")

print(f"Yeni Macro F1: %{f1_score(kisa_dev['lang'], kisa_tahmin, average='macro') * 100:.2f}")

# Modeli kaydet
joblib.dump(
    model,
    "models/tam_veri_svm_modeli.pkl"
)

print("\nTam veri SVM modeli kaydedildi!")
