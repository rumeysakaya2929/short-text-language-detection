
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Eğitim verisi
train = pd.read_csv("data/gelistirilmis_train.csv")

# Kısa metin doğrulama verisi
kisa = pd.read_csv("data/kisa_metinler_temiz.csv")
kisa_dev = kisa[kisa["split"] == "dev"].copy()

# Uzun metin doğrulama verisi
uzun_dev = pd.read_csv("data/dev_temiz.csv")

# TF-IDF özelliklerini oluştur
print("TF-IDF özellikleri oluşturuluyor...")

vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(1, 5),
    max_features=100000,
    lowercase=True
)

X_train = vectorizer.fit_transform(train["sentence"])
y_train = train["lang"]

X_kisa = vectorizer.transform(kisa_dev["sentence"])
y_kisa = kisa_dev["lang"]

X_uzun = vectorizer.transform(uzun_dev["sentence"])
y_uzun = uzun_dev["lang"]

# Denenecek C değerleri
c_degerleri = [0.1, 0.5, 1, 2, 5, 10]

sonuclar = []

en_iyi_f1 = -1
en_iyi_model = None
en_iyi_c = None

for c in c_degerleri:

    print(f"\nC = {c} modeli eğitiliyor...")

    model = LinearSVC(
        C=c,
        max_iter=10000,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Kısa metin değerlendirmesi
    kisa_tahmin = model.predict(X_kisa)

    kisa_acc = accuracy_score(
        y_kisa, kisa_tahmin
    )

    kisa_f1 = f1_score(
        y_kisa,
        kisa_tahmin,
        average="macro"
    )

    # Uzun metin değerlendirmesi
    uzun_tahmin = model.predict(X_uzun)

    uzun_acc = accuracy_score(
        y_uzun, uzun_tahmin
    )

    uzun_f1 = f1_score(
        y_uzun,
        uzun_tahmin,
        average="macro"
    )

    sonuclar.append({
        "C": c,
        "Kisa_Accuracy": kisa_acc * 100,
        "Kisa_Macro_F1": kisa_f1 * 100,
        "Uzun_Accuracy": uzun_acc * 100,
        "Uzun_Macro_F1": uzun_f1 * 100
    })

    print(f"Kısa Accuracy: %{kisa_acc * 100:.2f}")
    print(f"Kısa Macro F1: %{kisa_f1 * 100:.2f}")
    print(f"Uzun Accuracy: %{uzun_acc * 100:.2f}")

    # En iyi modeli belirle
    if kisa_f1 > en_iyi_f1:

        en_iyi_f1 = kisa_f1
        en_iyi_model = model
        en_iyi_c = c

# Sonuç tablosu
sonuc_df = pd.DataFrame(sonuclar)

print("\nTÜM MODEL SONUÇLARI")
print(sonuc_df.round(2).to_string(index=False))

print("\nEN İYİ MODEL")
print(f"En iyi C değeri: {en_iyi_c}")
print(f"En iyi Macro F1: %{en_iyi_f1 * 100:.2f}")

# TF-IDF ve sınıflandırıcıyı birleştir
pipeline = Pipeline([
    ("tfidf", vectorizer),
    ("classifier", en_iyi_model)
])

# En iyi modeli kaydet
joblib.dump(
    pipeline,
    "models/optimize_svm_modeli.pkl"
)

# Sonuçları kaydet
sonuc_df.to_csv(
    "data/svm_optimizasyon_sonuclari.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nOptimizasyon tamamlandı!")
print("En iyi model kaydedildi!")
