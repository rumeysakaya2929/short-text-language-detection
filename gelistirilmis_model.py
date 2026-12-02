import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Eski eğitim verisi
eski_train = pd.read_csv("data/train_temiz.csv")

# Yeni 1-2 kelimelik eğitim verisi
kisa_train = pd.read_csv("data/dengeli_kisa_train.csv")

# Yalnızca gerekli sütunları seç
kisa_train = kisa_train[["sentence", "lang"]]

# İki veri setini birleştir
yeni_train = pd.concat(
    [eski_train, kisa_train],
    ignore_index=True
)

# Karıştır
yeni_train = yeni_train.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Yeni eğitim verisini kaydet
yeni_train.to_csv(
    "data/gelistirilmis_train.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Toplam eğitim metni:", len(yeni_train))

# Eski temiz doğrulama verisi
dev = pd.read_csv("data/dev_temiz.csv")

X_train = yeni_train["sentence"]
y_train = yeni_train["lang"]

X_dev = dev["sentence"]
y_dev = dev["lang"]

print("\nGeliştirilmiş model eğitiliyor...")

# Önceki modelle aynı ayarlar
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        max_features=100000,
        lowercase=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Eğitim
model.fit(X_train, y_train)

print("Model eğitimi tamamlandı!")

# Doğrulama
tahminler = model.predict(X_dev)

accuracy = accuracy_score(y_dev, tahminler)
f1 = f1_score(y_dev, tahminler, average="macro")

print("\nGELİŞTİRİLMİŞ MODEL SONUÇLARI")
print(f"Accuracy: %{accuracy * 100:.2f}")
print(f"Macro F1: %{f1 * 100:.2f}")

# Modeli ayrı kaydet
Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/gelistirilmis_karakter_modeli.pkl"
)

print("\nGeliştirilmiş model kaydedildi!")